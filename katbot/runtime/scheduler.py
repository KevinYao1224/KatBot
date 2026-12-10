"""Plane 2 调度器（Heartbeat & Trigger Hub）。

职责：
1. 维护节律心跳循环（L0 零 Token 检查：有无未读、防抖时间、计划到点）；
2. 汇聚异步事件总线中的多路触发源（被 @ / 管理员私聊 / 特殊私聊 / 计划到点 / 自定义 Hook）；
3. 强制保证“单意识锁”：同时最多只有 1 个 Agent Session 在运行；运行期间的新触发器自动转为旁路提醒；
4. 所有内部状态（节律、社交电量、计划栈、记忆维护）统一通过 `BotState` 接口读取与更新。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from ..bus import AsyncEventBus
from ..config import KatBotConfig
from ..store.db import KatBotDB
from ..store.models import WakeReason, WakeSignal
from .session import AgentSessionRunner, SessionOutcome

if TYPE_CHECKING:
    from ..state.manager import BotState

logger = logging.getLogger(__name__)

WakeBlocksProvider = Callable[[], Awaitable[list[str]]]
RestMaintenanceHook = Callable[[], Awaitable[None]]


class CognitiveScheduler:
    """心跳与事件触发调度中枢（Plane 2 入口，所有状态访问统一经由 BotState）。"""

    def __init__(
        self,
        *,
        cfg: KatBotConfig,
        db: KatBotDB,
        bus: AsyncEventBus,
        state: BotState,
        runner: AgentSessionRunner,
        wake_blocks_provider: WakeBlocksProvider | None = None,
        rest_maintenance_hook: RestMaintenanceHook | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._bus = bus
        self._state = state
        self._runner = runner
        self._wake_blocks_provider = wake_blocks_provider
        self._rest_maintenance_hook = rest_maintenance_hook

        self._running = False
        self._main_task: asyncio.Task[None] | None = None
        self._session_lock = asyncio.Lock()
        self._session_active = False
        self._last_at_wake_by_chat: dict[str, float] = {}
        self._global_at_wake_override: float = 0.0
        self._last_tick_at: float = time.time()
        # per-plan 提醒退避记录：{plan_id: (last_reminded_ts, remind_count)}
        self._plan_reminded: dict[int, tuple[float, int]] = {}
        # 调度器故障恢复与健康遥测
        self._consecutive_errors: int = 0
        self._last_error: str = ""
        self._last_error_at: float = 0.0
        self._error_backoff_base_sec: float = 2.0
        self._fatal_event: asyncio.Event = asyncio.Event()
        self._reschedule_event: asyncio.Event = asyncio.Event()
        self._reschedule_run_tick: bool = False

    @property
    def is_session_active(self) -> bool:
        return self._session_active

    @property
    def is_alive(self) -> bool:
        return bool(self._running and self._main_task is not None and not self._main_task.done())

    @property
    def fatal_event(self) -> asyncio.Event:
        return self._fatal_event

    def health_snapshot(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "alive": self.is_alive,
            "session_active": self._session_active,
            "consecutive_errors": self._consecutive_errors,
            "last_error": self._last_error,
            "last_error_at": self._last_error_at,
        }

    @property
    def _last_at_wake_at(self) -> float:
        vals = list(self._last_at_wake_by_chat.values())
        if self._global_at_wake_override > 0.0:
            vals.append(self._global_at_wake_override)
        return max(vals) if vals else 0.0

    @_last_at_wake_at.setter
    def _last_at_wake_at(self, value: float) -> None:
        v = float(value or 0.0)
        if v <= 0.0:
            self._last_at_wake_by_chat.clear()
            self._global_at_wake_override = 0.0
        else:
            self._global_at_wake_override = v

    def is_at_in_cooldown(self, now: float | None = None, *, chat_id: str | None = None) -> bool:
        """只读检查普通 @ / 私聊强唤醒当前是否处于动态冷却期内（Session 运行中不拦旁路提醒；按会话独立冷却）。"""
        if self._session_active:
            return False
        ts = now if now is not None else time.time()
        at_cooldown = self._state.compute_at_cooldown(ts)
        if self._global_at_wake_override > 0.0 and (ts - self._global_at_wake_override) < at_cooldown:
            return True
        if chat_id:
            last_ts = self._last_at_wake_by_chat.get(chat_id, 0.0)
        else:
            last_ts = max(self._last_at_wake_by_chat.values(), default=0.0)
        return last_ts > 0.0 and (ts - last_ts) < at_cooldown

    def reschedule(self, *, run_tick_now: bool = False) -> None:
        """节律/排期/配置变更时立即打断当前长休眠等待，重新按最新节律计算下次心跳延迟。"""
        if run_tick_now:
            self._reschedule_run_tick = True
        self._reschedule_event.set()

    async def start(self) -> None:
        if self._running:
            return
        self._state.maybe_decay_rhythm()
        self._running = True
        self._fatal_event.clear()
        self._reschedule_event.clear()
        self._reschedule_run_tick = False
        self._consecutive_errors = 0
        self._main_task = asyncio.create_task(self._loop(), name="katbot-scheduler")
        self._main_task.add_done_callback(self._on_main_task_done)
        logger.info("认知调度器已启动（当前节律：%s）", self._state.psyche.rhythm.state.value)

    def _on_main_task_done(self, task: asyncio.Task[None]) -> None:
        if not self._running:
            return
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._last_error_at = time.time()
            logger.critical("认知调度器主任务意外终止，将通知主进程退出以便守护进程拉起: %s", self._last_error)
        else:
            logger.critical("认知调度器主任务在 running=True 状态下意外结束")
        self._fatal_event.set()

    async def stop(self) -> None:
        self._running = False
        if self._main_task is not None:
            self._main_task.cancel()
            try:
                await self._main_task
            except asyncio.CancelledError:
                pass
            self._main_task = None

    def submit_signal(self, signal: WakeSignal) -> bool:
        """向调度器提交唤醒信号（可在任意异步回调中非阻塞调用），返回 True 表示被接受处理。"""
        if self._session_active:
            notice = signal.summary or f"收到来自 {signal.chat_id or '外部'} 的新动态 ({signal.reason.value})"
            self._bus.push_notice(
                notice, interrupt_listen=signal.interrupt_active,
                wake=signal if signal.interrupt_active else None,
            )
            return True

        if signal.reason == WakeReason.AT_BOT:
            sender_id = str((signal.meta or {}).get("sender_id") or "")
            is_admin = bool(sender_id and self._cfg.bot.is_admin(sender_id))
            if not is_admin:
                now = time.time()
                if self._state.should_ignore_at_during_sleep(now):
                    logger.info("深夜休眠期，忽略普通群友 @ 强唤醒（已留存未读池）")
                    return False
                at_cooldown = self._state.compute_at_cooldown(now)
                if self.is_at_in_cooldown(now, chat_id=signal.chat_id):
                    logger.info(
                        "@ 强唤醒处于冷却期（动态 %.0fs，chat=%s），已降级留存未读池",
                        at_cooldown,
                        signal.chat_id or "global",
                    )
                    return False
                if signal.chat_id:
                    self._last_at_wake_by_chat[signal.chat_id] = now
                    # 控制字典大小防长期运行内存增长
                    if len(self._last_at_wake_by_chat) > 256:
                        cutoff = now - max(600.0, at_cooldown * 2.0)
                        self._last_at_wake_by_chat = {
                            k: v for k, v in self._last_at_wake_by_chat.items() if v >= cutoff
                        }
                else:
                    self._global_at_wake_override = now

        self._bus.emit_wake(signal)
        return True

    async def _wait_wake_or_reschedule(self, delay: float) -> tuple[WakeSignal | None, bool]:
        """等待一个真实唤醒、计时结束或重排（后者保留到循环顶部处理）。"""
        wake_task = asyncio.create_task(self._bus.get_wake())
        resched_task = asyncio.create_task(self._reschedule_event.wait())
        try:
            await asyncio.wait(
                {wake_task, resched_task}, timeout=delay, return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            wake_task.cancel()
            resched_task.cancel()
            await asyncio.gather(wake_task, resched_task, return_exceptions=True)

        if not wake_task.cancelled():
            return wake_task.result(), False
        return None, self._reschedule_event.is_set()

    async def _loop(self) -> None:
        while self._running:
            try:
                if self._reschedule_event.is_set():
                    self._reschedule_event.clear()
                    run_tick = self._reschedule_run_tick
                    self._reschedule_run_tick = False
                    if run_tick:
                        await self._handle_heartbeat_tick()
                        self._consecutive_errors = 0
                    else:
                        self._state.maybe_decay_rhythm()
                    continue

                delay = self._state.compute_next_tick_delay(consume_override=False)
                signal, skip_tick = await self._wait_wake_or_reschedule(delay)
                if not self._running:
                    break

                if signal is not None:
                    batch = [signal, *self._bus.drain_wakes()]
                    chosen_idx = max(range(len(batch)), key=lambda i: (batch[i].priority, batch[i].created_at))
                    for idx, pending in enumerate(batch):
                        if idx != chosen_idx and pending.interrupt_active:
                            self._bus.emit_wake(pending)
                    chosen = batch[chosen_idx]
                    # 不再强行拉入 ACTIVE：即使收到管理员/特殊私聊或 @，也由模型在 Session 中自主决定是否进入 ACTIVE
                    await self.run_session_once(chosen)
                elif not skip_tick:
                    self._state.psyche.rhythm.consume_tick_override()
                    await self._handle_heartbeat_tick()
                self._consecutive_errors = 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._consecutive_errors += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._last_error_at = time.time()
                backoff = min(
                    60.0,
                    max(0.01, float(self._error_backoff_base_sec)) * (2 ** min(self._consecutive_errors - 1, 5)),
                )
                logger.exception(
                    "认知调度器主循环单轮异常（连续第 %d 次），%.2fs 后自动恢复",
                    self._consecutive_errors,
                    backoff,
                )
                if not self._running:
                    break
                await asyncio.sleep(backoff)

    async def _handle_heartbeat_tick(self) -> SessionOutcome | None:
        now = time.time()
        elapsed_tick = max(1.0, now - self._last_tick_at)
        self._last_tick_at = now
        self._state.maybe_decay_rhythm(now)

        # 1. 休息/睡眠期顺手执行低频维护（经由 BotState 执行长期记忆衰减归档 + 中期记忆池自动晋升）
        ran_maint, _archived = self._state.run_rest_maintenance(now)
        if ran_maint:
            try:
                await self._state.promote_due_midterm_items(now=now)
            except Exception:
                logger.exception("休息期中期记忆池自动晋升失败")
            if self._rest_maintenance_hook is not None:
                try:
                    await self._rest_maintenance_hook()
                except Exception:
                    logger.exception("休息期扩展维护钩子执行失败")

        # v1.14.0 夜晚睡眠全局记忆整理（每晚最多 1 次，带人格/中期池/今日新增记忆与观察片段）
        if self._state.is_sleeping() and not self._state.is_month_budget_exhausted(now):
            try:
                await self._state.maybe_run_sleep_consolidation(now=now)
            except Exception:
                logger.exception("夜晚睡眠全局记忆整理执行失败")

        # 财务耗尽仅跳过唤醒；上述本地维护照常，也不消耗到点提醒的重试次数。
        if self._state.is_sleeping() or self._state.is_month_budget_exhausted():
            return None

        is_rest_tick = self._state.psyche.rhythm.state.value == "resting"

        # 3. 检查 BotState 计划栈是否有到点小计划（指数退避防死循环 + 电量告急延后）
        due_plans = self._state.get_due_plans(now)
        if due_plans:
            due_ids = {p.id for p in due_plans}
            for pid in list(self._plan_reminded.keys()):
                if pid not in due_ids:
                    self._plan_reminded.pop(pid, None)

            backoff_schedule = (1800.0, 7200.0, 21600.0)  # 30m -> 2h -> 6h
            eligible_plans = []
            for p in due_plans:
                prev = self._plan_reminded.get(p.id)
                if prev is None:
                    eligible_plans.append(p)
                    continue
                last_rem_ts, rem_cnt = prev
                if rem_cnt >= 3:
                    if (now - last_rem_ts) >= backoff_schedule[2]:
                        self._db.update_plan_status(p.id, "expired")
                        self._plan_reminded.pop(p.id, None)
                    continue
                wait_needed = backoff_schedule[min(rem_cnt - 1, len(backoff_schedule) - 1)]
                if (now - last_rem_ts) >= wait_needed:
                    eligible_plans.append(p)

            if eligible_plans:
                e_snap = self._state.psyche.energy_engine.evaluate(now)
                if e_snap.tier == "critical" or e_snap.recharging:
                    logger.debug(
                        "电量告急或休整充电中(tier=%s, recharging=%s, %.0f%%)，延后 %d 条到点计划",
                        e_snap.tier,
                        e_snap.recharging,
                        e_snap.energy_pct,
                        len(eligible_plans),
                    )
                    if is_rest_tick:
                        self._state.record_rest_tick(woke=False)
                    return None
                for p in eligible_plans[:2]:
                    _, prev_cnt = self._plan_reminded.get(p.id, (0.0, 0))
                    self._plan_reminded[p.id] = (now, prev_cnt + 1)
                plan_summary = "、".join(p.content for p in eligible_plans[:2])
                return await self.run_session_once(
                    WakeSignal(
                        reason=WakeReason.PLAN_DUE,
                        priority=40,
                        chat_id=eligible_plans[0].chat_id,
                        summary=f"计划到点：{plan_summary}",
                    )
                )

        # 4. 检查消息蓄水池是否有通过自然防抖的新消息（无未读时：ACTIVE 计冷场退出，RESTING 掷骰主动冒泡）
        unreads = self._db.get_unread_summaries()
        if not unreads:
            if self._state.psyche.rhythm.state.value == "active":
                exited = self._state.psyche.rhythm.on_active_heartbeat_check(has_unread=False, now=now)
                if exited:
                    self._state.on_active_cold_exit(now)
                    logger.info("活跃期连续心跳无新消息（冷场），自然下线切回 RESTING 并重排今日剩余额度")
                return None
            if is_rest_tick:
                e_snap = self._state.psyche.energy_engine.evaluate(now)
                if e_snap.tier == "critical" or e_snap.recharging:
                    self._state.record_rest_tick(woke=False)
                    return None
                cand, p_ev, prob = self._state.maybe_trigger_proactive_topic(
                    elapsed_sec=elapsed_tick, now=now
                )
                if cand is not None:
                    logger.info(
                        "触发主动挑起话题: group=%s(%s), rate=%.2f/day, p=%.3f, weight=%.2f",
                        cand.chat_name,
                        cand.chat_id,
                        p_ev.effective_per_day,
                        prob,
                        cand.weight,
                    )
                    return await self.run_session_once(
                        WakeSignal(
                            reason=WakeReason.PROACTIVE_TOPIC,
                            priority=15,
                            chat_id=cand.chat_id,
                            summary=(
                                f"闲着没事，突然想进【{cand.chat_name}】({cand.chat_id})冒个泡挑个话头"
                                "（结合刚闪过的记忆或群里最近聊过的事随口聊聊；实在没想说的也可以直接潜水不发）"
                            ),
                        )
                    )
                self._state.record_rest_tick(woke=False)
            return None

        self._state.psyche.rhythm.on_active_heartbeat_check(has_unread=True, now=now)

        newest_ts = max(u.latest_at for u in unreads)
        has_at = any(u.has_at_bot for u in unreads)
        if not has_at and (now - newest_ts) < self._cfg.rhythm.message_debounce_sec:
            if is_rest_tick:
                self._state.record_rest_tick(woke=False)
            return None

        total_unread = sum(u.unread_count for u in unreads)

        # 5. 拟人化 RESTING -> ACTIVE 周期上线水群：蓄电充沛且到达自然周期或群内热聊时自动切入 ACTIVE
        enter_cycle, cycle_tag, cycle_target = self._state.maybe_trigger_active_cycle(unreads, now)
        if enter_cycle and cycle_target is not None:
            logger.info(
                "触发拟人化上线水群周期 (ACTIVE_CYCLE): reason=%s, target=%s",
                cycle_tag,
                cycle_target.chat_id,
            )
            return await self.run_session_once(
                WakeSignal(
                    reason=WakeReason.ACTIVE_CYCLE,
                    priority=25,
                    chat_id=cycle_target.chat_id,
                    summary=f"休息够了精力充沛（{cycle_tag}），有 {len(unreads)} 个会话共 {total_unread} 条未读，自然上线水一会儿群",
                )
            )

        should_wake, reason_tag, top_unread = self._state.should_wake_for_heartbeat(unreads, now)
        if not should_wake:
            logger.debug("Token 精力/ROI 门控跳过本次心跳: %s", reason_tag)
            if is_rest_tick:
                self._state.record_rest_tick(woke=False)
            return None

        if is_rest_tick:
            self._state.record_rest_tick(woke=True)
        return await self.run_session_once(
            WakeSignal(
                reason=WakeReason.HEARTBEAT,
                priority=10,
                chat_id=(top_unread.chat_id if top_unread else unreads[0].chat_id),
                summary=f"有 {len(unreads)} 个会话共 {total_unread} 条未读",
                meta={"rest_tick": True} if is_rest_tick else {},
            )
        )

    async def run_session_once(self, signal: WakeSignal) -> SessionOutcome:
        """在单意识锁保护下运行一次完整 Agent Session（也供 CLI 仿真与单测直接触发）。"""
        async with self._session_lock:
            self._session_active = True
            try:
                extra_blocks = (
                    await self._wake_blocks_provider()
                    if self._wake_blocks_provider is not None
                    else []
                )
                self._state.maybe_decay_rhythm()
                self._state.psyche.session_running = True
                outcome = await self._runner.run(signal, extra_wake_blocks=extra_blocks)
            finally:
                self._state.psyche.session_running = False
                self._bus.release_notices()
                self._session_active = False

            self._state.on_session_finished(
                sent_any=outcome.messages_sent > 0,
                next_mode=outcome.next_wake_hint,
            )
            return outcome
