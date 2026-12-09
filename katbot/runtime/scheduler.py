"""Plane 2 调度器（Heartbeat & Trigger Hub）。

职责：
1. 维护节律心跳循环（L0 零 Token 检查：有无未读、防抖时间、计划到点）；
2. 汇聚异步事件总线中的多路触发源（被 @ / 管理员私聊 / 特殊私聊 / 计划到点 / 自定义 Hook）；
3. 强制保证“单意识锁”：同时最多只有 1 个 Agent Session 在运行；运行期间的新触发器自动转为旁路提醒；
4. 休息期低频触发记忆衰减归档与源码扩展的 `on_rest_tick` 维护任务。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from ..bus import AsyncEventBus
from ..config import KatBotConfig
from ..memory.manager import MemoryManager
from ..store.db import KatBotDB
from ..store.models import WakeReason, WakeSignal
from .homeostasis import HomeostasisMonitor
from .rhythm import RhythmEngine, RhythmState
from .session import AgentSessionRunner, SessionOutcome

logger = logging.getLogger(__name__)

WakeBlocksProvider = Callable[[], Awaitable[list[str]]]
RestMaintenanceHook = Callable[[], Awaitable[None]]


class CognitiveScheduler:
    """心跳与事件触发调度中枢（Plane 2 入口）。"""

    def __init__(
        self,
        *,
        cfg: KatBotConfig,
        db: KatBotDB,
        bus: AsyncEventBus,
        rhythm: RhythmEngine,
        runner: AgentSessionRunner,
        memory: MemoryManager,
        homeostasis: HomeostasisMonitor | None = None,
        wake_blocks_provider: WakeBlocksProvider | None = None,
        rest_maintenance_hook: RestMaintenanceHook | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._bus = bus
        self._rhythm = rhythm
        self._runner = runner
        self._memory = memory
        self._homeostasis = homeostasis
        self._wake_blocks_provider = wake_blocks_provider
        self._rest_maintenance_hook = rest_maintenance_hook

        self._running = False
        self._main_task: asyncio.Task[None] | None = None
        self._session_lock = asyncio.Lock()
        self._session_active = False
        self._last_at_wake_at: float = 0.0
        self._deferred_signals: list[WakeSignal] = []

    @property
    def is_session_active(self) -> bool:
        return self._session_active

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._main_task = asyncio.create_task(self._loop(), name="katbot-scheduler")
        logger.info("认知调度器已启动（当前节律：%s）", self._rhythm.state.value)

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
        """向调度器提交唤醒信号（可在任意异步回调中非阻塞调用），返回 True 表示被接受处理。

        防刷屏保护（仅针对普通群友 AT_BOT，管理员与特殊私聊始终豁免）：
        - 深夜 SLEEPING 且 ignore_at_during_sleep=True 时，忽略普通 @ 强唤醒（消息仍在蓄水池，天亮可见）；
        - 距上次 @ 唤醒未满动态冷却时间时，降级进普通蓄水池，不再反复秒拉新 Session。
        """
        if signal.reason == WakeReason.AT_BOT:
            now = time.time()
            self._rhythm.maybe_decay(now)
            if (
                self._cfg.rhythm.ignore_at_during_sleep
                and self._rhythm.state == RhythmState.SLEEPING
            ):
                logger.info("深夜休眠期，忽略普通群友 @ 强唤醒（已留存未读池）")
                return False
            at_cooldown = self._cfg.rhythm.at_wake_cooldown_sec
            if self._homeostasis is not None:
                at_cooldown *= self._homeostasis.evaluate(now).at_cooldown_multiplier
            if (now - self._last_at_wake_at) < at_cooldown:
                logger.info(
                    "@ 强唤醒处于冷却期（动态 %.0fs），已降级留存未读池",
                    at_cooldown,
                )
                return False
            self._last_at_wake_at = now

        if self._session_active:
            notice = signal.summary or f"收到来自 {signal.chat_id or '外部'} 的新动态 ({signal.reason.value})"
            self._bus.push_notice(notice, interrupt_listen=signal.interrupt_active)
            return True
        self._bus.emit_wake(signal)
        return True

    async def _loop(self) -> None:
        while self._running:
            delay = self._rhythm.next_tick_delay()
            if self._homeostasis is not None:
                delay *= self._homeostasis.evaluate().tick_multiplier
            signal = await self._bus.get_wake(timeout=delay)
            if not self._running:
                break

            if signal is not None:
                # 合并同一瞬间涌入的多个唤醒信号，取优先级最高的代表
                batch = [signal, *self._bus.drain_wakes()]
                chosen = max(batch, key=lambda s: (s.priority, s.created_at))
                # 仅管理员与特殊私聊提前强切 ACTIVE；普通群友 @ 只先看一眼，真正回复了才进 ACTIVE
                if chosen.reason in (
                    WakeReason.ADMIN_MESSAGE,
                    WakeReason.SPECIAL_PRIVATE,
                ):
                    self._rhythm.on_strong_wake()
                await self.run_session_once(chosen)
                continue

            # 超时到达常规 L0 零 Token 心跳巡检
            await self._handle_heartbeat_tick()

    async def _handle_heartbeat_tick(self) -> SessionOutcome | None:
        now = time.time()
        self._rhythm.maybe_decay(now)

        # 1. 休息/睡眠期顺手执行低频维护（衰减归档 + 扩展后台任务）
        if self._rhythm.should_run_rest_maintenance(now):
            self._memory.run_decay_maintenance()
            if self._rest_maintenance_hook is not None:
                try:
                    await self._rest_maintenance_hook()
                except Exception:
                    logger.exception("休息期扩展维护钩子执行失败")

        # 2. 检查是否有自己定下的小计划已到点
        due_plans = self._db.get_due_plans(now)
        if due_plans:
            plan_summary = "、".join(p.content for p in due_plans[:2])
            return await self.run_session_once(
                WakeSignal(
                    reason=WakeReason.PLAN_DUE,
                    priority=40,
                    chat_id=due_plans[0].chat_id,
                    summary=f"计划到点：{plan_summary}",
                )
            )

        # 3. 深夜睡眠态下，默认不因普通闲聊心跳唤醒（仅等待强唤醒/计划）
        if self._rhythm.state == RhythmState.SLEEPING:
            return None

        # 4. 检查未读池是否有通过自然防抖的新消息（无未读则 0 Token 跳过）
        unreads = self._db.get_unread_summaries()
        if not unreads:
            return None

        newest_ts = max(u.latest_at for u in unreads)
        has_at = any(u.has_at_bot for u in unreads)
        if not has_at and (now - newest_ts) < self._cfg.rhythm.message_debounce_sec:
            # 群友可能还在连发打字，再等一个短 Tick
            return None

        total_unread = sum(u.unread_count for u in unreads)
        has_admin_dm = any(
            u.chat_type == "private" and self._cfg.bot.is_admin(u.chat_id.split(":", 1)[-1])
            for u in unreads
        )
        # 稳态负反馈门槛：近期过热时提高普通心跳所需的未读条数，未达门槛直接 0 Token 跳过
        if self._homeostasis is not None and not has_at and not has_admin_dm:
            snap = self._homeostasis.evaluate(now)
            if total_unread < snap.min_unread_to_wake:
                logger.debug(
                    "稳态负反馈跳过心跳：未读 %d < 动态门槛 %d (fatigue=%+.2f)",
                    total_unread,
                    snap.min_unread_to_wake,
                    snap.fatigue,
                )
                return None

        return await self.run_session_once(
            WakeSignal(
                reason=WakeReason.HEARTBEAT,
                priority=10,
                chat_id=unreads[0].chat_id,
                summary=f"有 {len(unreads)} 个会话共 {total_unread} 条未读",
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
                outcome = await self._runner.run(signal, extra_wake_blocks=extra_blocks)
            finally:
                self._session_active = False

            self._rhythm.on_session_finished(
                sent_any=outcome.messages_sent > 0,
                next_wake_hint=outcome.next_wake_hint,
            )
            return outcome
