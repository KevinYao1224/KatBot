"""KatBot 顶层应用装配器（KatBotApp）：将 Plane 1、统一状态模块（BotState）与 Plane 2 清晰粘合。"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from .bus import AsyncEventBus
from .capabilities.base import Capability
from .capabilities.fun_dice import FunDiceCapability
from .config import KatBotConfig
from .llm.base import BaseLLMClient
from .llm.mock_llm import MockLLMClient
from .llm.openai_client import OpenAICompatibleLLMClient
from .prompts.manager import PromptManager
from .runtime.context import WakeContextBuilder
from .runtime.scheduler import CognitiveScheduler
from .runtime.session import AgentSessionRunner, SessionOutcome, TraceCallback
from .skills.manager import SkillManager
from .state.long_term import LongTermMemoryState
from .state.manager import BotState
from .state.people import PeopleStateManager
from .state.psyche import HomeostasisMonitor, RhythmEngine
from .store.db import KatBotDB
from .store.models import Message, WakeReason, WakeSignal
from .subagents.registry import SubagentRegistry
from .tools.builtin_chat import register_chat_tools
from .tools.builtin_memory import register_skill_tool
from .tools.registry import ToolBroker
from .transport.base import BaseTransport
from .transport.mock import MockTransport
from .transport.onebot_ws import OneBotReverseWSTransport
from .transport.outbox import PacedOutbox
from .webui.server import WebUIServer, WebUITraceBuffer

logger = logging.getLogger(__name__)
_CAPABILITY_MESSAGE_LIMIT = 64


class KatBotApp:
    """KatBot 运行时顶层容器。

    扩展方式（源码级）：
    在构造 KatBotApp 时传入自定义 `capabilities=[...]` 列表，或在启动前调用
    `app.register_capability(MyCapability())` 即可独立接入小型功能扩展。
    """

    def __init__(
        self,
        cfg: KatBotConfig,
        *,
        transport: BaseTransport | None = None,
        llm: BaseLLMClient | None = None,
        capabilities: list[Capability] | None = None,
        on_trace: TraceCallback | None = None,
    ) -> None:
        self.cfg = cfg

        # ---------- Plane 1：底座与统一状态层 ----------
        self.db = KatBotDB(cfg.db_path)
        self.bus = AsyncEventBus()
        self.prompts = PromptManager(cfg.prompts)
        for issue in self.prompts.validate_all():
            logger.warning("提示词自检提醒: %s", issue)

        self.llm: BaseLLMClient = llm or self._build_llm(cfg)
        self.transport: BaseTransport = transport or self._build_transport(cfg)
        self.skills = SkillManager(cfg.skills_dir)
        self.subagents = SubagentRegistry()
        self.broker = ToolBroker(prompts=self.prompts)
        self.capabilities: list[Capability] = []
        self._cap_message_tasks: set[asyncio.Task[None]] = set()

        # 独立统一状态模块：收口短期截断、上次唤醒、计划栈、长期记忆、人物档案与身心/社交电量
        self.state = BotState(
            cfg=self.cfg,
            db=self.db,
            llm=self.llm,
            prompts=self.prompts,
        )

        # v1.9.0 Plane 1 拟人异步发射队列（跨群/跨支线批处理错峰发射 + 温和刷屏保护）
        self.outbox = PacedOutbox(
            cfg=self.cfg,
            db=self.db,
            transport=self.transport,
            state=self.state,
        )

        # 注册工具：聊天视野工具 + 状态模块工具 + Skill 按需加载工具
        register_chat_tools(
            self.broker,
            cfg=self.cfg,
            db=self.db,
            transport=self.transport,
            llm=self.llm,
            bus=self.bus,
            prompts=self.prompts,
            state=self.state,
            outbox=self.outbox,
        )
        self.state.register_tools(self.broker)
        register_skill_tool(self.broker, skills=self.skills)

        # 默认挂载内置源码扩展，也可由外部完全自定义传入
        default_caps: list[Capability] = [FunDiceCapability()]
        for cap in (capabilities if capabilities is not None else default_caps):
            self.register_capability(cap)

        # 工具与提示词全部就绪后绑定至节律规划器，实时测量静态前缀真实 Token 底盘
        self.state.psyche.energy_engine.bind_planner_runtime(
            prompts=self.prompts,
            broker=self.broker,
        )

        # 独立状态观测 WebUI 与实时 Trace 环形缓冲区
        self.trace_buffer = WebUITraceBuffer(maxlen=250)

        def _combined_trace(kind: str, text: str) -> None:
            self.trace_buffer.append(kind, text)
            if on_trace is not None:
                on_trace(kind, text)

        self.outbox.set_on_trace(_combined_trace)

        self.webui: WebUIServer | None = (
            WebUIServer(
                self,
                host=self.cfg.webui.host,
                port=self.cfg.webui.port,
                trace_buffer=self.trace_buffer,
            )
            if self.cfg.webui.enabled
            else None
        )

        # ---------- Plane 2：调度与认知会话层（全部经由 self.state 获取/更新内部状态） ----------
        self.context_builder = WakeContextBuilder(
            cfg=self.cfg,
            db=self.db,
            state=self.state,
            skills=self.skills,
            prompts=self.prompts,
        )
        self.session_runner = AgentSessionRunner(
            cfg=self.cfg,
            llm=self.llm,
            broker=self.broker,
            context_builder=self.context_builder,
            state=self.state,
            bus=self.bus,
            prompts=self.prompts,
            outbox=self.outbox,
            on_trace=_combined_trace,
        )
        self.scheduler = CognitiveScheduler(
            cfg=self.cfg,
            db=self.db,
            bus=self.bus,
            state=self.state,
            runner=self.session_runner,
            wake_blocks_provider=self._collect_capability_wake_blocks,
            rest_maintenance_hook=self._run_capability_rest_ticks,
        )

        # 连接双平面异步通道：
        # 1) Transport 收消息与进退群动态 -> 异步落库 + 投递唤醒/新消息信号
        self.transport.set_on_message(self._handle_incoming_message)
        self.transport.set_on_group_event(self._handle_group_event)
        self.transport.set_on_groups_sync(self._handle_groups_sync)
        # 2) Session 结束 -> 异步交由统一状态模块后台沉淀长期记忆与人物印象（所见即所记）
        self.bus.on_session_closed(self.state.handle_session_closed)

    # ------------------------------------------------------------------
    # 向后兼容属性（统一代理至 self.state 内部子域，无额外实例）
    # ------------------------------------------------------------------

    @property
    def memory(self) -> LongTermMemoryState:
        return self.state.long_term

    @property
    def profiles(self) -> PeopleStateManager:
        return self.state.people

    @property
    def rhythm(self) -> RhythmEngine:
        return self.state.psyche.rhythm

    @property
    def homeostasis(self) -> HomeostasisMonitor:
        return self.state.psyche.homeostasis

    @staticmethod
    def _build_llm(cfg: KatBotConfig) -> BaseLLMClient:
        if cfg.llm.provider == "mock":
            return MockLLMClient()
        return OpenAICompatibleLLMClient(cfg.llm, thinking_cfg=cfg.thinking)

    @staticmethod
    def _build_transport(cfg: KatBotConfig) -> BaseTransport:
        if cfg.transport.mode == "mock":
            return MockTransport()
        return OneBotReverseWSTransport(cfg.transport, cfg.bot)

    def register_capability(self, cap: Capability) -> None:
        """源码级接入一个小型功能扩展。"""
        self.capabilities.append(cap)
        self.broker.register_many(cap.tools(self))
        for sk in cap.skills(self):
            self.skills.register(sk)

    async def _collect_capability_wake_blocks(self) -> list[str]:
        blocks: list[str] = []
        for cap in self.capabilities:
            try:
                blocks.extend(await cap.build_wake_blocks(self))
            except Exception:
                logger.exception("Capability %s build_wake_blocks 异常", cap.name)
        return blocks

    async def _run_capability_rest_ticks(self) -> None:
        for cap in self.capabilities:
            try:
                await cap.on_rest_tick(self)
            except Exception:
                logger.exception("Capability %s on_rest_tick 异常", cap.name)

    async def _handle_incoming_message(self, msg: Message, chat_name: str) -> None:
        """Plane 1 入站主路径：毫秒级落盘 + 非阻塞派发，绝不等待大模型。"""
        # 群消息贴表情通知：仅在被贴表情的是机器人自己发出的消息时落盘，避免群友互贴表情刷屏
        emoji_like = msg.raw.get("_katbot_emoji_like") if isinstance(msg.raw, dict) else None
        if isinstance(emoji_like, dict):
            target_pid = str(emoji_like.get("target_pid") or "")
            target_msg = self.db.get_message_by_platform_id(msg.chat_id, target_pid)
            if target_msg is None or not target_msg.is_self:
                return
            snippet = target_msg.content.replace("\n", " ").strip()
            if len(snippet) > 20:
                snippet = snippet[:20] + "…"
            msg.content = f"[给你的消息「{snippet}」贴了表情 {emoji_like.get('emojis', '')}]"
            msg.reply_to_seq = target_msg.seq

        if msg.chat_type == "group" and not chat_name:
            chat_name = self._known_group_name(msg.chat_id)
        saved = self.db.append_message(msg, chat_name=chat_name)
        self.bus.notify_chat_message(saved)

        for cap in self.capabilities:
            if type(cap).on_message is Capability.on_message:
                continue
            if len(self._cap_message_tasks) >= _CAPABILITY_MESSAGE_LIMIT:
                logger.warning("Capability 消息钩子积压，跳过本条的剩余钩子: seq=%s", saved.seq)
                break
            task = asyncio.create_task(self._safe_cap_on_message(cap, saved))
            self._cap_message_tasks.add(task)
            task.add_done_callback(self._cap_message_tasks.discard)
        is_admin = self.cfg.bot.is_admin(saved.sender_id)
        is_special = saved.sender_id in self.cfg.bot.special_private_ids
        is_direct_call = (saved.chat_type == "private") or saved.is_at_bot
        # 经由统一状态模块：0-Token 首次见面硬编码唯一命名 + 刷新群名片/昵称别名
        raw_sender = saved.raw.get("sender") if isinstance(saved.raw, dict) else None
        raw_card = str(raw_sender.get("card") or "") if isinstance(raw_sender, dict) else ""
        raw_nick = str(raw_sender.get("nickname") or "") if isinstance(raw_sender, dict) else ""
        self.state.observe_incoming_sender(
            saved.sender_id,
            saved.sender_name,
            card=raw_card,
            raw_nickname=raw_nick,
            chat_id=saved.chat_id,
            chat_name=chat_name,
            chat_type=saved.chat_type,
            is_admin=is_admin,
        )
        speaker_label = self.state.format_speaker_label(saved.sender_id, saved.sender_name)

        # 统一权限准则：同一用户的「私聊」与「群内 @Bot」完全等价（群内普通未 @ 发言一律静默落入未读池）
        if not is_direct_call:
            # v1.9.0 ACTIVE 活跃态下若单群未满心跳即攒够 active_batch_unread_trigger 条未读，提前触发下一波批处理
            batch_trig = int(self.cfg.rhythm.active_batch_unread_trigger or 0)
            if batch_trig > 0 and not self.scheduler.is_session_active:
                wall_now = time.time()
                self.state.maybe_decay_rhythm(wall_now)
                rhythm = self.state.psyche.rhythm
                if rhythm.state.value == "active" and not rhythm.is_sleep_hour(wall_now):
                    e_snap = self.state.psyche.energy_engine.evaluate(wall_now, is_active=True)
                    if e_snap.tier != "critical" and not e_snap.recharging:
                        unread_now = self.db.count_messages_after(
                            saved.chat_id, self.db.get_read_cursor(saved.chat_id), exclude_self=True
                        )
                        if unread_now >= batch_trig and (
                            unread_now == batch_trig or unread_now % batch_trig == 0
                        ):
                            self.scheduler.submit_signal(
                                WakeSignal(
                                    reason=WakeReason.HEARTBEAT,
                                    priority=20,
                                    chat_id=saved.chat_id,
                                    summary=f"活跃期【{chat_name}】短时攒满 {unread_now} 条未读，提前触发批处理",
                                    interrupt_active=False,
                                )
                            )
            return

        if is_admin:
            # 一等权限（开发者）：私聊与群内 @ 完全等价 —— 豁免概率门控、豁免冷却、豁免深夜睡眠、豁免 critical 低电冻结
            if saved.chat_type == "private":
                summary = f"{speaker_label} 发来私聊消息（开发者私聊，请必然回应）"
            else:
                summary = f"{speaker_label} 在 {chat_name} @ 了你（开发者直接呼叫，请必然回应）"
            submitted = self.scheduler.submit_signal(
                WakeSignal(
                    reason=WakeReason.ADMIN_MESSAGE,
                    priority=80,
                    chat_id=saved.chat_id,
                    summary=summary,
                    interrupt_active=True,
                    meta={"sender_id": saved.sender_id, "is_private_dm": saved.chat_type == "private"},
                )
            )
            if submitted and saved.chat_type == "group":
                self.state.record_chat_at_response(saved.chat_id, now=saved.created_at)
            return

        if is_special:
            # 二等权限（特别关注对象）：私聊与群内 @ 完全等价 —— 豁免概率门控/冷却/睡眠，仅电量告急(critical)或休整充电锁时暂缓保电
            e_snap = self.state.psyche.energy_engine.evaluate(saved.created_at)
            if e_snap.tier == "critical" or e_snap.recharging:
                logger.info(
                    "电量告急或休整充电中(tier=%s, recharging=%s, %.0f%%)，暂缓特别关注对象强唤醒（已留存未读池）: user=%s(%s)",
                    e_snap.tier,
                    e_snap.recharging,
                    e_snap.energy_pct,
                    speaker_label,
                    saved.sender_id,
                )
                return
            summary = (
                f"{speaker_label} 发来私聊消息"
                if saved.chat_type == "private"
                else f"{speaker_label} 在 {chat_name} @ 了你"
            )
            submitted = self.scheduler.submit_signal(
                WakeSignal(
                    reason=WakeReason.SPECIAL_PRIVATE,
                    priority=70,
                    chat_id=saved.chat_id,
                    summary=summary,
                    interrupt_active=True,
                    meta={"sender_id": saved.sender_id, "is_private_dm": saved.chat_type == "private"},
                )
            )
            if submitted and saved.chat_type == "group":
                self.state.record_chat_at_response(saved.chat_id, now=saved.created_at)
            return

        # 三等权限（普通用户）：私聊与群内 @ 完全等价 —— 统一走睡眠守卫 -> 会话独立冷却守卫 -> 含熟络度个体概率门控 -> 留存未读池
        is_priv = saved.chat_type == "private"
        kind_label = "普通私聊" if is_priv else "普通群友 @"
        wall_now = time.time()
        if not self.scheduler.is_session_active and self.state.should_ignore_at_during_sleep(wall_now):
            logger.info(
                "深夜休眠期，暂缓%s强唤醒（未消耗概率尝试，已留存未读池）: user=%s(%s)",
                kind_label,
                speaker_label,
                saved.sender_id,
            )
            return
        if self.scheduler.is_at_in_cooldown(wall_now, chat_id=saved.chat_id):
            logger.info(
                "%s强唤醒处于冷却期（未消耗概率尝试，已留存未读池）: user=%s(%s), chat=%s",
                kind_label,
                speaker_label,
                saved.sender_id,
                saved.chat_id,
            )
            return

        accepted, ev = self.state.roll_at_acceptance(
            saved.sender_id, now=saved.created_at, is_private=is_priv
        )
        if not accepted:
            logger.info(
                "个体概率门控暂缓%s强唤醒（留存未读池）: user=%s(%s) p_accept=%.0f%% (fam=%s×%.2f, ok60m=%d/%.1f, att15m=%d, aff=%+.2f, roi×%.2f, mult=%.2f)",
                kind_label,
                speaker_label,
                saved.sender_id,
                ev.accept_prob * 100,
                ev.familiarity,
                ev.familiarity_mult,
                ev.success_60m,
                ev.target_per_hour,
                ev.attempts_15m,
                ev.affinity,
                ev.roi_factor,
                ev.prob_mult,
            )
            return

        summary = (
            f"{speaker_label} 发来私聊找你（此人近1小时已成功找你{ev.success_60m}次，好感{ev.affinity:+.2f}）"
            if is_priv
            else f"{speaker_label} 在 {chat_name} @ 了你（此人近1小时已成功@你{ev.success_60m}次，好感{ev.affinity:+.2f}）"
        )
        submitted = self.scheduler.submit_signal(
            WakeSignal(
                reason=WakeReason.AT_BOT,
                priority=50,
                chat_id=saved.chat_id,
                summary=summary,
                interrupt_active=True,
                meta={"sender_id": saved.sender_id, "is_private_dm": is_priv},
            )
        )
        if submitted:
            self.state.record_at_success(saved.sender_id, now=saved.created_at)
            if not is_priv:
                self.state.record_chat_at_response(saved.chat_id, now=saved.created_at)

    async def _handle_groups_sync(self, groups: list[tuple[str, str]]) -> None:
        """启动连上 LLBot 后同步当前在群列表，自动对齐离线期间的进/退群。"""
        res = self.db.sync_active_groups(groups)
        logger.info(
            "已同步当前在群列表：活跃群 %d 个，标记已退出旧群 %d 个",
            res["active"],
            res["marked_left"],
        )

    def _known_group_name(self, chat_id: str) -> str:
        chat = self.db.get_chat(chat_id)
        return chat.name if chat else f"群{chat_id.removeprefix('group:')}"

    async def _handle_group_event(
        self, event_type: str, chat_id: str, chat_name: str, detail: str
    ) -> None:
        """处理机器人自身的进群与退群/被踢通知。"""
        if event_type == "joined":
            chat_name = chat_name or self._known_group_name(chat_id)
            self.db.upsert_chat(chat_id, "group", chat_name, status="active")
            notice_msg = Message(
                chat_id=chat_id,
                chat_type="group",
                sender_id="system",
                sender_name="系统动态",
                content=f"你刚刚加入了群【{chat_name}】",
                is_self=False,
            )
            self.db.append_message(notice_msg, chat_name=chat_name)
            logger.info("感知到加入新群: %s (%s)", chat_name, chat_id)
            self.scheduler.submit_signal(
                WakeSignal(
                    reason=WakeReason.CUSTOM_HOOK,
                    priority=35,
                    chat_id=chat_id,
                    summary=f"刚加入了新群【{chat_name}】，可以决定要不要进群冒个泡或先潜水观察",
                    interrupt_active=False,
                )
            )
        elif event_type == "left":
            chat_info = self.db.get_chat(chat_id)
            label = chat_info.name if chat_info else chat_name
            self.outbox.cancel_chat(chat_id, reason="left")
            self.db.mark_chat_left(chat_id)
            logger.info("感知到已离开/被移出群: %s (%s, %s)", label, chat_id, detail)
            if self.scheduler.is_session_active:
                self.bus.push_notice(f"你已退出或被移出群【{label}】({chat_id})", interrupt_listen=False)
        elif event_type == "renamed":
            self.db.update_chat_name(chat_id, chat_name)

    async def _safe_cap_on_message(self, cap: Capability, msg: Message) -> None:
        try:
            await cap.on_message(msg, self)
        except Exception:
            logger.exception("Capability %s on_message 异常", cap.name)

    async def trigger_manual_wake(
        self,
        reason: WakeReason = WakeReason.HEARTBEAT,
        summary: str = "手动触发唤醒",
        chat_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> SessionOutcome:
        """供仿真器、调试或自定义 Hook 直接触发一次清醒周期。"""
        eff_meta: dict[str, Any] = {"manual_wake": True}
        if meta:
            eff_meta.update(meta)
        return await self.scheduler.run_session_once(
            WakeSignal(
                reason=reason,
                priority=30,
                chat_id=chat_id,
                summary=summary,
                meta=eff_meta,
            )
        )

    async def start(self) -> None:
        await self.transport.start()
        if self.webui is not None:
            await self.webui.start()
        await self.scheduler.start()

    async def stop(self) -> None:
        # 先停止收包并落盘已接纳的入站事件，再关停其下游。
        await self.transport.stop()
        for task in self._cap_message_tasks:
            task.cancel()
        await asyncio.gather(*self._cap_message_tasks, return_exceptions=True)
        await self.scheduler.stop()
        await self.outbox.stop()
        if self.webui is not None:
            await self.webui.stop()
        await self.bus.wait_background_tasks(timeout=5.0, cancel_pending=True)
        await self.llm.close()
        self.db.close()
