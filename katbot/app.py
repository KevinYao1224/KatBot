"""KatBot 顶层应用装配器（KatBotApp）：将 Plane 1 与 Plane 2 清晰粘合在一起。"""

from __future__ import annotations

import asyncio
import logging

from .bus import AsyncEventBus
from .capabilities.base import Capability
from .capabilities.fun_dice import FunDiceCapability
from .capabilities.self_overview import SelfOverviewCapability
from .config import KatBotConfig
from .llm.base import BaseLLMClient
from .llm.mock_llm import MockLLMClient
from .llm.openai_client import OpenAICompatibleLLMClient
from .memory.manager import MemoryManager
from .memory.profiles import UserProfileManager
from .prompts.manager import PromptManager
from .runtime.context import WakeContextBuilder
from .runtime.homeostasis import HomeostasisMonitor
from .runtime.rhythm import RhythmEngine
from .runtime.scheduler import CognitiveScheduler
from .runtime.session import AgentSessionRunner, SessionOutcome, TraceCallback
from .skills.manager import SkillManager
from .store.db import KatBotDB
from .store.models import Message, WakeReason, WakeSignal
from .tools.builtin_chat import register_chat_tools
from .tools.builtin_memory import register_memory_and_skill_tools
from .tools.registry import ToolBroker
from .transport.base import BaseTransport
from .transport.mock import MockTransport
from .transport.onebot_ws import OneBotReverseWSTransport

logger = logging.getLogger(__name__)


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

        # ---------- Plane 1：底座与能力层 ----------
        self.db = KatBotDB(cfg.db_path)
        self.bus = AsyncEventBus()
        self.prompts = PromptManager(cfg.prompts)
        for issue in self.prompts.validate_all():
            logger.warning("提示词自检提醒: %s", issue)

        self.llm: BaseLLMClient = llm or self._build_llm(cfg)
        self.transport: BaseTransport = transport or self._build_transport(cfg)
        self.profiles = UserProfileManager(self.db, cfg.profiles, cfg.bot)
        self.memory = MemoryManager(
            self.db,
            self.llm,
            cfg.memory,
            cfg.horizon,
            prompts=self.prompts,
            bot_cfg=self.cfg.bot,
            profiles=self.profiles,
        )
        self.skills = SkillManager(cfg.skills_dir)
        self.broker = ToolBroker()
        self.capabilities: list[Capability] = []

        # 注册内置核心工具（聊天视野 / 连聊 / 退场 / 记忆 / 人物档案 / 计划 / Skill）
        register_chat_tools(
            self.broker,
            cfg=self.cfg,
            db=self.db,
            transport=self.transport,
            llm=self.llm,
            bus=self.bus,
            prompts=self.prompts,
            profiles=self.profiles,
        )
        register_memory_and_skill_tools(
            self.broker,
            db=self.db,
            memory=self.memory,
            skills=self.skills,
            profiles=self.profiles,
        )

        # 默认挂载内置源码扩展，也可由外部完全自定义传入
        default_caps: list[Capability] = [FunDiceCapability(), SelfOverviewCapability()]
        for cap in (capabilities if capabilities is not None else default_caps):
            self.register_capability(cap)

        # ---------- Plane 2：调度与认知会话层 ----------
        self.rhythm = RhythmEngine(cfg.rhythm)
        self.homeostasis = HomeostasisMonitor(self.db, cfg.homeostasis, cfg.session)
        self.context_builder = WakeContextBuilder(
            cfg=self.cfg,
            db=self.db,
            memory=self.memory,
            skills=self.skills,
            rhythm=self.rhythm,
            prompts=self.prompts,
            homeostasis=self.homeostasis,
        )
        self.session_runner = AgentSessionRunner(
            cfg=self.cfg,
            llm=self.llm,
            broker=self.broker,
            context_builder=self.context_builder,
            memory=self.memory,
            bus=self.bus,
            prompts=self.prompts,
            homeostasis=self.homeostasis,
            on_trace=on_trace,
        )
        self.scheduler = CognitiveScheduler(
            cfg=self.cfg,
            db=self.db,
            bus=self.bus,
            rhythm=self.rhythm,
            runner=self.session_runner,
            memory=self.memory,
            homeostasis=self.homeostasis,
            wake_blocks_provider=self._collect_capability_wake_blocks,
            rest_maintenance_hook=self._run_capability_rest_ticks,
        )

        # 连接双平面异步通道：
        # 1) Transport 收消息与进退群动态 -> 异步落库 + 投递唤醒/新消息信号
        self.transport.set_on_message(self._handle_incoming_message)
        self.transport.set_on_group_event(self._handle_group_event)
        self.transport.set_on_groups_sync(self._handle_groups_sync)
        # 2) Session 结束 -> 异步交由记忆系统后台沉淀（所见即所记）
        self.bus.on_session_closed(self.memory.handle_session_closed)

    @staticmethod
    def _build_llm(cfg: KatBotConfig) -> BaseLLMClient:
        if cfg.llm.provider == "mock":
            return MockLLMClient()
        return OpenAICompatibleLLMClient(cfg.llm)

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
        saved = self.db.append_message(msg, chat_name=chat_name)
        # 通知正在 listen_chat 的连续对话等待器
        self.bus.notify_chat_message(saved)

        # 旁路通知源码扩展（非阻塞异步派发）
        for cap in self.capabilities:
            asyncio.create_task(self._safe_cap_on_message(cap, saved))

        # 判断是否属于需要立即唤醒 / 旁路打断的特殊消息
        is_admin = self.cfg.bot.is_admin(saved.sender_id)
        is_special_private = (
            saved.chat_type == "private"
            and saved.sender_id in self.cfg.bot.special_private_ids
        )
        # 0-Token 首次见面硬编码唯一命名 + 刷新群名片/昵称别名（绝不放到对话 Session 中）
        raw_sender = saved.raw.get("sender") if isinstance(saved.raw, dict) else None
        raw_card = str(raw_sender.get("card") or "") if isinstance(raw_sender, dict) else ""
        raw_nick = str(raw_sender.get("nickname") or "") if isinstance(raw_sender, dict) else ""
        self.profiles.observe_sender(
            saved.sender_id,
            saved.sender_name,
            card=raw_card,
            raw_nickname=raw_nick,
            is_admin=is_admin,
        )
        speaker_label = self.profiles.format_speaker_label(saved.sender_id, saved.sender_name)

        if is_admin:
            dm_hint = "（开发者私聊，请必然回应）" if saved.chat_type == "private" else ""
            self.scheduler.submit_signal(
                WakeSignal(
                    reason=WakeReason.ADMIN_MESSAGE,
                    priority=80,
                    chat_id=saved.chat_id,
                    summary=f"{speaker_label} 在 {chat_name} 发来消息{dm_hint}",
                    interrupt_active=True,
                )
            )
        elif is_special_private:
            self.scheduler.submit_signal(
                WakeSignal(
                    reason=WakeReason.SPECIAL_PRIVATE,
                    priority=70,
                    chat_id=saved.chat_id,
                    summary=f"{speaker_label} 发来私聊消息",
                    interrupt_active=True,
                )
            )
        elif saved.is_at_bot:
            # 普通群友 @ 走个体硬性概率门控（默认 50% 忽略 + 单人频率负反馈 + 好感修正）
            accepted, ev = self.profiles.roll_at_acceptance(
                saved.sender_id, now=saved.created_at
            )
            if not accepted:
                logger.info(
                    "个体 @ 概率门控忽略普通群友 @: user=%s(%s) p_accept=%.0f%% (ok60m=%d/%.1f, att15m=%d, aff=%+.2f)",
                    speaker_label,
                    saved.sender_id,
                    ev.accept_prob * 100,
                    ev.success_60m,
                    ev.target_per_hour,
                    ev.attempts_15m,
                    ev.affinity,
                )
                return

            submitted = self.scheduler.submit_signal(
                WakeSignal(
                    reason=WakeReason.AT_BOT,
                    priority=50,
                    chat_id=saved.chat_id,
                    summary=(
                        f"{speaker_label} 在 {chat_name} @ 了你"
                        f"（此人近1小时已成功@你{ev.success_60m}次，好感{ev.affinity:+.2f}）"
                    ),
                    interrupt_active=True,
                )
            )
            if submitted:
                self.profiles.record_at_success(saved.sender_id, now=saved.created_at)
        # 其他普通群聊/普通私聊消息仅静默留在蓄水池中，等待节律心跳自然查阅

    async def _handle_groups_sync(self, groups: list[tuple[str, str]]) -> None:
        """启动连上 LLBot 后同步当前在群列表，自动对齐离线期间的进/退群。"""
        res = self.db.sync_active_groups(groups)
        logger.info(
            "已同步当前在群列表：活跃群 %d 个，标记已退出旧群 %d 个",
            res["active"],
            res["marked_left"],
        )

    async def _handle_group_event(
        self, event_type: str, chat_id: str, chat_name: str, detail: str
    ) -> None:
        """处理机器人自身的进群与退群/被踢通知。"""
        if event_type == "joined":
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
            self.db.mark_chat_left(chat_id)
            logger.info("感知到已离开/被移出群: %s (%s, %s)", label, chat_id, detail)
            if self.scheduler.is_session_active:
                self.bus.push_notice(f"你已退出或被移出群【{label}】({chat_id})", interrupt_listen=False)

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
    ) -> SessionOutcome:
        """供仿真器、调试或自定义 Hook 直接触发一次清醒周期。"""
        return await self.scheduler.run_session_once(
            WakeSignal(reason=reason, priority=30, chat_id=chat_id, summary=summary)
        )

    async def start(self) -> None:
        await self.transport.start()
        await self.scheduler.start()

    async def stop(self) -> None:
        await self.scheduler.stop()
        await self.transport.stop()
        await self.bus.wait_background_tasks(timeout=5.0)
        await self.llm.close()
        self.db.close()
