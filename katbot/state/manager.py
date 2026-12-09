"""KatBot 统一状态门面（BotState）。

将机器人的 6 大核心状态域收口到单一独立模块，供调度器（CognitiveScheduler）、
Wake 上下文编排器（WakeContextBuilder）、对话执行器（AgentSessionRunner）以及
ToolBroker 统一访问，彻底消除状态读写在各层散落的问题：

1. `short_term`（短期记忆截断 + 上一次唤醒行为）：Handoff 备忘、最后 5-10 句原文尾巴、LastWakeRecord；
2. `plans`（计划干的事情）：自主待办计划栈与到点巡检；
3. `long_term`（长期记忆库）：FTS5 + Embedding 混合检索、随机联想、所见即所记巩固与遗忘归档；
4. `people`（人物相关印象）：首次硬编码唯一称呼、改名追踪、个人印象、交流频率统计与 @ 回复意愿门控；
5. `psyche`（拟人身心状态）：生物节律状态机（ACTIVE/RESTING/SLEEPING）+ 社交电量负反馈稳态。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..config import KatBotConfig
from ..llm.base import BaseLLMClient
from ..store.db import KatBotDB
from ..store.models import (
    HandoffState,
    LastWakeRecord,
    MemoryItem,
    Message,
    PlanItem,
    SessionClosedEvent,
    UserProfile,
    WakeReason,
    WakeSignal,
)
from .long_term import LongTermMemoryState
from .people import AtGateEvaluation, PeopleStateManager
from .plans import PlanStateManager
from .psyche import PsycheSnapshot, PsycheStateManager, RhythmState
from .short_term import ShortTermStateManager
from .tools import register_state_tools

if TYPE_CHECKING:
    from ..prompts.manager import PromptManager
    from ..tools.registry import ToolBroker


@dataclass(slots=True)
class SessionBudget:
    """由 BotState（身心稳态）在 Session 启动或切入 ACTIVE 时统一裁定的本轮执行预算。"""

    max_messages: int
    max_steps: int
    max_duration: float
    is_active: bool
    psyche: PsycheSnapshot
    trace_summary: str


@dataclass(slots=True)
class WakeStateSnapshot:
    """一次唤醒瞬间所需的全部内部状态快照（供 WakeContextBuilder 渲染，无需直接碰各子表）。"""

    psyche: PsycheSnapshot
    handoff: HandoffState
    last_wake: LastWakeRecord | None
    pending_plans: list[PlanItem]
    serendipity_sparks: list[MemoryItem]

    rhythm_line: str
    handoff_section: str
    plans_section: str
    serendipity_section: str


class BotState:
    """机器人全部内部状态的唯一统一门面。"""

    def __init__(
        self,
        *,
        cfg: KatBotConfig,
        db: KatBotDB,
        llm: BaseLLMClient,
        prompts: PromptManager | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db

        # 组装 6 大状态域（short_term 同时承载 [1] 短期截断 与 [2] 上次唤醒行为）
        self.people = PeopleStateManager(db, cfg.profiles, cfg.bot)
        self.short_term = ShortTermStateManager(
            db, cfg.horizon, bot_cfg=cfg.bot, people=self.people
        )
        self.plans = PlanStateManager(db)
        self.long_term = LongTermMemoryState(
            db,
            llm,
            cfg.memory,
            cfg.horizon,
            prompts=prompts,
            bot_cfg=cfg.bot,
            people=self.people,
            short_term=self.short_term,
        )
        self.psyche = PsycheStateManager(db, cfg.rhythm, cfg.homeostasis, cfg.session)

    # ------------------------------------------------------------------
    # 工具注册入口：统一向 ToolBroker 暴露状态类 Tool
    # ------------------------------------------------------------------

    def register_tools(self, broker: ToolBroker) -> None:
        """向 ToolBroker 注册所有状态读写 Tool（含隐藏按需工具 rename_person）。"""
        register_state_tools(broker, self)

    # ------------------------------------------------------------------
    # 面向 Plane 1 入站层与聊天工具的统一接口
    # ------------------------------------------------------------------

    def observe_incoming_sender(
        self,
        user_id: str,
        nickname: str,
        *,
        card: str = "",
        raw_nickname: str = "",
        is_admin: bool = False,
    ) -> UserProfile | None:
        """收到消息时 0-Token 硬编码首次起名并同步最新名片/别名。"""
        return self.people.observe_sender(
            user_id,
            nickname,
            card=card,
            raw_nickname=raw_nickname,
            is_admin=is_admin,
        )

    def format_speaker_label(
        self,
        user_id: str,
        current_name: str = "",
        *,
        show_current_alias: bool = True,
    ) -> str:
        return self.people.format_speaker_label(
            user_id, current_name, show_current_alias=show_current_alias
        )

    def get_canonical_name(self, user_id: str, fallback_name: str = "") -> str:
        return self.people.get_canonical_name(user_id, fallback_name)

    def format_speaker_briefs(self, sender_ids: list[str]) -> str:
        return self.people.format_briefs_for_speakers(sender_ids)

    def roll_at_acceptance(
        self,
        user_id: str,
        *,
        now: float | None = None,
        rng_value: float | None = None,
    ) -> tuple[bool, AtGateEvaluation]:
        return self.people.roll_at_acceptance(user_id, now=now, rng_value=rng_value)

    def record_at_success(self, user_id: str, now: float | None = None) -> None:
        self.people.record_at_success(user_id, now=now)

    async def handle_session_closed(self, event: SessionClosedEvent) -> None:
        """订阅 SessionClosedEvent：后台异步巩固长期记忆并顺带更新人物印象。"""
        await self.long_term.handle_session_closed(event)

    # ------------------------------------------------------------------
    # 面向调度器（CognitiveScheduler）的统一接口
    # ------------------------------------------------------------------

    def evaluate_psyche(
        self,
        now: float | None = None,
        *,
        is_admin_wake: bool = False,
    ) -> PsycheSnapshot:
        return self.psyche.evaluate(now, is_admin_wake=is_admin_wake)

    def maybe_decay_rhythm(self, now: float | None = None) -> RhythmState:
        return self.psyche.maybe_decay(now)

    def is_sleeping(self) -> bool:
        return self.psyche.is_sleeping()

    def should_ignore_at_during_sleep(self, now: float | None = None) -> bool:
        return self.psyche.should_ignore_at_during_sleep(now)

    def compute_at_cooldown(self, now: float | None = None) -> float:
        return self.psyche.compute_at_cooldown(now)

    def compute_next_tick_delay(self, now: float | None = None) -> float:
        return self.psyche.compute_next_tick_delay(now)

    def on_strong_wake(self, now: float | None = None) -> None:
        self.psyche.on_strong_wake(now)

    def get_due_plans(self, now: float | None = None) -> list[PlanItem]:
        return self.plans.get_due(now)

    def run_rest_maintenance(self, now: float | None = None) -> tuple[bool, int]:
        """检查是否到达休息期维护周期；若到达则执行长期记忆衰减归档，返回 (是否执行, 归档条数)。"""
        if not self.psyche.should_run_rest_maintenance(now):
            return False, 0
        archived = self.long_term.run_decay_maintenance()
        return True, archived

    def on_session_finished(
        self,
        *,
        sent_any: bool = False,
        next_mode: str = "",
        next_wake_hint: str = "",
        now: float | None = None,
    ) -> None:
        self.psyche.rhythm.on_session_finished(
            sent_any=sent_any,
            next_mode=next_mode,
            next_wake_hint=next_wake_hint,
            now=now,
        )

    # ------------------------------------------------------------------
    # 面向 WakeContextBuilder 与 AgentSessionRunner 的统一接口
    # ------------------------------------------------------------------

    def build_wake_snapshot(
        self,
        signal: WakeSignal,
        now: float | None = None,
    ) -> WakeStateSnapshot:
        """一次性采集本次唤醒所需的 6 大状态域快照，供 WakeContextBuilder 直接渲染。"""
        ts = now if now is not None else time.time()
        psyche_snap = self.psyche.evaluate(
            ts, is_admin_wake=(signal.reason == WakeReason.ADMIN_MESSAGE)
        )
        handoff = self.short_term.load_handoff()
        last_wake = self.short_term.load_last_wake()
        pending_plans = self.plans.list_pending(limit=6)
        sparks = (
            self.long_term.sample_serendipity()
            if signal.reason in (WakeReason.HEARTBEAT, WakeReason.PLAN_DUE)
            else []
        )

        return WakeStateSnapshot(
            psyche=psyche_snap,
            handoff=handoff,
            last_wake=last_wake,
            pending_plans=pending_plans,
            serendipity_sparks=sparks,
            rhythm_line=psyche_snap.combined_label,
            handoff_section=self.short_term.format_wake_section(handoff, last_wake, ts),
            plans_section=self.plans.format_wake_section(pending_plans, ts),
            serendipity_section=self.long_term.format_serendipity_section(sparks, ts),
        )

    def compute_catchup_bonus(self, now: float | None = None) -> dict[str, float | int]:
        """根据当前积压未读总数与距上次唤醒时长，计算额外的工具调用步数与时长补偿。

        未读越多、距上次醒来间隔越长，允许模型进行更多轮翻阅/速览/查记忆工具调用。
        """
        ts = now if now is not None else time.time()
        unreads = self._db.get_unread_summaries()
        total_unread = sum(u.unread_count for u in unreads)

        since_last_wake = 0.0
        lw = self.short_term.load_last_wake()
        if lw is not None and lw.ended_at > 0:
            since_last_wake = max(0.0, ts - lw.ended_at)
        else:
            ho = self.short_term.load_handoff()
            if ho.short_term_memo and ho.updated_at > 0:
                since_last_wake = max(0.0, ts - ho.updated_at)

        unread_steps = min(6, total_unread // 12)
        gap_steps = min(4, int(since_last_wake // 3600.0))
        extra_steps = min(8, unread_steps + gap_steps)
        extra_duration = float(extra_steps * 8.0)
        return {
            "total_unread": total_unread,
            "since_last_wake_sec": round(since_last_wake, 1),
            "extra_steps": extra_steps,
            "extra_duration_sec": extra_duration,
        }

    def begin_session(self, signal: WakeSignal, started_at: float) -> SessionBudget:
        """Session 启动时从身心稳态 + 未读/唤醒间隔补偿统一计算本轮有效预算。"""
        is_active = self.psyche.rhythm.state == RhythmState.ACTIVE
        psyche_snap = self.psyche.evaluate(
            started_at,
            is_admin_wake=(signal.reason == WakeReason.ADMIN_MESSAGE),
            is_active=is_active,
        )
        h = psyche_snap.homeostasis
        catchup = self.compute_catchup_bonus(started_at)
        extra_steps = int(catchup["extra_steps"])
        extra_dur = float(catchup["extra_duration_sec"])
        base_dur = (
            self._cfg.session.active_max_duration_sec
            if is_active
            else self._cfg.session.max_duration_sec
        )
        max_steps = h.effective_max_steps + extra_steps
        max_dur = base_dur + extra_dur
        mode_tag = "ACTIVE" if is_active else self.psyche.rhythm.state.value.upper()
        bonus_tag = f", catchup=+{extra_steps}steps" if extra_steps > 0 else ""
        trace_desc = (
            f", mode={mode_tag}, fatigue={h.fatigue:+.2f}, quota={h.effective_max_messages}, "
            f"steps={max_steps}{bonus_tag}, m15={h.msgs_15m}, act30={h.active_ratio_30m:.0%}"
        )
        return SessionBudget(
            max_messages=h.effective_max_messages,
            max_steps=max_steps,
            max_duration=max_dur,
            is_active=is_active,
            psyche=psyche_snap,
            trace_summary=trace_desc,
        )

    def elevate_session_to_active(
        self,
        now: float | None = None,
        *,
        is_admin_wake: bool = False,
    ) -> SessionBudget:
        """由模型在对话中主动决定进入 ACTIVE 状态，动态升级本轮连续发言/步数/时长上限。"""
        ts = now if now is not None else time.time()
        self.psyche.enter_active(ts)
        psyche_snap = self.psyche.evaluate(ts, is_admin_wake=is_admin_wake, is_active=True)
        h = psyche_snap.homeostasis
        catchup = self.compute_catchup_bonus(ts)
        extra_steps = int(catchup["extra_steps"])
        extra_dur = float(catchup["extra_duration_sec"])
        return SessionBudget(
            max_messages=h.effective_max_messages,
            max_steps=h.effective_max_steps + extra_steps,
            max_duration=self._cfg.session.active_max_duration_sec + extra_dur,
            is_active=True,
            psyche=psyche_snap,
            trace_summary=(
                f", mode=ACTIVE, fatigue={h.fatigue:+.2f}, quota={h.effective_max_messages}, "
                f"steps={h.effective_max_steps + extra_steps}"
            ),
        )

    def finish_session(
        self,
        *,
        session_id: str,
        signal: WakeSignal,
        started_at: float,
        ended_at: float,
        steps: int,
        close_reason: str,
        focus_chat_id: str | None,
        sent_messages: list[Message],
        close_payload: dict[str, Any],
    ) -> tuple[HandoffState, LastWakeRecord]:
        """Session 结束时同步原子落盘：社交电量遥测 + 短期交接截断 + 上一次唤醒行为记录。"""
        # 1. 登记社交电量与自我统计遥测
        self.psyche.homeostasis.record_session(
            started_at=started_at,
            ended_at=ended_at,
            sent_timestamps=[m.created_at for m in sent_messages],
        )

        # 2. 保存短期记忆截断（交接备忘 + 最后 5-10 句原文尾巴）
        prev_handoff = self.short_term.load_handoff()
        resolved_focus = focus_chat_id or prev_handoff.last_focus_chat_id
        memo = close_payload.get("short_term_memo") or (
            f"本轮因 {close_reason} 结束，共互动 {len(sent_messages)} 条消息。"
        )
        mood = close_payload.get("mood") or prev_handoff.mood or "平静"
        resolved_mode = self.psyche.rhythm.resolve_next_mode(
            next_mode=str(close_payload.get("next_mode") or ""),
            next_wake_hint=str(close_payload.get("next_wake_hint") or ""),
        )

        handoff = self.short_term.build_and_save_handoff(
            short_term_memo=memo,
            mood=mood,
            last_focus_chat_id=resolved_focus,
        )

        # 3. 持久化上一次唤醒行为记录
        last_wake = self.short_term.record_last_wake(
            session_id=session_id,
            wake_reason=signal.reason.value,
            wake_summary=signal.summary,
            close_reason=close_reason,
            steps=steps,
            messages_sent=len(sent_messages),
            focus_chat_id=resolved_focus,
            next_wake_hint=resolved_mode,
            started_at=started_at,
            ended_at=ended_at,
        )
        return handoff, last_wake
