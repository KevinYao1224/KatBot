"""KatBot 统一状态门面（BotState）。

将机器人的全部内部状态收口到单一独立模块，供调度器（CognitiveScheduler）、
Wake 上下文编排器（WakeContextBuilder）、对话执行器（AgentSessionRunner）、
WebUI 与 ToolBroker 统一访问：

1. `short_term`（短期记忆截断 + 上一次唤醒行为）：Handoff 备忘、最后 5-10 句原文尾巴、LastWakeRecord；
2. `plans`（计划干的事情）：自主待办计划栈与到点巡检；
3. `long_term`（长期记忆库）：FTS5 + Embedding 混合检索、随机联想、所见即所记巩固与遗忘归档；
4. `people`（人物相关印象）：首次硬编码唯一称呼、改名追踪、个人印象、交流频率与融合精力/ROI 的 @ 意愿门控；
5. `psyche`（拟人身心状态）：生物节律 + Token 双池精力引擎 + 极简防刷屏刹车 + 心情条 + 开发者投喂 Token；
6. `roi`（预期消耗与心情收益性价比）：统计每个用户与每个群的心情条件概率与能耗比，驱动 @ 意愿、心跳预判与红点选群排序。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..config import KatBotConfig
from ..llm.base import BaseLLMClient
from ..runtime.policy import SessionPolicy, resolve_session_policy
from ..store.db import KatBotDB
from ..store.models import (
    HandoffState,
    LastWakeRecord,
    MemoryItem,
    Message,
    ObservedSpan,
    PlanItem,
    SessionClosedEvent,
    UnreadSummary,
    UserProfile,
    WakeReason,
    WakeSignal,
)
from .console import DeveloperConsoleManager
from .energy import local_month_bounds
from .long_term import LongTermMemoryState
from .people import AtGateEvaluation, PeopleStateManager
from .plans import NoteMutationResult, PlanStateManager
from .proactive import ProactiveCandidate, ProactiveEvaluation, ProactiveTopicManager
from .psyche import PsycheSnapshot, PsycheStateManager, RhythmState, local_day_key
from .roi import ROIEvaluation, ROIStateManager
from .short_term import ShortTermStateManager
from .tools import register_state_tools

if TYPE_CHECKING:
    from ..prompts.manager import PromptManager
    from ..tools.registry import ToolBroker

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SessionBudget:
    """由 BotState（身心稳态 + 未读/唤醒间隔补偿 + SessionPolicy）统一裁定的本轮执行预算。"""

    max_messages: int
    max_steps: int
    max_duration: float
    is_active: bool
    psyche: PsycheSnapshot
    trace_summary: str
    policy: SessionPolicy | None = None


@dataclass(slots=True)
class WakeStateSnapshot:
    """一次唤醒瞬间所需的全部内部状态快照（供 WakeContextBuilder 渲染）。"""

    psyche: PsycheSnapshot
    handoff: HandoffState
    last_wake: LastWakeRecord | None
    pending_plans: list[PlanItem]
    serendipity_sparks: list[MemoryItem]
    pending_feeds: list[dict[str, Any]]

    rhythm_line: str
    handoff_section: str
    plans_section: str
    serendipity_section: str
    feeds_section: str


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

        self.people = PeopleStateManager(db, cfg.profiles, cfg.bot)
        self.short_term = ShortTermStateManager(
            db, cfg.horizon, bot_cfg=cfg.bot, people=self.people
        )
        self.plans = PlanStateManager(db, cfg.memory, people=self.people)
        self.long_term = LongTermMemoryState(
            db,
            llm,
            cfg.memory,
            cfg.horizon,
            prompts=prompts,
            bot_cfg=cfg.bot,
            people=self.people,
            short_term=self.short_term,
            thinking_cfg=cfg.thinking,
        )
        self.psyche = PsycheStateManager(
            db,
            cfg.rhythm,
            cfg.energy,
            cfg.session,
            homeostasis_cfg=cfg.homeostasis,
            full_cfg=cfg,
        )
        self.roi = ROIStateManager(db, cfg.energy)
        self.proactive = ProactiveTopicManager(db, cfg.energy, cfg.rhythm)
        self.console = DeveloperConsoleManager(
            db=db,
            cfg=cfg,
            psyche=self.psyche,
            long_term=self.long_term,
            people=self.people,
            plans=self.plans,
        )

        self.psyche.energy_engine.bind_client(llm)

    # ------------------------------------------------------------------
    # 工具注册入口：统一向 ToolBroker 暴露状态类 Tool
    # ------------------------------------------------------------------

    def register_tools(self, broker: ToolBroker) -> None:
        register_state_tools(broker, self)

    # ------------------------------------------------------------------
    # 开发者投喂 Token 接口（WebUI / CLI 共享，无需重启热生效）
    # ------------------------------------------------------------------

    def feed_tokens(
        self,
        amount: int,
        *,
        note: str = "",
        source: str = "cli",
        notify_ai: bool = True,
        console_message: str = "",
        now: float | None = None,
    ) -> dict[str, Any]:
        return self.console.feed_tokens(
            amount,
            note=note,
            source=source,
            notify_ai=notify_ai,
            console_message=console_message,
            now=now,
        )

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
        chat_id: str = "",
        chat_name: str = "",
        chat_type: str = "",
        is_admin: bool = False,
    ) -> UserProfile | None:
        return self.people.observe_sender(
            user_id,
            nickname,
            card=card,
            raw_nickname=raw_nickname,
            chat_id=chat_id,
            chat_name=chat_name,
            chat_type=chat_type,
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

    def format_speaker_briefs(
        self,
        sender_ids: list[str],
        *,
        trigger_user_id: str | None = None,
        preview_earliest_ts: float = 0.0,
        preview_earliest_ts_by_uid: dict[str, float] | None = None,
        now: float | None = None,
    ) -> str:
        return self.people.format_briefs_for_speakers(
            sender_ids,
            trigger_user_id=trigger_user_id,
            preview_earliest_ts=preview_earliest_ts,
            preview_earliest_ts_by_uid=preview_earliest_ts_by_uid,
            now=now,
        )

    def evaluate_at_gate(
        self,
        user_id: str,
        now: float | None = None,
        *,
        is_private: bool = False,
    ) -> AtGateEvaluation:
        """统一评估某用户此刻 @Bot 或普通私聊的接受概率（融合 Token 精力、用户 ROI、精力死区意愿乘子与私聊权重）。"""
        ts = now if now is not None else time.time()
        e_snap = self.psyche.energy_engine.evaluate(ts)
        roi_ev = self.roi.evaluate(f"user:{user_id}", ts)
        ea_snap = self.psyche.energy_pace.evaluate(ts)
        priv_mult = float(self._cfg.profiles.private_at_prob_mult) if is_private else 1.0
        prob_mult = max(0.0, ea_snap.at_willingness_mult * priv_mult)
        return self.people.evaluate_at_gate(
            user_id,
            ts,
            energy_factor=e_snap.at_energy_multiplier,
            roi_factor=roi_ev.at_roi_mult,
            prob_mult=prob_mult,
            p_joy=roi_ev.p_joy,
            expected_cost_tokens=roi_ev.expected_cost_tokens,
            roi=roi_ev.roi,
        )

    def roll_at_acceptance(
        self,
        user_id: str,
        *,
        now: float | None = None,
        rng_value: float | None = None,
        is_private: bool = False,
    ) -> tuple[bool, AtGateEvaluation]:
        ts = now if now is not None else time.time()
        e_snap = self.psyche.energy_engine.evaluate(ts)
        roi_ev = self.roi.evaluate(f"user:{user_id}", ts)
        ea_snap = self.psyche.energy_pace.evaluate(ts)
        priv_mult = float(self._cfg.profiles.private_at_prob_mult) if is_private else 1.0
        prob_mult = max(0.0, ea_snap.at_willingness_mult * priv_mult)
        return self.people.roll_at_acceptance(
            user_id,
            now=ts,
            rng_value=rng_value,
            energy_factor=e_snap.at_energy_multiplier,
            roi_factor=roi_ev.at_roi_mult,
            prob_mult=prob_mult,
            p_joy=roi_ev.p_joy,
            expected_cost_tokens=roi_ev.expected_cost_tokens,
            roi=roi_ev.roi,
        )

    def evaluate_at_gate_batch(
        self,
        profiles: list[UserProfile],
        now: float | None = None,
        *,
        is_private: bool = False,
    ) -> dict[str, AtGateEvaluation]:
        """批量评估一组用户的 @ 概率门控（O(1) 数据库查询，专供 WebUI /api/users 消除 N+1）。"""
        ts = now if now is not None else time.time()
        e_snap = self.psyche.energy_engine.evaluate(ts)
        ea_snap = self.psyche.energy_pace.evaluate(ts)
        normal_counts = self._db.count_normal_messages_since_grouped(ts - 3600.0)
        roi_rows = {
            str(r["entity_key"]): r
            for r in self._db.list_roi_stats(prefix="user:", limit=5000)
        }
        priv_mult = float(self._cfg.profiles.private_at_prob_mult) if is_private else 1.0
        prob_mult = max(0.0, ea_snap.at_willingness_mult * priv_mult)
        out: dict[str, AtGateEvaluation] = {}
        for prof in profiles:
            uid = prof.user_id
            roi_ev = self.roi.evaluate_from_stat(f"user:{uid}", roi_rows.get(f"user:{uid}"), now=ts)
            out[uid] = self.people.evaluate_at_gate(
                uid,
                ts,
                energy_factor=e_snap.at_energy_multiplier,
                roi_factor=roi_ev.at_roi_mult,
                prob_mult=prob_mult,
                p_joy=roi_ev.p_joy,
                expected_cost_tokens=roi_ev.expected_cost_tokens,
                roi=roi_ev.roi,
                normal_msgs_60m=normal_counts.get(uid, 0),
                profile=prof,
            )
        return out

    def record_at_success(self, user_id: str, now: float | None = None) -> None:
        self.people.record_at_success(user_id, now=now)

    def record_chat_visit(self, chat_id: str, now: float | None = None) -> None:
        self.proactive.record_chat_visit(chat_id, now=now)

    def record_chat_at_response(self, chat_id: str, now: float | None = None) -> None:
        self.proactive.record_chat_at_response(chat_id, now=now)

    def evaluate_proactive(self, now: float | None = None) -> ProactiveEvaluation:
        ts = now if now is not None else time.time()
        psyche_snap = self.psyche.evaluate(ts)
        return self.proactive.evaluate(
            energy_snap=psyche_snap.energy,
            mood_snap=psyche_snap.mood,
            energy_adaptive=psyche_snap.energy_adaptive,
            roi_mgr=self.roi,
            now=ts,
        )

    def maybe_trigger_proactive_topic(
        self,
        *,
        elapsed_sec: float,
        now: float | None = None,
        rng_value: float | None = None,
    ) -> tuple[ProactiveCandidate | None, ProactiveEvaluation, float]:
        ts = now if now is not None else time.time()
        psyche_snap = self.psyche.evaluate(ts)
        return self.proactive.maybe_roll_trigger(
            elapsed_sec=elapsed_sec,
            energy_snap=psyche_snap.energy,
            mood_snap=psyche_snap.mood,
            energy_adaptive=psyche_snap.energy_adaptive,
            roi_mgr=self.roi,
            now=ts,
            rng_value=rng_value,
        )

    def reset_adaptive_controllers(self, now: float | None = None) -> dict[str, Any]:
        return self.psyche.reset_adaptive_controllers(now)

    def evaluate_group_roi(self, chat_id: str, now: float | None = None) -> ROIEvaluation:
        return self.roi.evaluate(chat_id, now)

    def allow_skim_llm(self, now: float | None = None) -> bool:
        return self.psyche.energy_engine.evaluate(now).allow_skim_llm

    async def apply_midterm_notes_async(
        self,
        notes_payload: Any,
        *,
        chat_id: str | None = None,
        now: float | None = None,
    ) -> NoteMutationResult:
        """执行 close_session / send_message 中携带的 notes 批量操作（含 ping / promote / people），并晋升达标旧条目。"""
        ts = now if now is not None else time.time()
        generation = self._db.memory_work_generation()
        res = self.plans.apply_batch_ops(notes_payload, chat_id=chat_id, now=ts)
        if isinstance(notes_payload, dict) and notes_payload.get("people"):
            updated_people = self.people.apply_subjective_notes(notes_payload.get("people"), now=ts)
            if updated_people:
                res.people_updated.extend(updated_people)
        for req in res.requested_promotes:
            try:
                mem = await self.long_term.promote_midterm_item(
                    req.item,
                    category=req.category,
                    extra_person_ids=req.extra_person_ids,
                    now=ts,
                    expected_generation=generation,
                )
                if mem is not None:
                    updated = self.plans.mark_promoted_to_ltm(
                        req.item.id, remove_from_board=True, now=ts
                    )
                    res.promoted.append(updated or req.item)
            except Exception:
                logger.exception("中期记忆 #%d 显式沉淀长期记忆失败（已忽略）", req.item.id)
        for ev_item in res.promotable_evicted:
            try:
                mem = await self.long_term.promote_midterm_item(
                    ev_item, now=ts, expected_generation=generation,
                )
                if mem is not None:
                    self.plans.mark_promoted_to_ltm(ev_item.id, remove_from_board=False, now=ts)
            except Exception:
                logger.exception("被淘汰中期记忆 #%d 自动晋升长期记忆失败（已忽略）", ev_item.id)
        return res

    async def promote_due_midterm_items(
        self, now: float | None = None, *, expected_generation: int | None = None
    ) -> int:
        """扫描并晋升所有满足复用/续火门槛的中期记忆池条目（晋升后默认立即移出中期板释放槽位）。"""
        ts = now if now is not None else time.time()
        generation = self._db.memory_work_generation()
        if expected_generation is not None and generation != expected_generation:
            return 0
        promotable = self.plans.collect_promotable_items(ts)
        promoted_cnt = 0
        for item in promotable:
            try:
                mem = await self.long_term.promote_midterm_item(
                    item, now=ts, expected_generation=generation,
                )
                if mem is not None:
                    self.plans.mark_promoted_to_ltm(item.id, now=ts)
                    promoted_cnt += 1
            except Exception:
                logger.exception("中期记忆池 #%d 周期自动晋升长期记忆失败（已忽略）", item.id)
        return promoted_cnt

    async def handle_session_closed(self, event: SessionClosedEvent) -> None:
        """订阅 SessionClosedEvent：按当前 Token 精力等级执行后台巩固 + 顺手检查中期记忆池自动晋升与过期清理。"""
        e_snap = self.psyche.energy_engine.evaluate(event.ended_at)
        res = await self.long_term.handle_session_closed(
            event,
            consolidation_mode=e_snap.consolidation_mode,
            batch_min_msgs=self._cfg.energy.consolidation_batch_min_msgs,
        )
        await self.promote_due_midterm_items(now=event.ended_at, expected_generation=event.memory_generation)
        self.plans.expire_stale_items(now=event.ended_at, skip_promotable=False)
        interesting = int(res.get("interesting_memories") or 0)
        if interesting > 0:
            bonus = min(6.0, interesting * 3.0)
            self.psyche.mood.apply_delta(bonus, vibe="memory_spark", now=time.time())
            if event.focus_chat_id:
                self.roi.add_memory_joy_bonus(event.focus_chat_id, mood_bonus=bonus)
            if event.trigger_user_id:
                self.roi.add_memory_joy_bonus(f"user:{event.trigger_user_id}", mood_bonus=bonus)

    async def maybe_run_sleep_consolidation(
        self,
        *,
        force: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        """v1.14.0 夜晚睡眠期全局记忆整理入口（先执行中期池晋升，再注入人格+中期池+今日新旧记忆+观察片段一次巩固，最后处理中期复盘与衰减归档）。"""
        ts = now if now is not None else time.time()
        if not self._cfg.memory.enable_background_consolidation:
            return {"ran": False, "skipped_reason": "disabled", "applied": 0}
        if not force:
            due, reason = self.long_term.should_run_sleep_consolidation(ts)
            if not due:
                return {"ran": False, "skipped_reason": reason, "applied": 0}
        generation = self._db.memory_work_generation()
        promoted = await self.promote_due_midterm_items(now=ts, expected_generation=generation)
        plans_text = self.plans.format_wake_section(now=ts)
        stats = await self.long_term.run_sleep_consolidation(
            plans_text=plans_text, force=force, now=ts, expected_generation=generation,
        )
        if stats.get("ran"):
            midterm_promoted = 0
            midterm_dropped = 0
            for act in stats.get("midterm_actions") or []:
                pid = int(act.get("id") or 0)
                if pid <= 0:
                    continue
                item = self.plans.get_item(pid)
                if item is None or item.status != "pending":
                    continue
                if act.get("action") == "promote":
                    try:
                        mem = await self.long_term.promote_midterm_item(
                            item,
                            category=str(act.get("category") or ""),
                            now=ts,
                            expected_generation=generation,
                        )
                        if mem is not None:
                            self.plans.mark_promoted_to_ltm(pid, remove_from_board=True, now=ts)
                            midterm_promoted += 1
                    except Exception:
                        logger.exception("睡眠整理晋升中期记忆 #%d 失败（已忽略）", pid)
                elif act.get("action") == "drop":
                    self.plans.remove_note(pid, status="done")
                    midterm_dropped += 1
            expired_midterm = self.plans.expire_stale_items(now=ts, skip_promotable=False)
            archived = self.long_term.run_decay_maintenance()
            stats["promoted_before_sleep"] = promoted
            stats["midterm_promoted_in_sleep"] = midterm_promoted
            stats["midterm_dropped_in_sleep"] = midterm_dropped
            stats["midterm_expired_after_sleep"] = len(expired_midterm)
            stats["archived_after_sleep"] = archived
            planner = self.psyche.energy_engine.planner
            eff_used = float(stats.get("effective_tokens") or 0.0)
            if planner is not None and eff_used > 0:
                planner.costs.record_observation(
                    variant_key="sleep_consolidate",
                    effective_tokens=eff_used,
                    steps=1,
                    prompt_tokens=int(stats.get("prompt_tokens") or 0),
                    cached_tokens=int(stats.get("cached_tokens") or 0),
                    completion_tokens=int(stats.get("completion_tokens") or 0),
                    now=ts,
                )
        return stats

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

    def compute_next_tick_delay(
        self, now: float | None = None, *, consume_override: bool = True
    ) -> float:
        return self.psyche.compute_next_tick_delay(now, consume_override=consume_override)

    def record_rest_tick(self, *, woke: bool) -> None:
        planner = self.psyche.energy_engine.planner
        if planner is not None:
            planner.costs.record_rest_tick_check(woke_llm=woke)

    def on_strong_wake(self, now: float | None = None) -> None:
        self.psyche.on_strong_wake(now)

    def get_due_plans(self, now: float | None = None) -> list[PlanItem]:
        return self.plans.get_due(now)

    def should_wake_for_heartbeat(
        self,
        unreads: list[UnreadSummary],
        now: float | None = None,
    ) -> tuple[bool, str, UnreadSummary | None]:
        """结合 Token 双池精力等级与各未读群预期 ROI，0-Token 预判本次心跳是否值得唤醒。"""
        if not unreads:
            return False, "no_unread", None
        ts = now if now is not None else time.time()
        has_at = any(u.has_at_bot for u in unreads)
        has_admin_dm = any(
            u.chat_type == "private" and self._cfg.bot.is_admin(u.chat_id.split(":", 1)[-1])
            for u in unreads
        )
        ranked = self.rank_unreads_for_wake(unreads, ts)
        top_u, top_roi = ranked[0]

        if self.is_month_budget_exhausted(ts):
            return False, "month_exhausted", top_u
        if has_admin_dm:
            return True, "admin_dm", top_u

        is_active = self.psyche.rhythm.state == RhythmState.ACTIVE
        e_snap = self.psyche.energy_engine.evaluate(ts, is_active=is_active)
        # 拟人休整与 5h 冷却只拦非管理员；月度账本已在上面独立检查。
        if e_snap.tier == "critical" or e_snap.recharging:
            if e_snap.window_5h_cooldown:
                tag = f"window_5h_fuse({e_snap.window_5h_pct:.0f}%->{e_snap.window_5h_exit_pct:.0f}%)"
            elif e_snap.recharging:
                tag = f"recharging({e_snap.battery_pct:.0f}%->{e_snap.recharge_effective_exit_pct:.0f}%)"
            else:
                tag = f"energy_critical({e_snap.energy_pct:.0f}%)"
            return False, tag, top_u

        has_special_dm = any(
            u.chat_type == "private"
            and u.chat_id.split(":", 1)[-1] in self._cfg.bot.special_private_ids
            for u in unreads
        )
        if has_at or has_special_dm:
            return True, ("has_at" if has_at else "special_dm"), top_u

        total_unread = sum(u.unread_count for u in unreads)
        base_rest_min = max(1, int(self._cfg.rhythm.rest_min_unread or 1))
        max_unread_age = max(0.0, float(self._cfg.rhythm.rest_max_unread_age_sec or 0.0))
        oldest_unread_ts = min(
            float(u.oldest_at or u.latest_at or ts) for u in unreads
        )
        oldest_unread_age = max(0.0, ts - oldest_unread_ts)
        unread_timed_out = max_unread_age > 0.0 and oldest_unread_age >= max_unread_age

        is_proven_high_roi = top_roi.samples >= 3.0 and top_roi.roi >= 0.65
        if is_active:
            return True, "abundant_or_active", top_u
        if e_snap.tier == "abundant":
            abundant_min = max(1, base_rest_min // 2) if is_proven_high_roi else base_rest_min
            if total_unread < abundant_min and not unread_timed_out:
                return (
                    False,
                    f"rest_min_unread({total_unread}<{abundant_min})",
                    top_u,
                )
            return True, "abundant_or_active", top_u

        eff_min_unread = max(base_rest_min, e_snap.min_unread_to_wake)
        if is_proven_high_roi:
            eff_min_unread = max(1, eff_min_unread // 2)
        elif top_roi.roi < 0.35 and e_snap.energy < 0.50:
            eff_min_unread = max(eff_min_unread, 8)

        if total_unread < eff_min_unread:
            if e_snap.tier == "normal" and unread_timed_out and top_roi.roi >= 0.35:
                return True, f"rest_age_timeout({int(oldest_unread_age)}s)", top_u
            return (
                False,
                f"energy_{e_snap.tier}_unread({total_unread}<{eff_min_unread}, roi={top_roi.roi:.2f})",
                top_u,
            )
        return True, f"roi_pass(roi={top_roi.roi:.2f})", top_u

    def rank_unreads_for_wake(
        self,
        unreads: list[UnreadSummary],
        now: float | None = None,
    ) -> list[tuple[UnreadSummary, ROIEvaluation]]:
        """按注意力优先级排列未读会话：开发者私聊 > @了你 > 预期 ROI+探索加成 > 最新时间。"""
        ts = now if now is not None else time.time()
        scored: list[tuple[tuple[int, int, float, float], UnreadSummary, ROIEvaluation]] = []
        for u in unreads:
            is_admin_dm = (
                1
                if (
                    u.chat_type == "private"
                    and self._cfg.bot.is_admin(u.chat_id.split(":", 1)[-1])
                )
                else 0
            )
            has_at = 1 if u.has_at_bot else 0
            roi_ev = self.roi.evaluate(u.chat_id, ts)
            key = (is_admin_dm, has_at, roi_ev.priority_score, u.latest_at)
            scored.append((key, u, roi_ev))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [(u, roi_ev) for _, u, roi_ev in scored]

    def maybe_trigger_active_cycle(
        self,
        unreads: list[UnreadSummary],
        now: float | None = None,
    ) -> tuple[bool, str, UnreadSummary | None]:
        """检查是否满足拟人化「休息蓄电完成 → 自然上线水一阵群 (ACTIVE_CYCLE)」条件。"""
        rcfg = self._cfg.rhythm
        if not rcfg.active_cycle_enabled or not unreads:
            return False, "disabled_or_no_unread", None
        ts = now if now is not None else time.time()
        rhythm = self.psyche.rhythm
        if rhythm.state != RhythmState.RESTING or rhythm.is_sleep_hour(ts):
            return False, "not_resting_awake", None
        ranked = self.rank_unreads_for_wake(unreads, ts)
        top_u = ranked[0][0]

        planner = self.psyche.energy_engine.planner
        if (
            self._cfg.energy.enabled
            and getattr(self._cfg.energy, "planner_enabled", True)
            and planner is not None
        ):
            st = self.psyche.energy_engine._load_battery(ts)
            ranked_only = [u for u, _ in ranked]
            return planner.should_ignite_active_bout(
                ranked_only, ts, month_offset=st.month_offset
            )

        e_snap = self.psyche.energy_engine.evaluate(ts)
        if e_snap.recharging or e_snap.tier == "critical" or e_snap.month_exhausted or not e_snap.allow_active:
            return False, "recharging_or_low_energy", None
        if e_snap.battery_pct < float(rcfg.active_cycle_min_energy_pct):
            return False, f"battery_below_cycle_min({e_snap.battery_pct:.0f}%)", None

        # 通道 A：单群短时热聊（如 10 分钟内新增 >= 6 条未读），像真人看到群里突然聊嗨了上线凑热闹
        hot_win_sec = max(60.0, float(rcfg.active_cycle_hot_window_min) * 60.0)
        hot_counts = self._db.count_recent_unread_in_window(ts - hot_win_sec)
        hot_thresh = max(2, int(rcfg.active_cycle_hot_unread))
        min_hot_cooldown = max(600.0, float(rcfg.active_cycle_min_interval_min) * 60.0 * 0.4)
        if hot_counts and (rhythm.last_active_cycle_at <= 0 or (ts - rhythm.last_active_cycle_at) >= min_hot_cooldown):
            hottest_cid, hottest_cnt = max(hot_counts.items(), key=lambda kv: kv[1])
            if hottest_cnt >= hot_thresh:
                target_u = next((u for u in unreads if u.chat_id == hottest_cid), top_u)
                return True, f"hot_group({hottest_cnt}msgs/{rcfg.active_cycle_hot_window_min:.0f}m)", target_u

        # 通道 B：自然水群周期（随机 90~180 分钟，受心情与能量节奏乘子微调）
        mood_snap = self.psyche.mood.evaluate(ts)
        ea_snap = self.psyche.energy_pace.evaluate(ts)
        mood_scale = max(0.75, min(1.30, 1.15 - (mood_snap.score - 50.0) / 160.0))
        eff_interval = rhythm.next_active_cycle_interval_sec * mood_scale * ea_snap.tick_pace_mult
        if rhythm.last_active_cycle_at <= 0:
            # 冷启动：首次达到充沛水位且有足够未读时允许自然上线，避免刚启动死等 2 小时
            rhythm.last_active_cycle_at = ts - eff_interval * 0.65
            return False, "cycle_primed", top_u
        if (ts - rhythm.last_active_cycle_at) >= eff_interval:
            return True, f"periodic_cycle({int((ts - rhythm.last_active_cycle_at)//60)}m)", top_u
        return False, "cycle_cooldown", top_u

    def is_month_budget_exhausted(self, now: float | None = None) -> bool:
        return self.psyche.energy_engine.is_month_budget_exhausted(now)

    def run_rest_maintenance(self, now: float | None = None) -> tuple[bool, int]:
        """到达维护周期时采样、过期清理中期板、归档长期记忆并清理 30 天前且不属于当前自然月的 Token 明细。"""
        ts = now if now is not None else time.time()
        if not self.psyche.should_run_rest_maintenance(ts):
            return False, 0
        self.psyche.sample_adaptive_controllers(ts)
        self.plans.expire_stale_items(now=ts, skip_promotable=True)
        archived = self.long_term.run_decay_maintenance()
        _, month_start, _, _ = local_month_bounds(ts)
        self._db.prune_old_token_usage(min(ts - 30 * 86400.0, month_start))
        return True, archived

    def on_active_cold_exit(self, now: float | None = None) -> None:
        """活跃波次因连续无新消息冷场下线时，同步收口波次信封并把未用完额度归还今日池重排。"""
        ts = now if now is not None else time.time()
        planner = self.psyche.energy_engine.planner
        if planner is not None:
            st = self.psyche.energy_engine._load_battery(ts)
            planner.end_active_bout(ts, month_offset=st.month_offset)

    def on_session_finished(
        self,
        *,
        sent_any: bool = False,
        next_mode: str = "",
        next_wake_hint: str = "",
        now: float | None = None,
    ) -> None:
        ts = now if now is not None else time.time()
        was_active = self.psyche.rhythm.state == RhythmState.ACTIVE
        e_snap = self.psyche.energy_engine.evaluate(ts, is_active=was_active)
        allow_active = e_snap.allow_active
        planner = self.psyche.energy_engine.planner
        bout = e_snap.plan.current_bout if e_snap.plan is not None else None
        active_end_at = bout.planned_end_at if bout is not None and bout.active else None

        self.psyche.rhythm.on_session_finished(
            sent_any=sent_any,
            next_mode=next_mode,
            next_wake_hint=next_wake_hint,
            allow_active=allow_active,
            active_end_at=active_end_at,
            now=ts,
        )
        now_active = self.psyche.rhythm.state == RhythmState.ACTIVE
        if planner is not None:
            if was_active and not now_active and active_end_at is not None:
                planner.end_active_bout(ts, month_offset=self.psyche.energy_engine.get_console_month_offset(ts))
            elif not was_active and now_active and self._cfg.energy.enabled and self._cfg.energy.planner_enabled:
                opened = planner.start_active_bout(
                    ts, source="redeemed", month_offset=self.psyche.energy_engine.get_console_month_offset(ts),
                )
                if opened is None:
                    self.psyche.rhythm.exit_active(ts)

    # ------------------------------------------------------------------
    # 面向 WakeContextBuilder 与 AgentSessionRunner 的统一接口
    # ------------------------------------------------------------------

    def resolve_policy(
        self,
        signal: WakeSignal,
        now: float | None = None,
        *,
        psyche_snap: PsycheSnapshot | None = None,
        include_catchup: bool = True,
    ) -> SessionPolicy:
        """统一策略裁决入口（单一事实来源）：供 WakeContextBuilder / SessionRunner / ToolBroker 共享。"""
        ts = now if now is not None else time.time()
        is_active = self.psyche.rhythm.state == RhythmState.ACTIVE
        snap = (
            psyche_snap
            if psyche_snap is not None
            else self.psyche.evaluate(
                ts,
                is_admin_wake=(signal.reason == WakeReason.ADMIN_MESSAGE),
                is_active=is_active,
            )
        )
        extra_steps = 0
        extra_dur = 0.0
        if include_catchup:
            catchup = self.compute_catchup_bonus(ts)
            extra_steps = int(catchup["extra_steps"])
            extra_dur = float(catchup["extra_duration_sec"])
        return resolve_session_policy(
            signal=signal,
            psyche=snap,
            cfg=self._cfg,
            extra_steps=extra_steps,
            extra_duration_sec=extra_dur,
        )

    def build_wake_snapshot(
        self,
        signal: WakeSignal,
        now: float | None = None,
        *,
        consume_feeds: bool = False,
        policy: SessionPolicy | None = None,
    ) -> WakeStateSnapshot:
        """一次性采集本次唤醒所需的全部内部状态快照（含未消费的开发者投喂特殊事件）。"""
        ts = now if now is not None else time.time()
        is_active = self.psyche.rhythm.state == RhythmState.ACTIVE
        psyche_snap = self.psyche.evaluate(
            ts,
            is_admin_wake=(signal.reason == WakeReason.ADMIN_MESSAGE),
            is_active=is_active,
        )
        eff_policy = (
            policy
            if policy is not None
            else self.resolve_policy(signal, ts, psyche_snap=psyche_snap, include_catchup=False)
        )
        handoff = self.short_term.load_handoff()
        last_wake = self.short_term.load_last_wake()
        if consume_feeds:
            self.plans.expire_stale_items(now=ts, skip_promotable=True)
        pending_plans = self.plans.list_pending_sorted(limit=self.plans.max_items, now=ts)
        sparks = (
            self.long_term.sample_serendipity(count=eff_policy.serendipity_count)
            if eff_policy.serendipity_count > 0
            else []
        )
        if consume_feeds:
            console_events, legacy_feeds = self.console.consume_pending_for_wake(ts)
        else:
            console_events, legacy_feeds = self.console.peek_pending_for_wake()

        return WakeStateSnapshot(
            psyche=psyche_snap,
            handoff=handoff,
            last_wake=last_wake,
            pending_plans=pending_plans,
            serendipity_sparks=sparks,
            pending_feeds=legacy_feeds,
            rhythm_line=psyche_snap.combined_label,
            handoff_section=self.short_term.format_wake_section(handoff, last_wake, ts),
            plans_section=self.plans.format_wake_section(pending_plans, ts),
            serendipity_section=self.long_term.format_serendipity_section(sparks, ts),
            feeds_section=self.console.format_wake_section(console_events, legacy_feeds, ts),
        )

    def compute_catchup_bonus(self, now: float | None = None) -> dict[str, float | int]:
        """根据当前积压未读总数与距上次唤醒时长，计算额外的工具调用步数与时长补偿。"""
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

    def get_today_effective_tokens(self, now: float | None = None) -> float:
        return float(self._db.get_day_token_summary(local_day_key(now))["effective_tokens"])

    def begin_session(self, signal: WakeSignal, started_at: float) -> SessionBudget:
        """Session 启动时经由统一 SessionPolicy 裁定本轮视野、配额、步数、时长与默认退场节律。"""
        if signal.reason == WakeReason.ACTIVE_CYCLE:
            planner = self.psyche.energy_engine.planner
            can_start_cycle = True
            if planner is not None and self._cfg.energy.enabled and self._cfg.energy.planner_enabled:
                manual = bool((signal.meta or {}).get("manual_wake"))
                src = "console" if manual else "hot_group" if "hot_group" in (signal.summary or "") else "scheduled"
                can_start_cycle = planner.start_active_bout(
                    started_at,
                    source=src,
                    month_offset=self.psyche.energy_engine.get_console_month_offset(started_at),
                    force=manual,
                ) is not None
            if can_start_cycle:
                self.psyche.rhythm.mark_active_cycle_started(started_at)

        is_active = self.psyche.rhythm.state == RhythmState.ACTIVE
        psyche_snap = self.psyche.evaluate(
            started_at,
            is_admin_wake=(signal.reason == WakeReason.ADMIN_MESSAGE),
            is_active=is_active,
        )
        policy = self.resolve_policy(signal, started_at, psyche_snap=psyche_snap, include_catchup=True)
        return SessionBudget(
            max_messages=policy.per_chat_max_messages,
            max_steps=policy.max_steps,
            max_duration=policy.max_duration_sec,
            is_active=policy.is_active,
            psyche=psyche_snap,
            trace_summary=policy.trace_summary,
            policy=policy,
        )

    def elevate_session_to_active(
        self,
        now: float | None = None,
        *,
        is_admin_wake: bool = False,
        signal: WakeSignal | None = None,
    ) -> SessionBudget | None:
        """由模型主动决定切入 ACTIVE；若电量告急 (<15%) 则拒绝并返回 None。"""
        ts = now if now is not None else time.time()
        if not self.psyche.enter_active(ts):
            return None
        psyche_snap = self.psyche.evaluate(ts, is_admin_wake=is_admin_wake, is_active=True)
        eff_signal = signal or WakeSignal(
            reason=WakeReason.ADMIN_MESSAGE if is_admin_wake else WakeReason.HEARTBEAT
        )
        policy = self.resolve_policy(eff_signal, ts, psyche_snap=psyche_snap, include_catchup=True)
        return SessionBudget(
            max_messages=policy.per_chat_max_messages,
            max_steps=policy.max_steps,
            max_duration=policy.max_duration_sec,
            is_active=True,
            psyche=psyche_snap,
            trace_summary=policy.trace_summary,
            policy=policy,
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
        visited_chat_ids: list[str] | None = None,
        session_effective_tokens: float = 0.0,
        light_interactions: list[dict[str, Any]] | None = None,
        observed_spans: list[ObservedSpan] | None = None,
        confirmed_outbox_messages: list[Message] | None = None,
        outbox_scheduled_count: int = 0,
        reported_messages_sent: int | None = None,
        was_active: bool = False,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        shown_plan_ids: list[int] | None = None,
        touched_plan_ids: set[int] | None = None,
        outbox_queued_messages: list[Message] | None = None,
        any_llm_succeeded: bool = True,
    ) -> tuple[HandoffState, LastWakeRecord]:
        """Session 结束时同步原子落盘：防刷屏 + 心情条 + 社交电量与单耗自校准 + ROI + 短期交接 + 上次唤醒。"""
        # 1. 登记近 15 分钟发言时间戳（极简防刷屏刹车）
        self.psyche.energy_engine.record_sent_messages(
            [m.created_at for m in sent_messages], now=ended_at
        )

        # 2. 更新心情条（由 close_session.session_vibe 驱动，0 额外 LLM 调用）
        vibe = str(close_payload.get("session_vibe") or "neutral").strip().lower()
        mood_delta, _mood_snap = self.psyche.apply_session_vibe(vibe, now=ended_at)

        # 2b. v1.10.0 结算本轮社交耗电并在线更新单耗自校准器（区分空转巡检与真实社交波次）
        actual_sent_cnt = (
            int(reported_messages_sent)
            if reported_messages_sent is not None
            else (len(sent_messages) + int(outbox_scheduled_count or 0))
        )
        if signal.reason == WakeReason.HEARTBEAT and (signal.meta or {}).get("rest_tick"):
            planner = self.psyche.energy_engine.planner
            if planner is not None:
                planner.costs.record_rest_tick_check(sent_reply=actual_sent_cnt > 0)
        act_res = self.psyche.record_session_activity(
            sent_count=actual_sent_cnt,
            steps=max(0, int(steps)),
            active_duration_sec=max(0.0, float(ended_at) - float(started_at)),
            session_effective_tokens=float(session_effective_tokens or 0.0),
            was_active=bool(was_active),
            mood_score=_mood_snap.score,
            wake_reason=signal.reason.value,
            prompt_tokens=int(prompt_tokens),
            cached_tokens=int(cached_tokens),
            completion_tokens=int(completion_tokens),
            now=ended_at,
        )
        bout_exhausted = bool(act_res.get("bout_exhausted", False))

        # 3. 更新预期性价比 ROI 统计（用户维度 & 访问过的群维度）
        eff_cost = (
            session_effective_tokens
            if session_effective_tokens > 0
            else float(steps * 1200.0)  # Mock/未上报 usage 时的轻量估算兜底
        )
        trigger_uid = str((signal.meta or {}).get("sender_id") or "").strip()
        if signal.reason == WakeReason.AT_BOT and trigger_uid:
            self.roi.record_outcome(
                f"user:{trigger_uid}",
                mood_delta=mood_delta,
                effective_tokens=eff_cost,
                weight=1.0,
                now=ended_at,
            )

        visited = list(dict.fromkeys(visited_chat_ids or []))
        if focus_chat_id and focus_chat_id not in visited:
            visited.append(focus_chat_id)
        if visited:
            share_cost = eff_cost / max(1, len(visited))
            for cid in visited:
                w = 1.0 if cid == focus_chat_id else 0.45
                self.roi.record_outcome(
                    cid,
                    mood_delta=mood_delta,
                    effective_tokens=share_cost,
                    weight=w,
                    now=ended_at,
                )

        # 4. 保存短期记忆截断（交接备忘 + 最后 5-10 句原文尾巴）
        # v1.8.2：允许纯潜水时省略 short_term_memo，不覆盖上一轮有效交接；有真实互动时 0-Token 更新每群/每人最近互动锚点
        prev_handoff = self.short_term.load_handoff()
        resolved_focus = focus_chat_id or prev_handoff.last_focus_chat_id
        explicit_memo = str(close_payload.get("short_term_memo") or "").strip()
        light_list = list(light_interactions or [])
        had_real_interaction = bool(sent_messages or light_list or outbox_scheduled_count > 0)
        if explicit_memo:
            memo = explicit_memo
        elif not had_real_interaction:
            memo = prev_handoff.short_term_memo or "顺手瞄了一眼群，暂时潜水。"
        elif sent_messages:
            last_txt = " ".join((sent_messages[-1].content or "").split())[:36]
            memo = f"回了一句「{last_txt}」后自然收尾。"
        elif outbox_scheduled_count > 0:
            memo = f"批量排程了 {outbox_scheduled_count} 条回复/轻互动后自然收尾。"
        else:
            memo = str(light_list[-1].get("summary") or "顺手做了个轻互动后退场。")

        if sent_messages or light_list:
            self._record_last_interactions(
                signal=signal,
                sent_messages=sent_messages,
                light_interactions=light_list,
                memo=explicit_memo,
                ended_at=ended_at,
            )

        # 4b. 中期记忆 0-Token 被动轻续命 + 未用到闲置轮数登记
        all_touched_plans: set[int] = set(touched_plan_ids or set())
        all_sent_for_ping = [
            *sent_messages,
            *(confirmed_outbox_messages or ()),
            *(outbox_queued_messages or ()),
        ]
        if all_sent_for_ping:
            engaged_uids: list[str] = []
            if trigger_uid:
                engaged_uids.append(trigger_uid)
            for m in all_sent_for_ping:
                if m.chat_id.startswith("private:"):
                    engaged_uids.append(m.chat_id.split(":", 1)[-1])
            for li in light_list:
                t_uid = str(li.get("target_user_id") or "").strip()
                if t_uid:
                    engaged_uids.append(t_uid)
            auto_pinged = self.plans.auto_ping_from_messages(
                all_sent_for_ping,
                engaged_user_ids=engaged_uids,
                exclude_plan_ids=all_touched_plans,
                now=ended_at,
            )
            for ap in auto_pinged:
                all_touched_plans.add(ap.id)
        if any_llm_succeeded and shown_plan_ids:
            self.plans.record_wake_idle(
                shown_plan_ids,
                touched_plan_ids=all_touched_plans,
                now=ended_at,
            )

        mood_word = close_payload.get("mood") or prev_handoff.mood or "平静"
        # v1.12.0 / v1.16.0：ACTIVE 波次未耗尽且正常收尾省略 next_mode 时默认维持 active；
        # 若单波预算/时长已到点（bout_exhausted）或超步/超限强退，则安全收敛回 rest。
        if bout_exhausted:
            resolved_mode = "rest"
        else:
            if close_reason == "model_closed" and was_active:
                default_mode = "active"
            elif close_reason == "model_closed" and self.psyche.rhythm.state == RhythmState.SLEEPING:
                default_mode = "sleep"
            else:
                default_mode = "rest"
            resolved_mode = self.psyche.rhythm.resolve_next_mode(
                next_mode=str(close_payload.get("next_mode") or ""),
                next_wake_hint=str(close_payload.get("next_wake_hint") or ""),
                default=default_mode,
            )

        handoff = self.short_term.build_and_save_handoff(
            short_term_memo=memo,
            mood=mood_word,
            last_focus_chat_id=resolved_focus,
            observed_spans=observed_spans or (),
            sent_messages=sent_messages,
            confirmed_outbox_messages=confirmed_outbox_messages or (),
            previous=prev_handoff,
        )

        # 5. 持久化上一次唤醒行为记录 & 采样死区负反馈控制器
        self.psyche.sample_adaptive_controllers(ended_at)
        last_wake = self.short_term.record_last_wake(
            session_id=session_id,
            wake_reason=signal.reason.value,
            wake_summary=signal.summary,
            close_reason=close_reason,
            steps=steps,
            messages_sent=(
                reported_messages_sent
                if reported_messages_sent is not None
                else len(sent_messages)
            ),
            focus_chat_id=resolved_focus,
            next_wake_hint=resolved_mode,
            started_at=started_at,
            ended_at=ended_at,
        )
        return handoff, last_wake

    def _record_last_interactions(
        self,
        *,
        signal: WakeSignal,
        sent_messages: list[Message],
        light_interactions: list[dict[str, Any]],
        memo: str,
        ended_at: float,
    ) -> None:
        """v1.8.2 0-Token 实时更新每群与每人最近一次真实互动锚点（纯潜水绝不覆盖）。"""
        clean_memo = " ".join((memo or "").strip().split())
        if len(clean_memo) > 48:
            clean_memo = clean_memo[:47].rstrip() + "…"

        # 1. 按发过消息的会话更新群/私聊锚点与对应互动人锚点
        by_chat: dict[str, list[Message]] = {}
        for m in sent_messages:
            by_chat.setdefault(m.chat_id, []).append(m)

        trigger_uid = str((signal.meta or {}).get("sender_id") or "").strip()
        for cid, msgs in by_chat.items():
            chat_info = self._db.get_chat(cid)
            chat_name = chat_info.name if chat_info else cid
            last_reply = " ".join((msgs[-1].content or "").split())
            last_reply_snip = last_reply[:24] + ("…" if len(last_reply) > 24 else "")
            chat_summary = (
                clean_memo
                if (clean_memo and len(by_chat) == 1)
                else f"回复了「{last_reply_snip}」"
            )
            self._db.update_chat_last_interaction(cid, chat_summary, ended_at)

            # 定位本会话中直接互动的群友（私聊对方 / 触发 @ 的人 / 发信前最近一位发言人）
            engaged_uids: list[tuple[str, str]] = []
            if cid.startswith("private:"):
                peer_uid = cid.split(":", 1)[-1]
                if peer_uid and peer_uid != self._cfg.bot.self_id:
                    engaged_uids.append((peer_uid, ""))
            else:
                recent_non_self = [
                    rm for rm in self._db.get_latest_messages(cid, 8) if not rm.is_self
                ]
                if trigger_uid and (signal.chat_id == cid or not signal.chat_id):
                    trig_msg = next(
                        (rm for rm in reversed(recent_non_self) if rm.sender_id == trigger_uid),
                        None,
                    )
                    engaged_uids.append(
                        (trigger_uid, (trig_msg.content if trig_msg else ""))
                    )
                elif recent_non_self:
                    last_peer = recent_non_self[-1]
                    if last_peer.sender_id and last_peer.sender_id != self._cfg.bot.self_id:
                        engaged_uids.append((last_peer.sender_id, last_peer.content))

            for uid, peer_text in engaged_uids:
                p_clean = " ".join((peer_text or "").split())
                p_snip = p_clean[:14] + ("…" if len(p_clean) > 14 else "")
                loc = "私聊" if cid.startswith("private:") else f"在{chat_name}"
                if p_snip:
                    u_sum = f"{loc}聊「{p_snip}」→回「{last_reply_snip[:16]}」"
                else:
                    u_sum = f"{loc}聊了「{last_reply_snip}」"
                self._db.update_user_last_interaction(uid, u_sum, ended_at)
                self.people.maybe_auto_promote_familiarity(uid, now=ended_at)

        # 2. 轻量互动（贴表情 / 戳一戳）同样刷新群与目标人锚点
        for item in light_interactions:
            cid = str(item.get("chat_id") or "").strip()
            summary = str(item.get("summary") or "").strip()
            target_uid = str(item.get("target_user_id") or "").strip()
            if cid and cid not in by_chat and summary:
                self._db.update_chat_last_interaction(cid, summary, ended_at)
            if target_uid and summary:
                self._db.update_user_last_interaction(target_uid, summary, ended_at)
                self.people.maybe_auto_promote_familiarity(target_uid, now=ended_at)
