"""Wake Context 编排器：严格区分稳定 System Prompt 与动态醒来快照。

核心设计：
1. System Prompt 保持静态稳定（最大化命中 LLM Prefix KV Cache），明确行为去工具化准则；
2. Wake 初始包（第一条 User Observation）统一从 `BotState.build_wake_snapshot()` 获取全部内部状态：
   - 身心状态（节律 + 社交电量）；
   - 上一次唤醒行为 + 短期记忆截断（交接备忘 + 最后 5-10 句原文尾巴）；
   - 当前计划栈 + 非紧急唤醒时的随机联想火花；
   - 极简未读红点栏 + Skill 索引（正文与历史全部由模型按需调 Tool 拉取）。
"""

from __future__ import annotations

import asyncio
import datetime
import time

from typing import TYPE_CHECKING, Any

from ..config import KatBotConfig
from ..prompts.manager import PromptManager
from ..skills.manager import SkillManager
from ..store.db import KatBotDB
from ..store.models import MemoryItem, Message, UnreadSummary, WakeReason, WakeSignal
from ..tools.builtin_chat import format_messages_verbatim
from ..tools.registry import ChatViewport, ToolExecutionContext
from ..utils import format_relative_time
from .policy import SessionPolicy

if TYPE_CHECKING:
    from ..state.manager import BotState

_WEEKDAYS_CN = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
_ENERGY_TIER_DESC_CN = {
    "abundant": "精力充沛",
    "normal": "状态平稳",
    "tired": "有些疲惫",
    "critical": "电量告急",
}
_RHYTHM_SHORT_CN = {
    "active": "活跃期",
    "resting": "休息期",
    "sleeping": "深夜休眠",
}


class WakeContextBuilder:
    """为每次 Agent Session 构建 System Prompt 与初始 Wake 观测包（内部状态全部经由 BotState 获取）。"""

    def __init__(
        self,
        cfg: KatBotConfig,
        db: KatBotDB,
        state: BotState,
        skills: SkillManager,
        prompts: PromptManager,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._state = state
        self._skills = skills
        self._prompts = prompts

    def build_system_vars(self) -> dict[str, Any]:
        return {
            "bot_name": self._cfg.bot.name,
            "persona_prompt": self._cfg.bot.persona_prompt.strip(),
            "admins_list": self._cfg.bot.format_admins_list(),
            "admins_section": self._cfg.bot.format_admins_section(),
        }

    def build_system_prompt(
        self,
        *,
        pack: str | None = None,
        draft_overrides: dict[str, str] | None = None,
    ) -> str:
        """从配置的提示词包渲染 System Prompt（五层静态拼装，保 KV Cache 命中）。"""
        return self._prompts.render(
            "system",
            self.build_system_vars(),
            pack=pack,
            draft_overrides=draft_overrides,
        )

    def render_state_and_guidance(
        self,
        *,
        time_str: str,
        psyche: Any,
        policy: SessionPolicy,
        pack: str | None = None,
        draft_overrides: dict[str, str] | None = None,
    ) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        """分别渲染 `state/psyche_block.md` 与 `harness/wake_{mode}.md` 模板。"""
        e = psyche.energy
        m = psyche.mood
        tier_desc = _ENERGY_TIER_DESC_CN.get(e.tier, e.tier)
        if policy.total_max_messages > policy.per_chat_max_messages:
            quota_desc = f"单群 ≤ {policy.per_chat_max_messages} 条 / 跨群 ≤ {policy.total_max_messages} 条"
        else:
            quota_desc = f"单轮 ≤ {policy.total_max_messages} 条"

        subjective_feel = (
            e.plan.subjective_feel
            if (getattr(e, "plan", None) is not None and e.plan.subjective_feel)
            else (e.state_label or tier_desc)
        )
        state_vars: dict[str, Any] = {
            "bot_name": self._cfg.bot.name,
            "time_str": time_str,
            "rhythm_mode": policy.mode,
            "rhythm_short": _RHYTHM_SHORT_CN.get(policy.mode, policy.mode),
            "rhythm_label": psyche.rhythm_label,
            "energy_pct": int(round(e.energy_pct)),
            "battery_pct": int(round(e.battery_pct)),
            "energy_tier": e.tier,
            "energy_tier_desc": tier_desc,
            "energy_label": e.state_label,
            "subjective_feel": subjective_feel,
            "window_5h_pct": int(round(e.window_5h_pct)),
            "month_health_pct": int(round(e.month_health * 100.0)),
            "mood_score": int(round(m.score)),
            "mood_label": m.label,
            "wake_reason": policy.wake_reason_text,
            "wake_fact": policy.wake_fact,
            "per_chat_cap": policy.per_chat_max_messages,
            "total_cap": policy.total_max_messages,
            "max_steps": policy.max_steps,
        }
        guidance_vars: dict[str, Any] = {
            "bot_name": self._cfg.bot.name,
            "is_direct": policy.is_direct_wake,
            "is_private": policy.is_private_wake,
            "per_chat_cap": policy.per_chat_max_messages,
            "total_cap": policy.total_max_messages,
            "quota_desc": quota_desc,
            "max_steps": policy.max_steps,
            "wake_reason": policy.wake_reason_text,
        }
        guidance_key = (
            "wake_active"
            if policy.mode == "active"
            else ("wake_sleeping" if policy.mode == "sleeping" else "wake_resting")
        )
        state_block = self._prompts.render(
            "state_psyche", state_vars, pack=pack, draft_overrides=draft_overrides
        )
        wake_guidance = self._prompts.render(
            guidance_key, guidance_vars, pack=pack, draft_overrides=draft_overrides
        )
        return state_block, wake_guidance, state_vars, guidance_vars

    def build_wake_observation(
        self,
        signal: WakeSignal,
        *,
        extra_blocks: list[str] | None = None,
        ctx: ToolExecutionContext | None = None,
        preloaded_rag_items: list[MemoryItem] | None = None,
    ) -> str:
        """同步组装本次醒来时的脑内初始状态快照，并交由 `wake_observation` 模板渲染。"""
        now = time.time()
        rendered, _ = self._prepare_and_render_wake(
            signal=signal,
            now=now,
            extra_blocks=extra_blocks,
            ctx=ctx,
            preloaded_rag_items=preloaded_rag_items,
            collect_rag_query_only=False,
        )
        return rendered

    async def build_wake_observation_async(
        self,
        signal: WakeSignal,
        *,
        extra_blocks: list[str] | None = None,
        ctx: ToolExecutionContext | None = None,
        on_chats_selected: Any | None = None,
    ) -> str:
        """Build the bounded preview and cancel superseded outbox items before RAG awaits."""
        now = time.time()
        policy = (
            ctx.policy
            if (ctx is not None and ctx.policy is not None)
            else self._state.resolve_policy(signal, now, include_catchup=False)
        )
        # Pack the highest priority chats before the first RAG await.
        unreads = self._db.get_unread_summaries()
        ranked_unreads = self._state.rank_unreads_for_wake(unreads, now) if unreads else []
        preview_section, rag_queries, present_speakers, previewed_ids = self._build_wake_preview(
            signal=signal,
            ranked_unreads=[u for u, _ in ranked_unreads],
            now=now,
            ctx=ctx,
            policy=policy,
            on_chats_selected=on_chats_selected,
        )
        # 2. v1.11.0 0-Embedding 人物标签直查（优先挂出在场人物的锚定长期记忆）+ 远期混合 RAG 补充
        person_items: list[MemoryItem] = []
        person_limit = max(0, int(self._cfg.memory.wake_person_tag_max_items or 0))
        if present_speakers and person_limit > 0:
            person_items = self._state.long_term.recall_by_persons(
                present_speakers, limit_per_person=2, total_limit=person_limit
            )

        rag_items: list[MemoryItem] = []
        if rag_queries and self._cfg.memory.wake_rag_enabled:
            rag_items = await self._state.long_term.recall_for_wake_preload_batch(
                rag_queries, now=now
            )

        merged_preload: list[MemoryItem] = []
        seen_ids: set[int] = set()
        for it in (*person_items, *rag_items):
            if it.id not in seen_ids:
                seen_ids.add(it.id)
                merged_preload.append(it)

        rendered, _ = self._prepare_and_render_wake(
            signal=signal,
            now=now,
            extra_blocks=extra_blocks,
            ctx=ctx,
            policy=policy,
            preloaded_rag_items=merged_preload,
            prebuilt_unreads=ranked_unreads,
            prebuilt_preview=preview_section,
            prebuilt_previewed_ids=previewed_ids,
            collect_rag_query_only=False,
        )
        return rendered

    def _format_chat_tail_snippet(self, chat_id: str, max_msgs: int = 2) -> str:
        """为列表扫视/未展开红点会话生成极简最后 1-2 句单行预览（不推进游标，不计入已观察区间）。"""
        latest = self._db.get_latest_messages(chat_id, max_msgs)
        if not latest:
            return ""
        parts: list[str] = []
        for m in latest:
            speaker = (
                "你"
                if m.is_self
                else self._state.get_canonical_name(m.sender_id, m.sender_name)
            )
            txt = " ".join((m.content or "").strip().split())
            if not txt:
                continue
            if len(txt) > 26:
                txt = txt[:25].rstrip() + "…"
            parts.append(f"{speaker}「{txt}」")
        return (" | 最新: " + " / ".join(parts)) if parts else ""

    def _prepare_and_render_wake(
        self,
        *,
        signal: WakeSignal,
        now: float,
        extra_blocks: list[str] | None,
        ctx: ToolExecutionContext | None,
        policy: SessionPolicy | None = None,
        preloaded_rag_items: list[MemoryItem] | None = None,
        prebuilt_unreads: list[tuple[UnreadSummary, object]] | None = None,
        prebuilt_preview: str | None = None,
        prebuilt_previewed_ids: set[str] | None = None,
        collect_rag_query_only: bool = False,
    ) -> tuple[str, str]:
        _ = collect_rag_query_only
        dt = datetime.datetime.fromtimestamp(now)
        weekday = _WEEKDAYS_CN[dt.weekday()]
        time_str = f"{dt.strftime('%Y-%m-%d %H:%M')} ({weekday})"

        eff_policy = (
            policy
            if policy is not None
            else (
                ctx.policy
                if (ctx is not None and ctx.policy is not None)
                else self._state.resolve_policy(signal, now, include_catchup=False)
            )
        )

        # 一次性从统一状态模块采集全部状态快照，并消费待展示的开发者投喂特殊事件
        snap = self._state.build_wake_snapshot(signal, now, consume_feeds=True, policy=eff_policy)
        if ctx is not None:
            ctx.shown_plan_ids = [p.id for p in snap.pending_plans if p.id]
        reason_desc = eff_policy.wake_reason_text

        # 开发者投喂特殊事件 + 源码扩展注入的额外状态块
        cleaned_extras: list[str] = []
        if snap.feeds_section:
            cleaned_extras.append(snap.feeds_section)
        cleaned_extras.extend(b.strip() for b in (extra_blocks or []) if b.strip())
        extra_blocks_section = "\n\n".join(cleaned_extras)

        # 极简未读红点栏（按开发者私聊 > @了你 > 预期心情/精力 ROI 排序；未展开的第 4+ 会话附带最后 1-2 句扫视摘要）
        if prebuilt_unreads is not None:
            ranked_unreads = prebuilt_unreads
        else:
            unreads = self._db.get_unread_summaries()
            ranked_unreads = self._state.rank_unreads_for_wake(unreads, now) if unreads else []

        # 先构建多群自动预览以明确哪些会话已展开，避免红点栏重复附带摘要
        rag_queries: list[str] = []
        present_speakers: list[str] = []
        previewed_ids: set[str] = set(prebuilt_previewed_ids or set())
        if prebuilt_preview is not None:
            preview_section = prebuilt_preview
        else:
            preview_section, rag_queries, present_speakers, previewed_ids = self._build_wake_preview(
                signal=signal,
                ranked_unreads=[u for u, _ in ranked_unreads],
                now=now,
                ctx=ctx,
                policy=eff_policy,
            )

        if ranked_unreads:
            unread_lines = []
            show_tail_snippets = bool(self._cfg.horizon.wake_preview_enabled)
            for u, roi_ev in ranked_unreads[:12]:
                tags = []
                if u.has_at_bot:
                    tags.append("@了你!")
                if u.chat_type == "private":
                    uid = u.chat_id.split(":", 1)[-1]
                    if self._cfg.bot.is_admin(uid):
                        tags.append("开发者私聊·必回!")
                    elif uid in self._cfg.bot.special_private_ids:
                        tags.append("特别私聊!")
                    else:
                        tags.append("私聊找你!")
                elif getattr(roi_ev, "vibe_tag", ""):
                    tags.append(roi_ev.vibe_tag)
                tag_str = f" [{' | '.join(tags)}]" if tags else ""
                rel = format_relative_time(u.latest_at, now)
                tail_snip = (
                    self._format_chat_tail_snippet(u.chat_id, max_msgs=2)
                    if (show_tail_snippets and u.chat_id not in previewed_ids)
                    else ""
                )
                unread_lines.append(
                    f"- {u.chat_name} ({u.chat_id})：{u.unread_count} 条未读{tag_str} · 最新在 {rel}{tail_snip}"
                )
            unread_section = "【QQ 消息列表红点】\n" + "\n".join(unread_lines)
        else:
            unread_section = "【QQ 消息列表红点】\n目前没有未读红点。"

        # 同步调用路径（无 preloaded_rag_items）同样支持 0-Embedding 人物标签直查
        effective_preloaded = list(preloaded_rag_items or [])
        if preloaded_rag_items is None and present_speakers:
            person_limit = max(0, int(self._cfg.memory.wake_person_tag_max_items or 0))
            if person_limit > 0:
                effective_preloaded = self._state.long_term.recall_by_persons(
                    present_speakers, limit_per_person=2, total_limit=person_limit
                )

        # v1.11.0 融合在场人物标签记忆、预检索长期记忆与随机联想，并自动去重中期记忆池已有内容
        midterm_texts = [p.content for p in snap.pending_plans]
        if effective_preloaded:
            impressions_section = self._state.long_term.format_wake_impressions_section(
                effective_preloaded,
                snap.serendipity_sparks,
                now=now,
                midterm_texts=midterm_texts,
            )
        else:
            impressions_section = snap.serendipity_section

        # Skill 极简一行目录（渐进式披露）
        skill_index = self._skills.format_index()
        skills_section = (
            "【可按需启用的技能目录（需要时调用 load_skill）】\n" + skill_index
            if skill_index
            else ""
        )

        # v1.9.0 若上次聚焦会话已直接展开在下方醒来预览中，省略重复的 verbatim_tail（省 ~250~400 动态 Token）
        previewed_cids = previewed_ids
        if previewed_cids and snap.handoff.last_focus_chat_id in previewed_cids:
            handoff_section = self._state.short_term.format_wake_section(
                snap.handoff,
                snap.last_wake,
                now,
                skip_tail_chat_ids=previewed_cids,
            )
        else:
            handoff_section = snap.handoff_section

        # 模板化的中期记忆池空态提示（支持在 context/midterm_empty.md 自定义或留空）
        if not snap.pending_plans:
            plans_section = self._prompts.render(
                "midterm_empty",
                {
                    "max_items": self._state.plans.max_items,
                    "max_total_chars": self._state.plans.max_total_chars,
                },
            )
        else:
            plans_section = snap.plans_section

        state_block, wake_guidance, _sv, _gv = self.render_state_and_guidance(
            time_str=time_str,
            psyche=snap.psyche,
            policy=eff_policy,
        )

        rendered = self._prompts.render(
            "wake_observation",
            {
                "bot_name": self._cfg.bot.name,
                "state_block": state_block,
                "time_str": time_str,
                "rhythm_state": snap.rhythm_line,
                "wake_reason": reason_desc,
                "wake_fact": eff_policy.wake_fact,
                "handoff_section": handoff_section,
                "plans_section": plans_section,
                "serendipity_section": impressions_section,
                "extra_blocks_section": extra_blocks_section,
                "unread_section": unread_section,
                "preview_section": preview_section,
                "skills_section": skills_section,
                "wake_guidance": wake_guidance,
            },
        )
        # 兼容未包含 {{preview_section}} 占位符的自定义醒来模板
        if preview_section and preview_section not in rendered:
            if unread_section and unread_section in rendered:
                rendered = rendered.replace(unread_section, f"{unread_section}\n\n{preview_section}", 1)
            else:
                rendered = f"{rendered}\n\n{preview_section}"
        return rendered, (" | ".join(rag_queries) if rag_queries else "")


    def _build_wake_rag_query(self, preview_msgs: list[Message], chat_name: str) -> str:
        """从预览窗口末尾 3-5 条非自身有效消息拼接干净的语义检索 Query（≤250字，过滤纯短噪声）。"""
        non_self = [m for m in preview_msgs if not m.is_self]
        if not non_self:
            return ""
        pieces: list[str] = []
        total_len = 0
        for m in reversed(non_self[-5:]):
            txt = " ".join((m.content or "").strip().split())
            if len(txt) < 4:
                continue
            speaker = self._state.get_canonical_name(m.sender_id, m.sender_name)
            seg = f"{speaker}:{txt}"
            if total_len + len(seg) > 240:
                if not pieces:
                    pieces.append(seg[:240])
                break
            pieces.append(seg)
            total_len += len(seg) + 1
        if not pieces:
            return ""
        pieces.reverse()
        return f"{chat_name} " + " ".join(pieces)

    def _build_wake_preview(
        self,
        *,
        signal: WakeSignal,
        ranked_unreads: list[UnreadSummary],
        now: float,
        ctx: ToolExecutionContext | None,
        policy: SessionPolicy | None = None,
        on_chats_selected: Any | None = None,
    ) -> tuple[str, list[str], list[str], set[str]]:
        """v1.12.0 统一由 SessionPolicy 驱动的多群并发醒来预览，返回 (preview_text, rag_queries, present_speaker_ids, previewed_ids)。"""
        eff_policy = (
            policy
            if policy is not None
            else (
                ctx.policy
                if (ctx is not None and ctx.policy is not None)
                else self._state.resolve_policy(signal, now, include_catchup=False)
            )
        )
        if not eff_policy.preview_enabled:
            return "", [], [], set()

        raw_limit = eff_policy.preview_msgs_per_chat
        if raw_limit <= 0:
            return "", [], [], set()
        single_char_budget = eff_policy.preview_chars_per_chat
        max_chats = eff_policy.preview_max_chats
        total_char_budget = eff_policy.preview_total_max_chars
        if not single_char_budget or not total_char_budget:
            return "", [], [], set()
        max_fetch = max(1, raw_limit)

        # 选出最多 max_chats 个待展开会话（主触发会话优先，其余按未读注意力优先级补齐）
        selected_ids: list[str] = []
        if signal.chat_id:
            cand = self._db.get_chat(signal.chat_id)
            if cand is not None and cand.status != "left":
                selected_ids.append(cand.chat_id)
        for u in ranked_unreads:
            if len(selected_ids) >= max_chats:
                break
            if u.chat_id in selected_ids:
                continue
            cand = self._db.get_chat(u.chat_id)
            if cand is None or cand.status != "left":
                selected_ids.append(u.chat_id)

        if not selected_ids:
            return "", [], [], set()

        # 过滤掉没有历史消息的空会话
        valid_chats: list[tuple[str, list[Message]]] = []
        for cid in selected_ids:
            fetched = self._db.get_latest_messages(cid, max_fetch)
            if fetched:
                valid_chats.append((cid, fetched))
        if not valid_chats:
            return "", [], [], set()

        n_chats = len(valid_chats)
        chat_blocks: list[str] = []
        previewed_ids: set[str] = set()
        rag_queries: list[str] = []
        per_chat_speakers: list[list[str]] = []
        earliest_ts_by_uid: dict[str, float] = {}
        remaining_total_chars = total_char_budget

        for idx, (preview_chat_id, fetched_msgs) in enumerate(valid_chats):
            separator_chars = 2 if chat_blocks else 0
            per_budget = min(
                single_char_budget, (remaining_total_chars - separator_chars) // (n_chats - idx)
            )
            if per_budget <= 0:
                break
            chat_info = self._db.get_chat(preview_chat_id)
            chat_name = chat_info.name if chat_info else preview_chat_id
            chat_type = (
                chat_info.chat_type
                if chat_info
                else ("group" if preview_chat_id.startswith("group:") else "private")
            )

            tag = f" ({idx + 1}/{n_chats})" if n_chats > 1 else ""
            title = f"【醒来自动预览{tag}：{chat_name} ({preview_chat_id})"
            def make_header(count: int) -> str:
                return f"{title} · 最新 {count} 条】"

            # Start with the longest suffix that could fit; verify against real rendered
            # text (including headers, handles, names and quote/forward metadata).
            header_budget = len(make_header(len(fetched_msgs))) + 1
            body_budget = per_budget - header_budget
            if body_budget <= 0:
                continue
            start = len(fetched_msgs) - 1
            min_chars = len(fetched_msgs[start].content)
            while start > 0:
                min_chars += len(fetched_msgs[start - 1].content) + 1
                if min_chars > body_budget:
                    break
                start -= 1
            old_handle_count = len(ctx.ref_handles) if ctx is not None else 0
            clipped: set[int] = set()
            while True:
                latest_msgs = fetched_msgs[start:]
                single = len(latest_msgs) == 1
                body = format_messages_verbatim(
                    latest_msgs, state=self._state, db=self._db, ctx=ctx, now=now,
                    include_msg_handles=True, horizon=self._cfg.horizon,
                    max_line_chars=body_budget if single else None, clipped_messages=clipped,
                )
                if len(body) <= body_budget:
                    break
                if ctx is not None:
                    ctx.discard_refs_after(old_handle_count)
                start += 1
            if not body:
                continue
            header = make_header(len(latest_msgs))
            previewed_ids.add(preview_chat_id)
            # A clipped row is visible and replyable, but its full text was not delivered.
            full_msgs = latest_msgs if not clipped else [m for m in latest_msgs if m.seq not in clipped]

            prev_cursor = self._db.get_read_cursor(preview_chat_id)
            top_seq = latest_msgs[0].seq
            bottom_seq = latest_msgs[-1].seq
            earliest_ts = float(latest_msgs[0].created_at or 0.0)

            earlier_start = 0
            earlier_end = 0
            earlier_unread_cnt = 0
            if prev_cursor < top_seq - 1:
                skipped = self._db.get_messages_range(
                    preview_chat_id, prev_cursor + 1, top_seq - 1, limit=500, newest=True
                )
                skipped_non_self = [m for m in skipped if not m.is_self]
                earlier_unread_cnt = len(skipped_non_self)
                if skipped:
                    earlier_start = skipped[0].seq
                    earlier_end = skipped[-1].seq

            total_unread_at_open = self._db.count_messages_after(
                preview_chat_id, prev_cursor, exclude_self=True
            )

            if ctx is not None:
                ctx.viewports[preview_chat_id] = ChatViewport(
                    chat_id=preview_chat_id,
                    chat_type=chat_type,
                    top_seq=top_seq,
                    bottom_seq=bottom_seq,
                    earlier_unread_start_seq=earlier_start,
                    earlier_unread_end_seq=earlier_end,
                    initial_unread_count=total_unread_at_open,
                    wake_previewed=True,
                    prev_read_cursor=prev_cursor,
                )
                primary = not chat_blocks
                if primary:
                    ctx.focus_chat_id = preview_chat_id
                    ctx.focus_chat_type = chat_type

                def commit_preview(
                    cid: str = preview_chat_id, kind: str = chat_type,
                    bottom: int = bottom_seq, is_primary: bool = primary,
                ) -> None:
                    self._db.advance_read_cursor(cid, bottom)
                    if is_primary and cid not in ctx.visited_chat_ids:
                        ctx.visited_chat_ids.append(cid)
                    if kind == "group":
                        self._state.record_chat_visit(cid)

                ctx.stage_observation(full_msgs, on_delivered=commit_preview)

            notes: list[str] = []
            if chat_info is not None and chat_info.last_interaction_summary:
                c_last_at = float(chat_info.last_interaction_at or 0.0)
                not_in_preview = (
                    earliest_ts <= 0.0
                    or c_last_at <= 0.0
                    or c_last_at < (earliest_ts - 60.0)
                    or (now - c_last_at) >= 600.0
                )
                if not_in_preview:
                    rel = format_relative_time(c_last_at, now) if c_last_at > 0 else "之前"
                    notes.append(f"(上次在这聊过 · {rel}：{chat_info.last_interaction_summary})")

            if earlier_unread_cnt > 0:
                notes.append(f"(上面还有约 {earlier_unread_cnt} 条更早未读)")
            spare = per_budget - len(header) - len(body) - 1
            for note in notes:
                if len(note) + 1 <= spare:
                    header += "\n" + note
                    spare -= len(note) + 1
            block = f"{header}\n{body}"
            chat_blocks.append(block)
            remaining_total_chars -= separator_chars + len(block)

            c_speakers: list[str] = []
            for m in reversed(latest_msgs):
                if not m.is_self:
                    c_speakers.append(m.sender_id)
                    if earliest_ts > 0:
                        prev_e = earliest_ts_by_uid.get(m.sender_id)
                        if prev_e is None or earliest_ts > prev_e:
                            earliest_ts_by_uid[m.sender_id] = earliest_ts
            if c_speakers:
                per_chat_speakers.append(c_speakers)
            q = self._build_wake_rag_query(full_msgs, chat_name)
            if q:
                rag_queries.append(q)

        if on_chats_selected is not None and previewed_ids:
            on_chats_selected([cid for cid in selected_ids if cid in previewed_ids])

        # 跨群轮询交替收集发言人，避免第 1 群独占全部 4 个发言人印象位（同一个人仍全局去重只出一次）
        interleaved_speakers: list[str] = []
        depth = 0
        while per_chat_speakers:
            progressed = False
            for sp_list in per_chat_speakers:
                if depth < len(sp_list):
                    progressed = True
                    interleaved_speakers.append(sp_list[depth])
            if not progressed:
                break
            depth += 1

        trigger_uid = str((signal.meta or {}).get("sender_id") or "").strip() or None
        present_speakers = list(
            dict.fromkeys(
                u
                for u in ([trigger_uid, *interleaved_speakers] if trigger_uid else interleaved_speakers)
                if u and u not in ("system", self._cfg.bot.self_id)
            )
        )
        brief_txt = self._state.format_speaker_briefs(
            interleaved_speakers,
            trigger_user_id=trigger_uid,
            preview_earliest_ts_by_uid=earliest_ts_by_uid,
            now=now,
        )
        joined = "\n\n".join(chat_blocks)
        brief_budget = remaining_total_chars
        if len(chat_blocks) == 1:
            brief_budget = min(brief_budget, single_char_budget - len(joined))
        if joined and brief_txt and len(brief_txt) + 2 <= brief_budget:
            joined = f"{joined}\n\n{brief_txt}"
        return joined, rag_queries, present_speakers, previewed_ids
