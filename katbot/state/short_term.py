"""[状态域 1 & 2] 短期记忆截断（Handoff）与上一次唤醒行为（LastWakeRecord）。

职责：
1. 短期记忆截断：保存/加载上一世宏观备忘（short_term_memo）、心情（mood）
   以及自动从最后聚焦会话截取的 5-10 句真实原话尾巴（verbatim_tail）；
2. 上一次唤醒行为：结构化记录上次醒来的触发原因、聚焦会话、步数、实际发言条数、
   退出方式与下次唤醒意向，供下一次唤醒与调度器感知。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ..config import BotIdentityConfig, HorizonConfig
from ..store.db import KatBotDB
from ..store.models import HandoffState, LastWakeRecord, Message, ObservedSpan, WakeReason
from ..utils import format_clock_time, format_relative_time

if TYPE_CHECKING:
    from .people import PeopleStateManager

_WAKE_REASON_BRIEF = {
    WakeReason.HEARTBEAT.value: "例行巡检醒来",
    WakeReason.AT_BOT.value: "被群友@醒",
    WakeReason.ADMIN_MESSAGE.value: "开发者发来消息",
    WakeReason.SPECIAL_PRIVATE.value: "特别关注私聊",
    WakeReason.PLAN_DUE.value: "计划到点醒来",
    WakeReason.PROACTIVE_TOPIC.value: "主动挑起话题",
    WakeReason.ACTIVE_CYCLE.value: "自然上线水群",
    WakeReason.CUSTOM_HOOK.value: "外部动态唤醒",
}

_CLOSE_REASON_BRIEF = {
    "model_closed": "主动收尾",
    "max_steps_reached": "步数用尽收尾",
    "max_duration_reached": "超时收尾",
    "active_budget_reached": "活跃预算封顶收尾",
    "no_tool_auto_close": "静默自动收尾",
    "cancelled": "中断取消收尾",
    "error": "异常兜底收尾",
}


class ShortTermStateManager:
    """统一维护短期记忆截断（Handoff）与上一次唤醒行为记录。"""

    def __init__(
        self,
        db: KatBotDB,
        horizon_cfg: HorizonConfig,
        bot_cfg: BotIdentityConfig | None = None,
        people: PeopleStateManager | None = None,
    ) -> None:
        self._db = db
        self._horizon = horizon_cfg
        self._bot_cfg = bot_cfg
        self._people = people

    # ------------------------------------------------------------------
    # 1. 短期记忆截断（Handoff Memo + 最后 5-10 句原文尾巴）
    # ------------------------------------------------------------------

    def load_handoff(self) -> HandoffState:
        return self._db.load_handoff()

    def build_and_save_handoff(
        self,
        *,
        short_term_memo: str,
        mood: str,
        last_focus_chat_id: str | None,
        observed_spans: Sequence[ObservedSpan] = (),
        sent_messages: Sequence[Message] = (),
        confirmed_outbox_messages: Sequence[Message] = (),
        previous: HandoffState | None = None,
    ) -> HandoffState:
        """Build a handoff tail from delivered verbatim observations and confirmed sends."""
        tail_records: list[dict[str, Any]] = []
        focus_name = ""

        if last_focus_chat_id:
            chat_info = self._db.get_chat(last_focus_chat_id)
            focus_name = chat_info.name if chat_info else last_focus_chat_id
            tail_count = self._horizon.handoff_tail_count
            candidates: dict[int, Message] = {}
            if tail_count > 0:
                for span in observed_spans:
                    if span.chat_id == last_focus_chat_id and span.mode == "verbatim":
                        for message in self._db.get_messages_range(
                            last_focus_chat_id, span.start_seq, span.end_seq,
                            limit=tail_count, newest=True,
                        ):
                            candidates[message.seq] = message
                for sends in (sent_messages, confirmed_outbox_messages):
                    for message in sends:
                        if message.chat_id == last_focus_chat_id:
                            candidates[message.seq] = message
            for seq in sorted(candidates)[-tail_count:]:
                m = candidates[seq]
                if m.is_self:
                    sender = "你"
                elif self._people is not None:
                    sender = self._people.format_speaker_label(m.sender_id, m.sender_name)
                elif self._bot_cfg is not None:
                    sender = self._bot_cfg.format_sender_label(m.sender_id, m.sender_name)
                else:
                    sender = m.sender_name
                tail_records.append(
                    {
                        "sender": sender,
                        "is_self": m.is_self,
                        "content": m.content,
                        "created_at": m.created_at,
                    }
                )
            if (
                tail_count > 0 and not tail_records and previous is not None
                and previous.last_focus_chat_id == last_focus_chat_id
            ):
                tail_records = previous.verbatim_tail[-tail_count:]

        handoff = HandoffState(
            short_term_memo=short_term_memo.strip(),
            mood=mood.strip() or "平静",
            last_focus_chat_id=last_focus_chat_id,
            last_focus_chat_name=focus_name,
            verbatim_tail=tail_records,
            updated_at=time.time(),
        )
        self._db.save_handoff(handoff)
        return handoff

    # ------------------------------------------------------------------
    # 2. 上一次唤醒行为记录（LastWakeRecord）
    # ------------------------------------------------------------------

    def load_last_wake(self) -> LastWakeRecord | None:
        return self._db.load_last_wake()

    def record_last_wake(
        self,
        *,
        session_id: str,
        wake_reason: str,
        wake_summary: str,
        close_reason: str,
        steps: int,
        messages_sent: int,
        focus_chat_id: str | None,
        next_wake_hint: str,
        started_at: float,
        ended_at: float,
    ) -> LastWakeRecord:
        focus_name = ""
        if focus_chat_id:
            chat_info = self._db.get_chat(focus_chat_id)
            focus_name = chat_info.name if chat_info else focus_chat_id
        record = LastWakeRecord(
            session_id=session_id,
            wake_reason=wake_reason,
            wake_summary=wake_summary,
            close_reason=close_reason,
            steps=steps,
            messages_sent=messages_sent,
            focus_chat_id=focus_chat_id,
            focus_chat_name=focus_name,
            next_wake_hint=next_wake_hint,
            started_at=started_at,
            ended_at=ended_at,
        )
        self._db.save_last_wake(record)
        return record

    # ------------------------------------------------------------------
    # 3. 格式化为 Wake Observation 文本块
    # ------------------------------------------------------------------

    def format_wake_section(
        self,
        handoff: HandoffState | None = None,
        last_wake: LastWakeRecord | None = None,
        now: float | None = None,
        *,
        skip_tail_chat_ids: set[str] | None = None,
    ) -> str:
        """将短期交接备忘、上次唤醒行为与最后 5-10 句原话格式化为自然上下文段落。"""
        current = now if now is not None else time.time()
        h = handoff if handoff is not None else self.load_handoff()
        lw = last_wake if last_wake is not None else self.load_last_wake()

        lines: list[str] = []
        if lw is not None and lw.ended_at > 0:
            gap = format_relative_time(lw.ended_at, current)
            reason_txt = _WAKE_REASON_BRIEF.get(lw.wake_reason, lw.wake_reason or "上次醒来")
            action_txt = f"发了 {lw.messages_sent} 句" if lw.messages_sent > 0 else "潜水未发言"
            close_txt = _CLOSE_REASON_BRIEF.get(lw.close_reason, lw.close_reason or "结束")
            focus_part = f"，主要看了【{lw.focus_chat_name}】" if lw.focus_chat_name else ""
            lines.append(
                f"上次唤醒行为（{gap}，{reason_txt}，{action_txt}后{close_txt}{focus_part}）"
            )

        if h.short_term_memo:
            gap = format_relative_time(h.updated_at, current)
            lines.append(f"上一阵子备忘（{gap}，心情：{h.mood}）：{h.short_term_memo}")

        if h.verbatim_tail:
            chat_tag = h.last_focus_chat_name or h.last_focus_chat_id or "上次会话"
            if skip_tail_chat_ids and h.last_focus_chat_id and h.last_focus_chat_id in skip_tail_chat_ids:
                lines.append(f"（{chat_tag}最新原话已直接展开在下方预览中，此处不重复）")
            else:
                lines.append(f"当时最后几句原话（{chat_tag}）：")
                for item in h.verbatim_tail:
                    clock = format_clock_time(float(item.get("created_at", current)))
                    lines.append(
                        f"  [{clock}] {item.get('sender', '?')}: {item.get('content', '')}"
                    )

        if not lines:
            return ""
        return "【短期记忆交接】\n" + "\n".join(lines)
