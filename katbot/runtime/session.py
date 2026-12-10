"""Agent Session 统一执行循环（Wake → Think/Act Loop → Soft/Hard Close → Handoff）。

特点：
- 仅使用一个统一的 while 循环同时支持“自由漫游多群”和“`listen_chat` 连续专注对话”；
- 普通模型文本仅供内部 trace；供应商协议必需的 reasoning_content 仅在当前会话请求中回放；
- 内置两段式退出护栏（达到 80% 预算温和提醒收尾，100% 预算强制兜底退场）；
- 生命周期起止（配额裁定、短期交接截断、上次唤醒行为、社交电量遥测）统一委托给 `BotState`。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..bus import AsyncEventBus
from ..config import KatBotConfig
from ..llm.base import BaseLLMClient, LLMBudgetExhausted, ToolCall
from ..llm.thinking import resolve_main_thinking
from ..prompts.manager import PromptManager
from ..store.models import SessionClosedEvent, WakeReason, WakeSignal
from ..tools.registry import ToolBroker, ToolExecutionContext
from ..transport.outbox import PacedOutbox
from .context import WakeContextBuilder

if TYPE_CHECKING:
    from ..state.manager import BotState

logger = logging.getLogger(__name__)

TraceCallback = Callable[[str, str], None]


@dataclass(slots=True)
class SessionOutcome:
    """单次 Agent Session 结束后的结构化执行结果。"""

    session_id: str
    steps: int
    messages_sent: int
    close_reason: str
    next_wake_hint: str
    focus_chat_id: str | None


class _SessionHistory:
    """Keep a stable wake prefix and evict only whole, oldest exchanges."""

    def __init__(self, system: str, wake: str, *, limit: int | None, checkpoint_limit: int) -> None:
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": wake},
        ]
        self.checkpoint_chars = 0
        self._limit = limit
        self._checkpoint_limit = checkpoint_limit
        self._prefix_len = len(self.messages)
        self._chars = sum(map(self._message_chars, self.messages)) if limit is not None else 0
        self._exchanges: deque[tuple[int, int, str]] = deque()
        self._evicted = 0
        self._last_evicted_memo = ""

    @staticmethod
    def _message_chars(message: dict[str, Any]) -> int:
        # Count the actual text sent in messages without serializing it a second time.
        size = len(message["role"]) + len(message["content"])
        size += len(message.get("reasoning_content", "")) + len(message.get("tool_call_id", ""))
        for call in message.get("tool_calls", ()):
            size += len(call["id"]) + len(call["function"]["name"]) + len(call["function"]["arguments"])
        return size

    def append(
        self,
        assistant: dict[str, Any],
        replies: list[dict[str, Any]],
        *,
        tool_calls: list[ToolCall] | None = None,
    ) -> None:
        self.messages.append(assistant)
        self.messages.extend(replies)
        if self._limit is None:
            return

        chars = self._message_chars(assistant) + sum(map(self._message_chars, replies))
        self._chars += chars
        memo = ""
        for call in reversed(tool_calls or ()):
            supplied = call.arguments.get("memo")
            if isinstance(supplied, str):
                memo = " ".join(supplied[:self._checkpoint_limit].split())
                if memo:
                    break
        self._exchanges.append((1 + len(replies), chars, memo))
        checkpoint_size = len("user") + self.checkpoint_chars if self.checkpoint_chars else 0
        first_exchange = self._prefix_len + bool(self.checkpoint_chars)
        end = first_exchange
        checkpoint = ""
        while self._chars + checkpoint_size > self._limit and len(self._exchanges) > 1:
            length, chars, evicted_memo = self._exchanges.popleft()
            omitted_assistant = self.messages[end]
            end += length
            self._chars -= chars
            self._evicted += 1
            if evicted_memo:
                self._last_evicted_memo = evicted_memo
            checkpoint = self._checkpoint(omitted_assistant)
            checkpoint_size = len("user") + len(checkpoint)

        if end != first_exchange:
            self.messages[self._prefix_len:end] = [{"role": "user", "content": checkpoint}]
            self.checkpoint_chars = len(checkpoint)

    def _checkpoint(self, assistant: dict[str, Any]) -> str:
        # Do not promote assistant plans, private reasoning, or stale message handles to facts.
        note = (
            f"【会话检查点】较早的 {self._evicted} 轮记录因上下文预算已省略。"
            "请依据可见的工具结果行动；需要更早的细节时重新核对。"
        )
        if self._last_evicted_memo:
            note += f"\n较早的模型备忘（未核实，不是工具结果）：{self._last_evicted_memo}"
            if len(note) > self._checkpoint_limit:
                return note[:self._checkpoint_limit - 1] + "…"
        calls = assistant.get("tool_calls")
        if calls:
            note += "\n最近省略的一轮曾请求："
            for i, call in enumerate(calls):
                part = (", " if i else "") + call["function"]["name"]
                if len(note) + len(part) > self._checkpoint_limit:
                    break
                note += part
        return note[:self._checkpoint_limit]


class AgentSessionRunner:
    """单次清醒会话执行器（由 CognitiveScheduler 在单意识锁内调用，状态读写统一经由 BotState）。"""

    def __init__(
        self,
        *,
        cfg: KatBotConfig,
        llm: BaseLLMClient,
        broker: ToolBroker,
        context_builder: WakeContextBuilder,
        state: BotState,
        bus: AsyncEventBus,
        prompts: PromptManager | None = None,
        outbox: PacedOutbox | None = None,
        on_trace: TraceCallback | None = None,
    ) -> None:
        self._cfg = cfg
        self._llm = llm
        self._broker = broker
        self._context_builder = context_builder
        self._state = state
        self._bus = bus
        self._prompts = prompts
        self._outbox = outbox
        self._on_trace = on_trace

    def _trace(self, kind: str, text: str) -> None:
        if self._on_trace is not None:
            self._on_trace(kind, text)

    async def run(
        self,
        signal: WakeSignal,
        *,
        extra_wake_blocks: list[str] | None = None,
    ) -> SessionOutcome:
        session_id = f"sess_{uuid.uuid4().hex[:8]}"
        started_at = time.time()
        if self._state.is_month_budget_exhausted(started_at):
            return SessionOutcome(session_id, 0, 0, "month_exhausted", "rest", None)

        memory_generation = self._state._db.memory_work_generation()
        ctx = ToolExecutionContext(
            session_id=session_id, started_at=started_at, defer_observations=True
        )

        # 1. 先由 BotState 经由 SessionPolicy 统一裁定本轮策略并挂到 ctx（WakeContext / Runner / Tools 单一事实来源）
        budget = self._state.begin_session(signal, started_at)
        policy = budget.policy
        ctx.policy = policy
        ctx.is_admin_wake = policy.is_admin_wake if policy is not None else (signal.reason == WakeReason.ADMIN_MESSAGE)
        ctx.session_active_mode = budget.is_active
        ctx.max_messages_override = budget.max_messages
        ctx.max_steps_override = budget.max_steps
        ctx.max_duration_override = budget.max_duration

        def _cancel_selected_outboxes(cids: list[str]) -> None:
            if self._outbox is None:
                return
            for cid in cids:
                self._outbox.cancel_chat(cid, reason="superseded")

        if self._outbox is not None and signal.chat_id:
            self._outbox.cancel_chat(signal.chat_id, reason="superseded")

        system_prompt = self._context_builder.build_system_prompt()
        wake_obs = await self._context_builder.build_wake_observation_async(
            signal,
            extra_blocks=extra_wake_blocks,
            ctx=ctx,
            on_chats_selected=_cancel_selected_outboxes,
        )
        session_cfg = self._cfg.session
        history = _SessionHistory(
            system_prompt,
            wake_obs,
            limit=max(1, session_cfg.compact_context_max_chars) if session_cfg.rolling_compact_enabled else None,
            checkpoint_limit=max(1, session_cfg.compact_max_chars),
        )

        # Commit preview and tool observations only after the request carrying them succeeds.
        soft_ratio = self._cfg.session.soft_limit_ratio

        self._trace(
            "session_start",
            f"=== Session {session_id} 唤醒 ({signal.reason.value}{budget.trace_summary}) ===",
        )

        steps = 0
        soft_reminded = False
        idle_text_turns = 0
        close_reason = "completed"
        focus_chat_id: str | None = None
        next_wake_hint = "rest"
        turn_eff_tokens = 0.0
        turn_prompt_tokens = 0
        turn_cached_tokens = 0
        turn_completion_tokens = 0
        notice_count = 0
        any_llm_succeeded = False

        try:
            while steps < (ctx.max_steps_override or self._cfg.session.max_steps):
                cur_max_steps = ctx.max_steps_override or self._cfg.session.max_steps
                cur_max_dur = ctx.max_duration_override or self._cfg.session.max_duration_sec
                elapsed = time.time() - started_at
                if elapsed >= cur_max_dur:
                    close_reason = "max_duration_reached"
                    break
                live_tok_budget = (
                    ctx.policy.token_soft_budget
                    if ctx.policy is not None
                    else (
                        max(0, int(self._cfg.session.active_window_token_budget or 0))
                        if (ctx.session_active_mode and not ctx.is_admin_wake)
                        else 0
                    )
                )
                if live_tok_budget > 0 and turn_eff_tokens >= live_tok_budget:
                    close_reason = "active_budget_reached"
                    break

                steps += 1
                visible_tools = self._broker.get_openai_tools(ctx)
                # 基于 [thinking] 场景策略决定本步思考档位（全量 low 基准 + 按场景自动提/降档）
                active_chat_count = max(len(ctx.viewports), 1 if ctx.focus_chat_id else 0)
                step_level, step_scene = resolve_main_thinking(
                    self._cfg.thinking,
                    wake_reason=signal.reason,
                    is_admin_wake=bool(ctx.is_admin_wake),
                    is_active=bool(ctx.session_active_mode),
                    chat_count=active_chat_count,
                    step_index=steps,
                )

                usage_meta = {
                    "session_id": session_id,
                    "wake_reason": signal.reason.value,
                    "step_index": steps,
                    "thinking_level": step_level,
                    "thinking_scene": step_scene,
                    "thinking_enabled": step_level != "off",
                    "thinking_requested": False,
                    "compact_chars": history.checkpoint_chars,
                }
                resp = await self._llm.chat_safe(
                    history.messages,
                    tools=visible_tools,
                    role="main",
                    thinking_level=step_level,
                    usage_meta=usage_meta,
                )
                if resp.finish_reason == "content_filter":
                    close_reason = "error"
                    break
                if notice_count:
                    self._bus.ack_notices(notice_count)
                    notice_count = 0
                any_llm_succeeded = True
                ctx.commit_observations()
                if resp.usage:
                    p_tok = int(resp.usage.get("prompt_tokens") or 0)
                    c_tok = int(resp.usage.get("cached_tokens") or 0)
                    o_tok = int(resp.usage.get("completion_tokens") or 0)
                    turn_prompt_tokens += p_tok
                    turn_cached_tokens += c_tok
                    turn_completion_tokens += o_tok
                    turn_eff_tokens += self._state.psyche.energy_engine.compute_effective_tokens(
                        prompt_tokens=p_tok,
                        cached_tokens=c_tok,
                        completion_tokens=o_tok,
                        role="main",
                    )

                if resp.content:
                    self._trace("thought", f"[内心] {resp.content.strip()}")

                assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
                if resp.replay_reasoning_content:
                    assistant_msg["reasoning_content"] = resp.reasoning_content
                if resp.tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in resp.tool_calls
                    ]

                if not resp.tool_calls:
                    idle_text_turns += 1
                    if idle_text_turns >= 2:
                        close_reason = "no_tool_auto_close"
                        break
                    notices = self._bus.peek_notices()
                    notice_count = len(notices)
                    notice_txt = ("\n" + "\n".join(notices)) if notices else ""
                    no_tool_msg = (
                        self._prompts.render("no_tool_reminder")
                        if self._prompts is not None
                        else (
                            "（提醒：你刚才只是内心想了一下，并没有对外执行任何动作。"
                            "如果要说话请调 send_message；如果打算结束本次刷手机，请调用 close_session。）"
                        )
                    )
                    history.append(assistant_msg, [{"role": "user", "content": no_tool_msg + notice_txt}])
                    continue

                idle_text_turns = 0
                step_tool_msgs: list[dict[str, Any]] = []

                def _is_concurrent_readonly_call(name: str, exec_args: dict[str, Any]) -> bool:
                    if name in (
                        "recall_memory",
                        "open_chat",
                        "scroll_up",
                        "skim_chat",
                        "inspect_ref",
                        "list_chats",
                        "glance_keyword",
                        "check_person",
                        "read_chat",
                    ):
                        return True
                    if name == "memory":
                        act = str(exec_args.get("action") or "").strip().lower()
                        return act in ("", "recall", "search", "query", "list")
                    return False

                def _can_run_calls_concurrently(
                    prepared: list[tuple[Any, dict[str, Any]]]
                ) -> bool:
                    if len(prepared) < 2:
                        return False
                    seen_viewport_chats: set[str] = set()
                    for tc_item, e_args in prepared:
                        if not _is_concurrent_readonly_call(tc_item.name, e_args):
                            return False
                        is_vp_op = tc_item.name in ("open_chat", "scroll_up", "skim_chat") or (
                            tc_item.name == "read_chat"
                            and str(e_args.get("action") or "open").strip().lower()
                            in ("open", "view", "enter", "up", "scroll_up", "scroll", "skim")
                        )
                        if is_vp_op:
                            raw_cid = e_args.get("chat_id")
                            raw_cids = e_args.get("chat_ids")
                            if raw_cids:
                                targets = (
                                    [str(x).strip() for x in raw_cids if str(x).strip()]
                                    if isinstance(raw_cids, list)
                                    else [str(raw_cids).strip()]
                                )
                            else:
                                targets = [str(raw_cid or "").strip()]
                            # 未指定 chat_id（依赖 focus_chat_id）或同会话重复操作保持严格顺序执行
                            if not targets or any(not t for t in targets):
                                return False
                            for t in targets:
                                if t in seen_viewport_chats:
                                    return False
                                seen_viewport_chats.add(t)
                    return True

                prepared_calls = [
                    (
                        tc,
                        {
                            k: v
                            for k, v in (tc.arguments or {}).items()
                            if k not in ("memo", "think_next")
                        },
                    )
                    for tc in resp.tool_calls
                ]

                if _can_run_calls_concurrently(prepared_calls):
                    for tc, _ in prepared_calls:
                        self._trace(
                            "tool_call",
                            f"[Tool->] {tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})",
                        )
                    raw_results = await asyncio.gather(
                        *(
                            self._broker.execute(tc.name, exec_args, ctx)
                            for tc, exec_args in prepared_calls
                        )
                    )
                else:
                    raw_results = []
                    for tc, exec_args in prepared_calls:
                        self._trace(
                            "tool_call",
                            f"[Tool->] {tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})",
                        )
                        raw_results.append(await self._broker.execute(tc.name, exec_args, ctx))

                for idx, ((tc, _), result_text) in enumerate(zip(prepared_calls, raw_results)):
                    is_last_call = idx == len(resp.tool_calls) - 1
                    if is_last_call and not ctx.should_close:
                        extra_notes: list[str] = []
                        notices = self._bus.peek_notices()
                        notice_count = len(notices)
                        if notices:
                            extra_notes.append("[旁路新动态]\n" + "\n".join(f"- {n}" for n in notices))

                        cur_elapsed = time.time() - started_at
                        live_max_steps = ctx.max_steps_override or self._cfg.session.max_steps
                        live_max_dur = ctx.max_duration_override or self._cfg.session.max_duration_sec
                        live_tok_budget = (
                            ctx.policy.token_soft_budget
                            if ctx.policy is not None
                            else (
                                max(0, int(self._cfg.session.active_window_token_budget or 0))
                                if (ctx.session_active_mode and not ctx.is_admin_wake)
                                else 0
                            )
                        )
                        near_active_budget = (
                            live_tok_budget > 0
                            and turn_eff_tokens >= live_tok_budget * soft_ratio
                        )
                        if not soft_reminded and (
                            steps >= int(live_max_steps * soft_ratio)
                            or cur_elapsed >= live_max_dur * soft_ratio
                            or near_active_budget
                        ):
                            soft_reminded = True
                            soft_hint = (
                                self._prompts.render("soft_limit_hint")
                                if self._prompts is not None
                                else (
                                    "[内部节律提示] 本次清醒已经持续了一阵子，注意力快耗尽了，"
                                    "请尽快自然收尾并调用 close_session。"
                                )
                            )
                            extra_notes.append(soft_hint)

                        if extra_notes:
                            result_text = result_text + "\n\n" + "\n\n".join(extra_notes)

                    self._trace("tool_result", f"[<-Tool] {tc.name}: {result_text[:240]}")
                    step_tool_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result_text,
                        }
                    )

                if ctx.should_close:
                    close_reason = "model_closed"
                    break
                history.append(assistant_msg, step_tool_msgs, tool_calls=resp.tool_calls)
            else:
                close_reason = "max_steps_reached"
        except asyncio.CancelledError:
            close_reason = "cancelled"
            raise
        except LLMBudgetExhausted:
            close_reason = "month_exhausted"
        except Exception:
            logger.exception("Agent Session %s 执行异常，将强制保存交接并退出", session_id)
            close_reason = "error"
        finally:
            ctx.discard_observations()
            ended_at = time.time()
            db_eff_tokens = self._state._db.sum_effective_tokens_since(started_at)
            session_eff_tokens = max(0.0, turn_eff_tokens, db_eff_tokens)
            trigger_uid = str((signal.meta or {}).get("sender_id") or "").strip() or None
            # 1. 经由 BotState 同步落盘：防刷屏 + 心情条 + 预期性价比 ROI + 短期交接 + 上次唤醒行为
            handoff, last_wake = self._state.finish_session(
                session_id=session_id,
                signal=signal,
                started_at=started_at,
                ended_at=ended_at,
                steps=steps,
                close_reason=close_reason,
                focus_chat_id=(
                    ctx.focus_chat_id if (
                        ctx.focus_chat_id in ctx.visited_chat_ids
                        or any(m.chat_id == ctx.focus_chat_id for m in ctx.confirmed_outbox_messages)
                    )
                    else (
                        ctx.confirmed_outbox_messages[-1].chat_id if ctx.confirmed_outbox_messages
                        else ctx.visited_chat_ids[-1] if ctx.visited_chat_ids else None
                    )
                ),
                sent_messages=ctx.sent_messages,
                confirmed_outbox_messages=ctx.confirmed_outbox_messages,
                close_payload=ctx.close_payload,
                visited_chat_ids=list(ctx.visited_chat_ids),
                session_effective_tokens=session_eff_tokens,
                light_interactions=list(ctx.light_interactions),
                observed_spans=(
                    ctx.observed_spans
                    if memory_generation == self._state._db.memory_work_generation()
                    else []
                ),
                outbox_scheduled_count=ctx.outbox_scheduled_count,
                reported_messages_sent=ctx.messages_sent_count,
                was_active=bool(ctx.session_active_mode),
                prompt_tokens=turn_prompt_tokens,
                cached_tokens=turn_cached_tokens,
                completion_tokens=turn_completion_tokens,
                shown_plan_ids=list(ctx.shown_plan_ids),
                touched_plan_ids=set(ctx.touched_plan_ids),
                outbox_queued_messages=list(ctx.outbox_queued_messages),
                any_llm_succeeded=any_llm_succeeded,
            )
            focus_chat_id = handoff.last_focus_chat_id
            next_wake_hint = last_wake.next_wake_hint

            # Earlier successful requests still count when a later request fails or is cancelled.
            if any_llm_succeeded:
                self._bus.emit_session_closed(
                    SessionClosedEvent(
                        session_id=session_id,
                        started_at=started_at,
                        ended_at=ended_at,
                        close_reason=close_reason,
                        observed_spans=list(ctx.observed_spans),
                        sent_messages=list(ctx.sent_messages),
                        short_term_memo=handoff.short_term_memo,
                        trigger_user_id=trigger_uid,
                        focus_chat_id=focus_chat_id,
                        memory_generation=memory_generation,
                    )
                )
            self._trace(
                "session_end",
                f"=== Session {session_id} 结束 ({close_reason}, steps={steps}, sent={ctx.messages_sent_count}) ===",
            )

        return SessionOutcome(
            session_id=session_id,
            steps=steps,
            messages_sent=ctx.messages_sent_count,
            close_reason=close_reason,
            next_wake_hint=next_wake_hint,
            focus_chat_id=focus_chat_id,
        )
