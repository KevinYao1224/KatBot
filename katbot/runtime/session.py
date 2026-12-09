"""Agent Session 统一执行循环（Wake → Think/Act Loop → Soft/Hard Close → Handoff）。

特点：
- 仅使用一个统一的 while 循环同时支持“自由漫游多群”和“`listen_chat` 连续专注对话”；
- 模型普通输出文本与 reasoning_content 仅视为内部思维链（CoT），通过可选 trace 回调观测，绝不直接发送；
- 内置两段式退出护栏（达到 85% 预算温和提醒收尾，100% 预算强制兜底退场）；
- 结束时同步写入 Handoff + 自动截取最后 5-10 句原文尾巴，并异步抛出 SessionClosedEvent。
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..bus import AsyncEventBus
from ..config import KatBotConfig
from ..llm.base import BaseLLMClient
from ..memory.manager import MemoryManager
from ..prompts.manager import PromptManager
from ..store.models import SessionClosedEvent, WakeReason, WakeSignal
from ..tools.registry import ToolBroker, ToolExecutionContext
from .context import WakeContextBuilder
from .homeostasis import HomeostasisMonitor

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


class AgentSessionRunner:
    """单次清醒会话执行器（由 CognitiveScheduler 在单意识锁内调用）。"""

    def __init__(
        self,
        *,
        cfg: KatBotConfig,
        llm: BaseLLMClient,
        broker: ToolBroker,
        context_builder: WakeContextBuilder,
        memory: MemoryManager,
        bus: AsyncEventBus,
        prompts: PromptManager | None = None,
        homeostasis: HomeostasisMonitor | None = None,
        on_trace: TraceCallback | None = None,
    ) -> None:
        self._cfg = cfg
        self._llm = llm
        self._broker = broker
        self._context_builder = context_builder
        self._memory = memory
        self._bus = bus
        self._prompts = prompts
        self._homeostasis = homeostasis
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
        ctx = ToolExecutionContext(session_id=session_id, started_at=started_at)

        # 清空上一次残留的过期旁路提醒
        self._bus.pop_notices()

        system_prompt = self._context_builder.build_system_prompt()
        wake_obs = self._context_builder.build_wake_observation(
            signal, extra_blocks=extra_wake_blocks
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": wake_obs},
        ]

        max_steps = self._cfg.session.max_steps
        max_dur = self._cfg.session.max_duration_sec
        soft_ratio = self._cfg.session.soft_limit_ratio

        # 由稳态负反馈控制器动态决定本轮的发言配额与最大步数
        snap_desc = ""
        if self._homeostasis is not None:
            snap = self._homeostasis.evaluate(
                started_at, is_admin_wake=(signal.reason == WakeReason.ADMIN_MESSAGE)
            )
            ctx.max_messages_override = snap.effective_max_messages
            max_steps = snap.effective_max_steps
            snap_desc = (
                f", fatigue={snap.fatigue:+.2f}, quota={snap.effective_max_messages}, "
                f"m15={snap.msgs_15m}, act30={snap.active_ratio_30m:.0%}"
            )

        self._trace(
            "session_start",
            f"=== Session {session_id} 唤醒 ({signal.reason.value}{snap_desc}) ===",
        )

        steps = 0
        soft_reminded = False
        idle_text_turns = 0
        close_reason = "completed"

        try:
            while steps < max_steps:
                elapsed = time.time() - started_at
                if elapsed >= max_dur:
                    close_reason = "max_duration_reached"
                    break

                steps += 1
                visible_tools = self._broker.get_openai_tools(ctx)
                resp = await self._llm.chat(messages, tools=visible_tools, role="main")

                if resp.reasoning_content:
                    self._trace("cot", f"[CoT] {resp.reasoning_content.strip()}")
                if resp.content:
                    self._trace("thought", f"[内心] {resp.content.strip()}")

                # 构造标准 assistant 消息回写对话历史
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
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
                messages.append(assistant_msg)

                # 若模型本轮只吐了内心思考、没有调用任何工具：轻柔提醒一次，连续两次则自动收尾
                if not resp.tool_calls:
                    idle_text_turns += 1
                    if idle_text_turns >= 2:
                        close_reason = "no_tool_auto_close"
                        break
                    notices = self._bus.pop_notices()
                    notice_txt = ("\n" + "\n".join(notices)) if notices else ""
                    no_tool_msg = (
                        self._prompts.render("no_tool_reminder")
                        if self._prompts is not None
                        else (
                            "（提醒：你刚才只是内心想了一下，并没有对外执行任何动作。"
                            "如果要说话请调 send_message；如果打算结束本次刷手机，请调用 close_session。）"
                        )
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": no_tool_msg + notice_txt,
                        }
                    )
                    continue

                idle_text_turns = 0

                # 顺序执行本轮全部工具调用，并将旁路提醒与预算软提示附着在最后一条结果后
                for idx, tc in enumerate(resp.tool_calls):
                    self._trace(
                        "tool_call",
                        f"[Tool->] {tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})",
                    )
                    result_text = await self._broker.execute(tc.name, tc.arguments, ctx)

                    is_last_call = idx == len(resp.tool_calls) - 1
                    if is_last_call and not ctx.should_close:
                        extra_notes: list[str] = []
                        notices = self._bus.pop_notices()
                        if notices:
                            extra_notes.append("[旁路新动态]\n" + "\n".join(f"- {n}" for n in notices))

                        cur_elapsed = time.time() - started_at
                        if not soft_reminded and (
                            steps >= int(max_steps * soft_ratio)
                            or cur_elapsed >= max_dur * soft_ratio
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
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result_text,
                        }
                    )

                if ctx.should_close:
                    close_reason = "model_closed"
                    break
            else:
                close_reason = "max_steps_reached"
        except Exception:
            logger.exception("Agent Session %s 执行异常，将强制保存交接并退出", session_id)
            close_reason = "error"
        finally:
            ended_at = time.time()
            # 0. 向自我统计稳态控制器登记本轮运行耗时与实际发言时间戳
            if self._homeostasis is not None:
                self._homeostasis.record_session(
                    started_at=started_at,
                    ended_at=ended_at,
                    sent_timestamps=[m.created_at for m in ctx.sent_messages],
                )

            # 1. 同步写入交接备忘 + 自动截取最后聚焦会话的最后 5-10 句原文尾巴
            prev_handoff = self._memory.load_handoff()
            focus_chat_id = ctx.focus_chat_id or prev_handoff.last_focus_chat_id
            memo = ctx.close_payload.get("short_term_memo") or (
                f"本轮因 {close_reason} 结束，共互动 {ctx.messages_sent_count} 条消息。"
            )
            mood = ctx.close_payload.get("mood") or prev_handoff.mood or "平静"
            next_wake_hint = ctx.close_payload.get("next_wake_hint") or "normal"

            self._memory.build_and_save_handoff(
                short_term_memo=memo,
                mood=mood,
                last_focus_chat_id=focus_chat_id,
            )

            # 2. 异步抛出 SessionClosedEvent（仅附带本轮实际观察到的消息区间，供后台巩固长期记忆）
            self._bus.emit_session_closed(
                SessionClosedEvent(
                    session_id=session_id,
                    started_at=started_at,
                    ended_at=ended_at,
                    close_reason=close_reason,
                    observed_spans=list(ctx.observed_spans),
                    sent_messages=list(ctx.sent_messages),
                    short_term_memo=memo,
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
