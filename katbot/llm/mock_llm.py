"""离线 CLI 仿真与自动化测试用 MockLLMClient。

支持两种工作模式：
1. 脚本队列模式（scripted_responses）：测试中精确注入每一步的 ToolCall / 响应；
2. 内置启发式演示模式（无脚本时）：自动模拟一个会进群看最新消息、速览积压、发短句、
   尝试连聊并最终优雅 close_session 的拟人行为，方便零 API Key 体验完整闭环。
"""

from __future__ import annotations

import re
import uuid
from collections import deque
from collections.abc import Callable
from typing import Any

from .base import BaseLLMClient, LLMResponse, ToolCall

_CHAT_ID_RE = re.compile(r"((?:group|private):[A-Za-z0-9_-]+)")


class MockLLMClient(BaseLLMClient):
    """零网络依赖的本地模拟推理引擎。"""

    def __init__(
        self,
        scripted_responses: list[LLMResponse] | None = None,
        *,
        embed_fn: Callable[[list[str]], list[list[float]] | None] | None = None,
        memory_response: str | None = None,
    ) -> None:
        self._script: deque[LLMResponse] = deque(scripted_responses or [])
        self._embed_fn = embed_fn
        self._memory_response = memory_response
        self.call_history: list[dict[str, Any]] = []
        self.embed_calls: list[list[str]] = []

    def enqueue(self, *responses: LLMResponse) -> None:
        self._script.extend(responses)

    async def embed(self, texts: list[str]) -> list[list[float]] | None:
        self.embed_calls.append(list(texts))
        if self._embed_fn is None:
            return None
        return self._embed_fn(texts)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        role: str = "main",
        temperature: float | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
        thinking_level: str | None = None,
        usage_meta: dict[str, Any] | None = None,
    ) -> LLMResponse:
        eff_enable = (
            (str(thinking_level).strip().lower() not in ("", "off", "none"))
            if thinking_level is not None
            else enable_thinking
        )
        self.call_history.append(
            {
                "role": role,
                "messages": list(messages),
                "tools": tools,
                "enable_thinking": eff_enable,
                "thinking_level": thinking_level,
                "usage_meta": dict(usage_meta or {}),
            }
        )

        if role == "skim":
            # 模拟 Skim Subagent：返回口语化的模糊印象
            user_text = str(messages[-1].get("content", "")) if messages else ""
            lines = [ln.strip() for ln in user_text.splitlines() if ln.strip().startswith("[")]
            sample = lines[0][:40] if lines else "一些零碎闲聊"
            return LLMResponse(
                content=(
                    f"快速扫了一遍前面的 {max(len(lines), 1)} 条记录，大家主要在围绕“{sample}”这类话题扯淡，"
                    "气氛挺轻松的，中间插了几个梗，没什么需要特意正经回应的大事。"
                )
            )

        if role == "memory":
            # 模拟后台记忆巩固：支持测试自定义返回 JSON，默认返回合法空结构
            return LLMResponse(
                content=self._memory_response or '{"operations": [], "profile_updates": []}'
            )

        if self._script:
            resp = self._script.popleft()
            if resp.usage:
                meta_out = dict(usage_meta or {})
                if thinking_level is not None and "thinking_level" not in meta_out:
                    meta_out["thinking_level"] = str(thinking_level).strip().lower()
                if "thinking_enabled" not in meta_out:
                    meta_out["thinking_enabled"] = bool(eff_enable)
                self._emit_usage(
                    role=role,
                    model="mock-llm",
                    prompt_tokens=int(resp.usage.get("prompt_tokens") or 0),
                    cached_tokens=int(resp.usage.get("cached_tokens") or 0),
                    completion_tokens=int(resp.usage.get("completion_tokens") or 0),
                    reasoning_tokens=int(resp.usage.get("reasoning_tokens") or 0),
                    meta=meta_out,
                )
            return resp

        # 启发式演示模式：根据当前 Session 已经调用过的工具决定下一步
        return self._heuristic_step(messages)

    def _heuristic_step(self, messages: list[dict[str, Any]]) -> LLMResponse:
        tool_names_called: list[str] = []
        last_tool_result = ""
        target_chat: str | None = None

        for m in messages:
            if m.get("role") == "assistant":
                content_str = str(m.get("content") or "")
                for known in ("open_chat", "read_chat", "skim_chat", "send_message", "listen_chat"):
                    if f"{known}(" in content_str:
                        tool_names_called.append(known)
                if m.get("tool_calls"):
                    for tc in m["tool_calls"]:
                        fn = tc.get("function") or {}
                        tool_names_called.append(str(fn.get("name") or ""))
            if m.get("role") == "tool":
                last_tool_result = str(m.get("content") or "")
            if m.get("role") == "user" and target_chat is None:
                found = _CHAT_ID_RE.findall(str(m.get("content") or ""))
                if found:
                    target_chat = found[0]

        if not target_chat:
            return LLMResponse(
                content="看了眼消息列表，大家都很安静，先接着摸鱼吧。",
                tool_calls=[
                    ToolCall(
                        id=f"mock_{uuid.uuid4().hex[:6]}",
                        name="close_session",
                        arguments={
                            "short_term_memo": "醒来看了一圈，暂时没什么动静。",
                            "mood": "悠闲",
                            "next_wake_hint": "normal",
                        },
                    )
                ],
            )

        if "open_chat" not in tool_names_called:
            return LLMResponse(
                content=f"看到 {target_chat} 有新动静，先点进去扫一眼最新的几句话。",
                tool_calls=[
                    ToolCall(
                        id=f"mock_{uuid.uuid4().hex[:6]}",
                        name="open_chat",
                        arguments={"chat_id": target_chat},
                    )
                ],
            )

        if "更早的未读" in last_tool_result and "skim_chat" not in tool_names_called:
            return LLMResponse(
                content="前面还积了挺多未读，先快速划拉扫个大概印象。",
                tool_calls=[
                    ToolCall(
                        id=f"mock_{uuid.uuid4().hex[:6]}",
                        name="skim_chat",
                        arguments={"chat_id": target_chat, "target": "earlier_unread"},
                    )
                ],
            )

        if "send_message" not in tool_names_called:
            return LLMResponse(
                content="大概看明白了，顺嘴回一句就行，别太长。",
                tool_calls=[
                    ToolCall(
                        id=f"mock_{uuid.uuid4().hex[:6]}",
                        name="send_message",
                        arguments={"chat_id": target_chat, "text": "哈哈刚刷到，你们聊得挺热闹啊"},
                    )
                ],
            )

        return LLMResponse(
            content="先回完这句，待会儿再来看看。",
            tool_calls=[
                ToolCall(
                    id=f"mock_{uuid.uuid4().hex[:6]}",
                    name="close_session",
                    arguments={
                        "short_term_memo": f"刚才去 {target_chat} 看了眼未读并顺手搭了句话。",
                        "mood": "轻松",
                        "next_wake_hint": "normal",
                    },
                )
            ],
        )
