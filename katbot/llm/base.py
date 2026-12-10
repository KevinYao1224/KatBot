"""统一模型 API 抽象接口与响应结构。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

UsageCallback = Callable[..., None]
RequestGuard = Callable[[], None]


class LLMBudgetExhausted(RuntimeError):
    """请求尚未发出，本地自然月计费额度已用尽。"""


@dataclass(slots=True)
class ToolCall:
    """标准化的模型工具调用请求。"""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LLMResponse:
    """标准化的单步推理响应。

    注意：在 KatBot 的认知循环中，content 与 reasoning_content 默认只作为
    内部思维链（CoT）用于日志记录与后续推理上下文，不会直接发到 QQ。
    """

    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)


class BaseLLMClient(ABC):
    """多模型路由网关基类（role 支持 'main' / 'skim' / 'memory' / 'embedding'）。"""

    _on_usage: UsageCallback | None = None
    _request_guard: RequestGuard | None = None

    def set_request_guard(self, guard: RequestGuard) -> None:
        """由应用绑定账本；真实客户端在发送每个上游请求前执行。"""
        self._request_guard = guard

    def _check_request_guard(self) -> None:
        if self._request_guard is not None:
            self._request_guard()

    def set_on_usage(self, callback: UsageCallback | None) -> None:
        """注册轻量 Token 用量回调。"""
        self._on_usage = callback

    def _emit_usage(
        self,
        *,
        role: str,
        model: str,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        cb = getattr(self, "_on_usage", None)
        if cb is not None and (prompt_tokens > 0 or completion_tokens > 0):
            try:
                cb(
                    role,
                    model,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    reasoning_tokens,
                    meta=meta,
                )
            except TypeError:
                cb(role, model, prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens)

    @abstractmethod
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
        """执行一次多轮对话/工具调用推理。"""

    async def chat_safe(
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
        """兼容自定义 BaseLLMClient 子类（未声明新关键字参数时自动逐级回退旧签名）。"""
        try:
            return await self.chat(
                messages,
                tools=tools,
                role=role,
                temperature=temperature,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                thinking_level=thinking_level,
                usage_meta=usage_meta,
            )
        except TypeError:
            try:
                return await self.chat(
                    messages,
                    tools=tools,
                    role=role,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    enable_thinking=enable_thinking,
                    usage_meta=usage_meta,
                )
            except TypeError:
                return await self.chat(
                    messages,
                    tools=tools,
                    role=role,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

    async def embed(self, texts: list[str]) -> list[list[float]] | None:
        """将文本批量转为向量；未配置 Embedding 模型或调用失败时返回 None（触发优雅降级）。"""
        return None

    async def close(self) -> None:
        """释放底层连接池。"""
