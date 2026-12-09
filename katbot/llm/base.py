"""统一模型 API 抽象接口与响应结构。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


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
    """多模型路由网关基类（role 支持 'main' / 'skim' / 'memory'）。"""

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        role: str = "main",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """执行一次多轮对话/工具调用推理。"""

    async def embed(self, texts: list[str]) -> list[list[float]] | None:
        """将文本批量转为向量；未配置 Embedding 模型或调用失败时返回 None（触发优雅降级）。"""
        return None

    async def close(self) -> None:
        """释放底层连接池。"""
