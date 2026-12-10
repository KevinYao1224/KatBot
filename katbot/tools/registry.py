"""中间工具注册与执行代理（Tool Registry & Broker）。

架构定位：位于 Plane 1 顶部、Plane 2 底部。
- 将通讯、消息视野、长期记忆、Skill、以及未来新增的小型源码扩展统一抽象为 JSON Schema Tool；
- 支持两级可见性：
  1. Core Tools（core=True）：每次 Session 醒来默认暴露给模型（保持极简 8-10 个）；
  2. On-Demand Tools（core=False）：默认隐藏，仅在模型调用 load_skill(name) 后动态挂载到当前 Session。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..store.models import Message, ObservedSpan

if TYPE_CHECKING:
    from ..runtime.policy import SessionPolicy

logger = logging.getLogger(__name__)

ToolHandler = Callable[[dict[str, Any], "ToolExecutionContext"], Awaitable[str]]


@dataclass(slots=True)
class ChatViewport:
    """单个会话在当前 Session 内的隐式“手机屏幕视口指针”（屏蔽底层 seq/msg_id）。"""

    chat_id: str
    chat_type: str
    top_seq: int  # 当前屏幕能看到的最早一条消息 seq
    bottom_seq: int  # 当前屏幕能看到的最新一条消息 seq
    earlier_unread_start_seq: int = 0  # 进群时跳过的更早未读起点
    earlier_unread_end_seq: int = 0  # 进群时跳过的更早未读终点
    initial_unread_count: int = 0  # 本次进群瞬间累计的未读条数（供动态翻阅上限计算）
    wake_previewed: bool = False  # v1.8.1 是否由醒来快照自动内联预览建立（便于显式 open_chat 无损保留旧游标）
    prev_read_cursor: int = 0  # 醒来自动预览推进游标前的原始已读游标


@dataclass(slots=True)
class ToolExecutionContext:
    """单次 Agent Session 生命周期内传递给所有工具的共享上下文。"""

    session_id: str
    started_at: float = field(default_factory=time.time)
    focus_chat_id: str | None = None
    focus_chat_type: str | None = None
    visited_chat_ids: list[str] = field(default_factory=list)
    viewports: dict[str, ChatViewport] = field(default_factory=dict)
    observed_spans: list[ObservedSpan] = field(default_factory=list)
    active_dynamic_tools: set[str] = field(default_factory=set)
    messages_sent_count: int = 0
    sent_count_by_chat: dict[str, int] = field(default_factory=dict)  # v1.9.0 按群统计本轮发言条数（含已入 Outbox）
    outbox_scheduled_count: int = 0  # v1.9.0 本轮交由 PacedOutbox 异步发射的条数
    listen_calls_count: int = 0  # v1.9.0 本轮调用 listen_chat 总次数（防副轨退化）
    listen_calls_group: int = 0  # v1.9.0 群聊 listen_chat 次数（独立计数）
    listen_calls_private: int = 0  # v1.9.0 私聊 listen_chat 次数（独立计数）
    max_messages_override: int | None = None  # 由 BotState 动态裁定的本轮发言配额（切入 ACTIVE 时可实时升级）
    max_steps_override: int | None = None  # 由 BotState 动态裁定的本轮最大步数
    max_duration_override: float | None = None  # 由 BotState 动态裁定的本轮最长持续秒数
    session_active_mode: bool = False  # 当前 Session 是否已处于 ACTIVE 活跃连聊模式
    is_admin_wake: bool = False  # 本次唤醒是否来自开发者消息
    policy: SessionPolicy | None = None  # v1.12.0 统一 Session 策略快照（单一事实来源）
    sent_messages: list[Message] = field(default_factory=list)
    last_send_ts: float = 0.0
    should_close: bool = False
    close_payload: dict[str, Any] = field(default_factory=dict)
    rolling_memo: str = ""  # 当前最新滚动工作记忆（供 send_message(and_close=True) 自动复用）
    light_interactions: list[dict[str, Any]] = field(default_factory=list)  # v1.8.2 本轮贴表情/戳一戳轻互动记录
    ref_handles: dict[str, dict[str, Any]] = field(default_factory=dict)
    _ref_lookup: dict[tuple[str, str], str] = field(default_factory=dict)

    def register_ref(self, kind: str, dedup_key: str, payload: dict[str, Any]) -> str:
        """为引用消息或合并转发分配单 Session 内不透明短句柄（如 r1 / f1），绝不暴露原始 DB ID。"""
        key = (kind, dedup_key)
        existing = self._ref_lookup.get(key)
        if existing is not None:
            return existing
        prefix = "r" if kind == "reply" else ("m" if kind == "msg" else "f")
        idx = sum(1 for k in self.ref_handles if k.startswith(prefix)) + 1
        handle = f"{prefix}{idx}"
        self.ref_handles[handle] = {"kind": kind, **payload}
        self._ref_lookup[key] = handle
        return handle

    def record_observed(
        self, chat_id: str, chat_type: str, start_seq: int, end_seq: int, mode: str = "verbatim"
    ) -> None:
        if start_seq <= 0 or end_seq < start_seq:
            return
        self.observed_spans.append(
            ObservedSpan(
                chat_id=chat_id,
                chat_type=chat_type,
                start_seq=start_seq,
                end_seq=end_seq,
                mode=mode,
            )
        )


@dataclass(slots=True)
class ToolSpec:
    """统一工具声明。"""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    core: bool = True  # True 表示常驻暴露；False 表示随 Skill 按需动态激活

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolBroker:
    """统一工具注册中心与执行代理。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._aliases: dict[str, str] = {}
        self._compat_handlers: dict[str, ToolHandler] = {}

    def register_alias(self, alias: str, target_name: str) -> None:
        """注册隐藏工具名别名（不额外占用 Core Tool Schema Token，仅用于平滑向后兼容）。"""
        self._aliases[alias] = target_name

    def register_compat_handler(self, name: str, handler: ToolHandler) -> None:
        """注册零 Schema 成本的隐藏兼容处理器（允许旧工具名透明执行，绝不暴露在 OpenAI Tools JSON 中）。"""
        self._compat_handlers[name] = handler

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            logger.warning("工具名重复注册，将覆盖旧实现: %s", spec.name)
        self._tools[spec.name] = spec

    def register_many(self, specs: list[ToolSpec]) -> None:
        for spec in specs:
            self.register(spec)

    def has_tool(self, name: str) -> bool:
        resolved = self._aliases.get(name, name)
        return resolved in self._tools or resolved in self._compat_handlers

    def get_openai_tools(self, ctx: ToolExecutionContext) -> list[dict[str, Any]]:
        """返回当前 Session 可见的工具清单（常驻 Core Tools + 已加载 Skill 激活的动态 Tools）。"""
        visible: list[dict[str, Any]] = []
        for spec in self._tools.values():
            if spec.core or spec.name in ctx.active_dynamic_tools:
                visible.append(spec.to_openai_schema())
        return visible

    async def execute(
        self, name: str, arguments: dict[str, Any], ctx: ToolExecutionContext
    ) -> str:
        """统一执行入口，内置异常兜底避免单个工具失败炸毁整个 Session。"""
        resolved_name = self._aliases.get(name, name)
        spec = self._tools.get(resolved_name)
        if spec is None:
            compat = self._compat_handlers.get(resolved_name)
            if compat is not None:
                try:
                    return await compat(arguments or {}, ctx)
                except Exception as exc:
                    logger.exception("执行兼容工具 %s 时发生异常", name)
                    return f"执行 '{name}' 时出了点小状况：{exc}"
            return f"没有找到名为 '{name}' 的动作/工具。"
        if not spec.core and resolved_name not in ctx.active_dynamic_tools:
            return f"工具 '{name}' 尚未启用，请先通过 load_skill 加载对应的技能。"
        try:
            return await spec.handler(arguments or {}, ctx)
        except Exception as exc:
            logger.exception("执行工具 %s 时发生异常", name)
            return f"执行 '{name}' 时出了点小状况：{exc}"
