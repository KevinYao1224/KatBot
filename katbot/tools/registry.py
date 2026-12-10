"""中间工具注册与执行代理（Tool Registry & Broker）。

架构定位：位于 Plane 1 顶部、Plane 2 底部。
- 将通讯、消息视野、长期记忆、Skill、以及未来新增的小型源码扩展统一抽象为 JSON Schema Tool；
- 支持两级可见性：
  1. Core Tools（core=True）：每次 Session 醒来默认暴露给模型（保持极简 8-10 个）；
  2. On-Demand Tools（core=False）：默认隐藏，仅在模型调用 load_skill(name) 后动态挂载到当前 Session。
"""

from __future__ import annotations

import copy
import json
import logging
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..prompts.catalog import estimate_tokens
from ..store.models import Message, ObservedSpan

if TYPE_CHECKING:
    from ..prompts.manager import PromptManager
    from ..runtime.policy import SessionPolicy
    from ..skills.manager import SkillManager

logger = logging.getLogger(__name__)

ToolHandler = Callable[[dict[str, Any], "ToolExecutionContext"], Awaitable[str]]
_tool_observations: ContextVar[tuple[ToolExecutionContext, list[Callable[[], None]]] | None]
_tool_observations = ContextVar("tool_observations", default=None)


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
    defer_observations: bool = False
    _pending_observations: list[Callable[[], None]] = field(default_factory=list)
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
    confirmed_outbox_messages: list[Message] = field(default_factory=list)
    outbox_queued_messages: list[Message] = field(default_factory=list)
    last_send_ts: float = 0.0
    should_close: bool = False
    close_payload: dict[str, Any] = field(default_factory=dict)
    light_interactions: list[dict[str, Any]] = field(default_factory=list)  # v1.8.2 本轮贴表情/戳一戳轻互动记录
    shown_plan_ids: list[int] = field(default_factory=list)  # 本轮醒来快照中展示过的中期记忆条目 ID
    touched_plan_ids: set[int] = field(default_factory=set)  # 本轮显式新增/更新/ping/boost/promote/drop 的中期条目 ID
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

    def discard_refs_after(self, count: int) -> None:
        while len(self.ref_handles) > count:
            self.ref_handles.popitem()
            self._ref_lookup.popitem()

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

    def stage_observation(
        self,
        messages: list[Message],
        *,
        mode: str = "verbatim",
        contiguous: bool = True,
        on_delivered: Callable[[], None] | None = None,
    ) -> None:
        """Associate only the supplied messages and effects with a delivered result."""
        def commit() -> None:
            if messages:
                first = messages[0]
                if contiguous:
                    self.record_observed(first.chat_id, first.chat_type, first.seq, messages[-1].seq, mode)
                else:
                    start = end = first.seq
                    for idx in range(1, len(messages)):
                        seq = messages[idx].seq
                        if seq != end + 1:
                            self.record_observed(first.chat_id, first.chat_type, start, end, mode)
                            start = seq
                        end = seq
                    self.record_observed(first.chat_id, first.chat_type, start, end, mode)
            if on_delivered is not None:
                on_delivered()

        batch = _tool_observations.get()
        if batch is not None and batch[0] is self:
            batch[1].append(commit)
        else:
            self._pending_observations.append(commit)

    def commit_observations(self) -> None:
        if not self._pending_observations:
            return
        pending, self._pending_observations = self._pending_observations, []
        for commit in pending:
            commit()

    def discard_observations(self) -> None:
        self._pending_observations.clear()


@dataclass(slots=True)
class ToolSpec:
    """统一工具声明。"""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    core: bool = True  # True 表示常驻暴露；False 表示随 Skill 按需动态激活

    def to_openai_schema(self, override: dict[str, Any] | None = None) -> dict[str, Any]:
        desc = self.description
        params = copy.deepcopy(self.parameters)
        if isinstance(override, dict):
            ov_desc = override.get("description")
            if isinstance(ov_desc, str) and ov_desc.strip():
                desc = ov_desc.strip()
            ov_params = override.get("params")
            props = params.get("properties") if isinstance(params, dict) else None
            if isinstance(ov_params, dict) and isinstance(props, dict):
                for pname, pdesc in ov_params.items():
                    if pname in props and isinstance(props[pname], dict) and isinstance(pdesc, str) and pdesc.strip():
                        props[pname]["description"] = pdesc.strip()
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": desc,
                "parameters": params,
            },
        }


class ToolBroker:
    """统一工具注册中心与执行代理。"""

    def __init__(self, *, prompts: PromptManager | None = None) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._aliases: dict[str, str] = {}
        self._compat_handlers: dict[str, ToolHandler] = {}
        self._prompts: PromptManager | None = prompts

    def set_prompt_manager(self, prompts: PromptManager | None) -> None:
        """绑定 PromptManager 以实时加载当前提示词包的 `tools/overrides.toml` 描述覆写。"""
        self._prompts = prompts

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

    def get_openai_tools(
        self,
        ctx: ToolExecutionContext,
        *,
        pack: str | None = None,
        draft_overrides: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """返回当前 Session 可见的工具清单（常驻 Core Tools + 已加载 Skill 激活的动态 Tools，自动合并描述覆写）。"""
        overrides = (
            self._prompts.load_tool_overrides(pack=pack, draft_overrides=draft_overrides)
            if self._prompts is not None
            else {}
        )
        visible: list[dict[str, Any]] = []
        for spec in self._tools.values():
            if spec.core or spec.name in ctx.active_dynamic_tools:
                visible.append(spec.to_openai_schema(overrides.get(spec.name)))
        return visible

    def describe_tools(
        self,
        *,
        skills: SkillManager | None = None,
        pack: str | None = None,
        draft_overrides: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """向 Prompt Studio 暴露全部已注册工具的默认/生效描述、覆写状态、所属 Skill 与 Token 统计。"""
        overrides = (
            self._prompts.load_tool_overrides(pack=pack, draft_overrides=draft_overrides)
            if self._prompts is not None
            else {}
        )
        tool_to_skills: dict[str, list[str]] = {}
        if skills is not None:
            for sk in skills.list_skills():
                for tn in sk.tools:
                    tool_to_skills.setdefault(tn, []).append(sk.name)

        tools_out: list[dict[str, Any]] = []
        core_schemas: list[dict[str, Any]] = []
        all_schemas: list[dict[str, Any]] = []

        for spec in self._tools.values():
            ov = overrides.get(spec.name) or {}
            schema = spec.to_openai_schema(ov)
            schema_json = json.dumps(schema, ensure_ascii=False)
            if spec.core:
                core_schemas.append(schema)
            all_schemas.append(schema)

            props = spec.parameters.get("properties") if isinstance(spec.parameters, dict) else {}
            required_set = set(spec.parameters.get("required") or []) if isinstance(spec.parameters, dict) else set()
            ov_params = ov.get("params") if isinstance(ov.get("params"), dict) else {}
            params_info: list[dict[str, Any]] = []
            if isinstance(props, dict):
                for pname, pdef in props.items():
                    if not isinstance(pdef, dict):
                        continue
                    def_desc = str(pdef.get("description") or "")
                    ov_pdesc = str(ov_params.get(pname) or "").strip()
                    params_info.append(
                        {
                            "name": pname,
                            "type": str(pdef.get("type") or "any"),
                            "required": pname in required_set,
                            "enum": list(pdef.get("enum") or []),
                            "default_description": def_desc,
                            "override_description": ov_pdesc,
                            "effective_description": ov_pdesc or def_desc,
                            "is_overridden": bool(ov_pdesc),
                        }
                    )

            ov_desc = str(ov.get("description") or "").strip()
            tools_out.append(
                {
                    "name": spec.name,
                    "core": spec.core,
                    "unlocked_by_skills": tool_to_skills.get(spec.name, []),
                    "default_description": spec.description,
                    "override_description": ov_desc,
                    "effective_description": ov_desc or spec.description,
                    "is_overridden": bool(ov_desc or any(p["is_overridden"] for p in params_info)),
                    "override_source_pack": ov.get("source_pack") if ov else None,
                    "params": params_info,
                    "schema": schema,
                    "schema_chars": len(schema_json),
                    "schema_est_tokens": estimate_tokens(schema_json),
                }
            )

        core_json = json.dumps(core_schemas, ensure_ascii=False)
        all_json = json.dumps(all_schemas, ensure_ascii=False)
        return {
            "core_count": len(core_schemas),
            "ondemand_count": len(all_schemas) - len(core_schemas),
            "core_schema_chars": len(core_json),
            "core_schema_est_tokens": estimate_tokens(core_json),
            "all_schema_chars": len(all_json),
            "all_schema_est_tokens": estimate_tokens(all_json),
            "tools": tools_out,
        }

    async def execute(
        self, name: str, arguments: dict[str, Any], ctx: ToolExecutionContext
    ) -> str:
        """统一执行入口，内置异常兜底避免单个工具失败炸毁整个 Session。"""
        resolved_name = self._aliases.get(name, name)
        spec = self._tools.get(resolved_name)
        handler = self._compat_handlers.get(resolved_name) if spec is None else spec.handler
        if handler is None:
            return f"没有找到名为 '{name}' 的动作/工具。"
        if spec is not None and not spec.core and resolved_name not in ctx.active_dynamic_tools:
            return f"工具 '{name}' 尚未启用，请先通过 load_skill 加载对应的技能。"
        observations: list[Callable[[], None]] = []
        token = _tool_observations.set((ctx, observations))
        try:
            result = await handler(arguments or {}, ctx)
            if ctx.defer_observations:
                ctx._pending_observations.extend(observations)
            else:
                for commit in observations:
                    commit()
            return result
        except Exception as exc:
            logger.exception("执行工具 %s 时发生异常", name)
            return f"执行 '{name}' 时出了点小状况：{exc}"
        finally:
            _tool_observations.reset(token)
