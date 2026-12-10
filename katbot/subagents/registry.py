"""Subagent 统一注册中心（SubagentRegistry）。

将散落在聊天工具与记忆管理器中的独立子代理（速览、夜间全局整理、实时记忆抽取/去重）
收敛为单一结构化注册表，统一声明：
- 模型角色（`llm_role`: skim / memory）与默认采样参数；
- 对应的 PromptManager 提示词入口键与默认路径；
- 系统变量契约、User 输入结构说明与输出格式契约；
- 当前配置下是否处于启用态（如 sleep_nightly vs realtime）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..llm.thinking import resolve_subtask_thinking

if TYPE_CHECKING:
    from ..config import KatBotConfig
    from ..prompts.manager import PromptManager


@dataclass(frozen=True, slots=True)
class SubagentSpec:
    """单个独立 Subagent 的结构化元数据声明。"""

    id: str
    name: str
    description: str
    llm_role: str  # "skim" | "memory"
    prompt_key: str  # PromptManager 逻辑入口键
    default_temperature: float
    default_max_tokens: int
    trigger_desc: str
    user_payload_desc: str
    output_format: str  # "text" | "json"
    output_schema_hint: str
    input_variables: tuple[str, ...] = field(default_factory=tuple)


BUILTIN_SUBAGENTS: tuple[SubagentSpec, ...] = (
    SubagentSpec(
        id="skim_chat",
        name="聊天记录速览 (Skim)",
        description="当中景积压未读或合并转发过长时，替主模型快速扫一遍聊天片段并返回 2–4 句自然口语印象（带缓存）。",
        llm_role="skim",
        prompt_key="skim_subagent",
        default_temperature=0.4,
        default_max_tokens=300,
        trigger_desc="主模型调用 read_chat(action='skim') 或 inspect_ref(mode='skim') 时按需触发",
        user_payload_desc="目标群名、消息条数及格式化后的中景历史原文 / 合并转发前 80 条",
        output_format="text",
        output_schema_hint="2–4 句口语化纯文本模糊印象（非列表、非会议纪要）",
        input_variables=("bot_name",),
    ),
    SubagentSpec(
        id="sleep_consolidate",
        name="夜间睡眠全局整理 (Sleep Replay)",
        description="每天进入 SLEEPING 休眠期后最多运行 1 次：结合人格底色、中期池、今日新旧长期记忆、活跃人物档案与今日观察片段，全局去重合并并增量融合主观人物印象。",
        llm_role="memory",
        prompt_key="sleep_consolidate",
        default_temperature=0.25,
        default_max_tokens=1200,
        trigger_desc="consolidation_schedule = 'sleep_nightly' 时夜间自动触发，或通过调试台/CLI 手动触发",
        user_payload_desc="今日交接备忘汇总 + 当前中期记忆池 + 今日新增与关联旧长期记忆 + 活跃群友档案 + 今日观察片段精选",
        output_format="json",
        output_schema_hint='{"operations": [ADD|UPDATE|INVALIDATE], "profile_updates": [{user_id, nickname, impression, affinity_delta}]}',
        input_variables=("bot_name", "admins_list", "admins_section"),
    ),
    SubagentSpec(
        id="memory_extract",
        name="实时记忆抽取 · 阶段一 (Mem0 Extract)",
        description="realtime 巩固模式下每次 Session 结束后运行：从本轮亲眼看过的聊天片段中抽取原子长期事实候选与人物档案更新。",
        llm_role="memory",
        prompt_key="memory_consolidate",
        default_temperature=0.2,
        default_max_tokens=800,
        trigger_desc="consolidation_schedule = 'realtime' 时在 SessionClosedEvent 后异步触发",
        user_payload_desc="本轮交接备忘 + 发言人已有印象档案 +（单阶段时附相关旧记忆）+ 本轮亲眼看过的聊天片段",
        output_format="json",
        output_schema_hint='{"candidates": [...], "profile_updates": [...]}',
        input_variables=("bot_name",),
    ),
    SubagentSpec(
        id="memory_dedup",
        name="实时记忆去重 · 阶段二 (Mem0 Dedup)",
        description="realtime 两阶段巩固模式下当候选事实命中已有旧记忆 Top-3 时触发：逐条裁决 ADD / UPDATE / INVALIDATE / SKIP，避免重复长期记忆。",
        llm_role="memory",
        prompt_key="memory_dedup",
        default_temperature=0.1,
        default_max_tokens=800,
        trigger_desc="consolidation_schedule = 'realtime' 且 consolidation_two_stage = true 且候选命中旧记忆时触发",
        user_payload_desc="逐条列出候选新事实 JSON 与混合检索命中的 Top-3 已有旧记忆",
        output_format="json",
        output_schema_hint='{"operations": [ADD|UPDATE|INVALIDATE|SKIP]}',
        input_variables=("bot_name",),
    ),
)


class SubagentRegistry:
    """统一管理内置与扩展 Subagent 声明。"""

    def __init__(self, specs: tuple[SubagentSpec, ...] = BUILTIN_SUBAGENTS) -> None:
        self._specs: dict[str, SubagentSpec] = {s.id: s for s in specs}

    def register(self, spec: SubagentSpec) -> None:
        self._specs[spec.id] = spec

    def get(self, subagent_id: str) -> SubagentSpec | None:
        return self._specs.get((subagent_id or "").strip())

    def list_specs(self) -> list[SubagentSpec]:
        return list(self._specs.values())

    def is_enabled(self, spec: SubagentSpec, cfg: KatBotConfig) -> tuple[bool, str]:
        """判定某 Subagent 在当前配置下是否处于活跃启用态及原因说明。"""
        if spec.id == "skim_chat":
            return True, "按需启用（视精力档位门控）"
        if not cfg.memory.enable_background_consolidation:
            return False, "memory.enable_background_consolidation = false"
        sched = str(getattr(cfg.memory, "consolidation_schedule", "sleep_nightly") or "sleep_nightly").strip().lower()
        if sched == "off":
            return False, "memory.consolidation_schedule = 'off'"
        if spec.id == "sleep_consolidate":
            if sched == "sleep_nightly":
                return True, "当前默认夜间巩固模式 (sleep_nightly)"
            return False, f"当前模式为 {sched}（仍可手动触发）"
        if spec.id == "memory_extract":
            if sched == "realtime":
                return True, "当前处于 realtime 实时巩固模式"
            return False, f"当前模式为 {sched}（仅 realtime 模式自动运行）"
        if spec.id == "memory_dedup":
            if sched == "realtime" and bool(cfg.memory.consolidation_two_stage):
                return True, "realtime + two_stage 已开启"
            if sched != "realtime":
                return False, f"当前模式为 {sched}（仅 realtime 两阶段模式运行）"
            return False, "memory.consolidation_two_stage = false"
        return True, "已启用"

    def serialize_all(
        self,
        *,
        cfg: KatBotConfig,
        prompts: PromptManager,
        pack: str | None = None,
    ) -> list[dict[str, Any]]:
        """序列化全部 Subagent 清单（含模型路由、生效提示词路径与启用态），供 Prompt Studio 展示。"""
        out: list[dict[str, Any]] = []
        for spec in self._specs.values():
            route = cfg.llm.route(spec.llm_role)
            enabled, status_note = self.is_enabled(spec, cfg)
            rel_path = cfg.prompts.get_path(spec.prompt_key)
            resolved = prompts.get_entry_path(spec.prompt_key, pack=pack)
            resolved_pack = None
            resolved_rel = rel_path
            if resolved is not None:
                rp, rrel = prompts._rel_within_pack(resolved)
                if rp and rrel:
                    resolved_pack = rp
                    resolved_rel = rrel.as_posix()
            subtask_key = (
                "skim"
                if spec.id == "skim_chat"
                else ("sleep_consolidate" if spec.id == "sleep_consolidate" else "memory_consolidate")
            )
            th_level, _ = resolve_subtask_thinking(getattr(cfg, "thinking", None), subtask_key)
            out.append(
                {
                    "id": spec.id,
                    "name": spec.name,
                    "description": spec.description,
                    "llm_role": spec.llm_role,
                    "model": route.model,
                    "source": route.source,
                    "thinking_level": th_level,
                    "prompt_key": spec.prompt_key,
                    "prompt_path": rel_path,
                    "resolved_pack": resolved_pack,
                    "resolved_path": resolved_rel,
                    "default_temperature": spec.default_temperature,
                    "default_max_tokens": spec.default_max_tokens,
                    "trigger_desc": spec.trigger_desc,
                    "user_payload_desc": spec.user_payload_desc,
                    "output_format": spec.output_format,
                    "output_schema_hint": spec.output_schema_hint,
                    "input_variables": list(spec.input_variables),
                    "enabled": enabled,
                    "status_note": status_note,
                }
            )
        return out
