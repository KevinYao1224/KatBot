"""提示词五层分类目录、逻辑入口注册表、模板变量元信息与 Token 粗估工具。

服务于：
1. PromptManager 的静态校验与引用图分析（识别孤立文件、未知变量、各层归属）；
2. WebUI 提示词工坊（Prompt Studio）的分组目录树、变量提示卡与 Token 占比统计。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class LayerMeta:
    id: str
    label: str
    order: int
    description: str
    color: str


@dataclass(frozen=True, slots=True)
class PromptEntryMeta:
    key: str
    label: str
    layer: str
    role: str  # "main_system" | "main_user" | "main_runtime" | "subagent" | "tool_config"
    description: str
    allowed_vars: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TemplateVarMeta:
    name: str
    label: str
    source: str
    description: str
    example: str = ""


# 五层正交架构 + 顶层入口 + Subagents
PROMPT_LAYERS: tuple[LayerMeta, ...] = (
    LayerMeta(
        id="root",
        label="顶层入口",
        order=0,
        description="主模型 System Prompt 总装配入口（保持静态以命中 KV Cache）",
        color="blue",
    ),
    LayerMeta(
        id="persona",
        label="1. 人设性格",
        order=1,
        description="身份底色、说话手感、口吻与人际态度（零工程/工具术语）",
        color="purple",
    ),
    LayerMeta(
        id="harness",
        label="2. 框架 Harness",
        order=2,
        description="对 KatBot 运行时机制、社交节律、醒来行动与收尾提醒的理解与响应",
        color="amber",
    ),
    LayerMeta(
        id="tools",
        label="3. 工具与技能",
        order=3,
        description="各 Tool Schema 自然语言描述覆写（tools/overrides.toml），与 skills/*.md 协同精校",
        color="green",
    ),
    LayerMeta(
        id="state",
        label="4. 身心状态",
        order=4,
        description="时间、节律、精力电量、心情与唤醒事实的拟人化表达模板",
        color="blue",
    ),
    LayerMeta(
        id="context",
        label="5. 记忆与上下文",
        order=5,
        description="Wake User 观测包布局、记忆池与聊天预览的拼装框架",
        color="muted",
    ),
    LayerMeta(
        id="subagents",
        label="6. Subagents",
        order=6,
        description="独立子代理（速览、夜间全局整理、实时抽取/去重）的系统提示词",
        color="red",
    ),
    LayerMeta(
        id="other",
        label="其他自定义",
        order=7,
        description="扩展包中自定义新增的其他提示词片段",
        color="muted",
    ),
)

LAYER_MAP: dict[str, LayerMeta] = {layer.id: layer for layer in PROMPT_LAYERS}


PROMPT_ENTRIES: tuple[PromptEntryMeta, ...] = (
    PromptEntryMeta(
        key="system",
        label="主模型 System Prompt",
        layer="root",
        role="main_system",
        description="主思考模型每轮会话的静态系统提示词，由 persona / harness / tools 组合而成",
        allowed_vars=("bot_name", "admins_list", "admins_section", "persona_prompt"),
    ),
    PromptEntryMeta(
        key="wake_observation",
        label="Wake 初始观测包",
        layer="context",
        role="main_user",
        description="每次唤醒时发给主模型的第一条 User 消息，整合身心状态、记忆、红点、预览与行动参考",
        allowed_vars=(
            "bot_name",
            "state_block",
            "time_str",
            "rhythm_state",
            "wake_reason",
            "wake_fact",
            "handoff_section",
            "plans_section",
            "serendipity_section",
            "extra_blocks_section",
            "unread_section",
            "preview_section",
            "skills_section",
            "wake_guidance",
        ),
    ),
    PromptEntryMeta(
        key="state_psyche",
        label="当前身心状态块",
        layer="state",
        role="main_user",
        description="渲染时间、节律、精力电量、心情与唤醒原因的自然语言状态块（注入 {{state_block}}）",
        allowed_vars=(
            "bot_name",
            "time_str",
            "rhythm_mode",
            "rhythm_short",
            "rhythm_label",
            "energy_pct",
            "battery_pct",
            "energy_tier",
            "energy_tier_desc",
            "energy_label",
            "subjective_feel",
            "window_5h_pct",
            "month_health_pct",
            "mood_score",
            "mood_label",
            "wake_reason",
            "wake_fact",
            "per_chat_cap",
            "total_cap",
            "max_steps",
        ),
    ),
    PromptEntryMeta(
        key="wake_active",
        label="活跃期醒来指引",
        layer="harness",
        role="main_user",
        description="ACTIVE 节律下注入 {{wake_guidance}} 的行动与配额参考",
        allowed_vars=("is_direct", "is_private", "per_chat_cap", "total_cap", "quota_desc", "max_steps", "wake_reason"),
    ),
    PromptEntryMeta(
        key="wake_resting",
        label="休息期醒来指引",
        layer="harness",
        role="main_user",
        description="RESTING 节律下注入 {{wake_guidance}} 的行动与配额参考",
        allowed_vars=("is_direct", "is_private", "per_chat_cap", "total_cap", "quota_desc", "max_steps", "wake_reason"),
    ),
    PromptEntryMeta(
        key="wake_sleeping",
        label="深夜休眠醒来指引",
        layer="harness",
        role="main_user",
        description="SLEEPING 节律下注入 {{wake_guidance}} 的行动与配额参考",
        allowed_vars=("is_direct", "is_private", "per_chat_cap", "total_cap", "quota_desc", "max_steps", "wake_reason"),
    ),
    PromptEntryMeta(
        key="midterm_empty",
        label="中期记忆池空态提示",
        layer="context",
        role="main_user",
        description="中期记忆池为空时渲染到 {{plans_section}} 的提示文案",
        allowed_vars=("max_items", "max_total_chars"),
    ),
    PromptEntryMeta(
        key="soft_limit_hint",
        label="步数/时长软上限提醒",
        layer="harness",
        role="main_runtime",
        description="Session 达到 80% 预算时附在工具结果后的温和收尾提醒",
        allowed_vars=("bot_name",),
    ),
    PromptEntryMeta(
        key="no_tool_reminder",
        label="纯内心输出提醒",
        layer="harness",
        role="main_runtime",
        description="模型仅输出文字未调用任何工具时反馈的内部提醒",
        allowed_vars=("bot_name",),
    ),
    PromptEntryMeta(
        key="skim_subagent",
        label="Subagent · 聊天记录速览",
        layer="subagents",
        role="subagent",
        description="read_chat(action='skim') / 合并转发速览调用的独立子代理系统提示词",
        allowed_vars=("bot_name",),
    ),
    PromptEntryMeta(
        key="sleep_consolidate",
        label="Subagent · 夜间睡眠全局整理",
        layer="subagents",
        role="subagent",
        description="夜间 SLEEPING 每日一次全局记忆去重合并与主观人物画像融合的系统提示词",
        allowed_vars=("bot_name", "admins_list", "admins_section"),
    ),
    PromptEntryMeta(
        key="memory_consolidate",
        label="Subagent · 实时记忆抽取（阶段一）",
        layer="subagents",
        role="subagent",
        description="realtime 巩固模式下抽取候选原子事实与人物更新的系统提示词",
        allowed_vars=("bot_name",),
    ),
    PromptEntryMeta(
        key="memory_dedup",
        label="Subagent · 实时记忆去重（阶段二）",
        layer="subagents",
        role="subagent",
        description="realtime 两阶段 Mem0 中将候选事实与 Top-3 旧记忆比对决策的系统提示词",
        allowed_vars=("bot_name",),
    ),
)

ENTRY_MAP: dict[str, PromptEntryMeta] = {e.key: e for e in PROMPT_ENTRIES}


TEMPLATE_VARS: dict[str, TemplateVarMeta] = {
    "bot_name": TemplateVarMeta("bot_name", "机器人昵称", "config.bot.name", "当前配置的机器人称呼", "Kat"),
    "admins_list": TemplateVarMeta("admins_list", "开发者名单行", "config.bot.format_admins_list()", "仅名单条目（不含额外指令文案）", "- kyee (开发者)（QQ: 10001）"),
    "admins_section": TemplateVarMeta("admins_section", "开发者说明块", "config.bot.format_admins_section()", "带默认标题与说明的管理员段落", "【你的开发者与维护者】..."),
    "persona_prompt": TemplateVarMeta("persona_prompt", "配置兜底人设", "config.bot.persona_prompt", "config.toml 中的旧版纯文本人设字段", ""),
    "state_block": TemplateVarMeta("state_block", "身心状态渲染块", "state/psyche_block.md", "由 state_psyche 模板渲染出的完整状态段落", "【此刻状态】..."),
    "time_str": TemplateVarMeta("time_str", "当前本地时间", "WakeContextBuilder", "格式化的本地日期时间与星期", "2026-12-10 17:30 (周四)"),
    "rhythm_state": TemplateVarMeta("rhythm_state", "综合节律状态行", "PsycheSnapshot.combined_label", "节律+精力+心情的旧版单行汇总", "休息期 | 精力：82% | 心情：62/100"),
    "rhythm_mode": TemplateVarMeta("rhythm_mode", "节律枚举值", "SessionPolicy.mode", "active / resting / sleeping", "resting"),
    "rhythm_short": TemplateVarMeta("rhythm_short", "节律简称", "WakeContextBuilder", "去括号工程说明的简短中文节律名", "休息期"),
    "rhythm_label": TemplateVarMeta("rhythm_label", "节律完整名", "RhythmEngine.state_label()", "含说明括号的完整中文节律描述", "休息期（偶尔瞥一眼手机）"),
    "energy_pct": TemplateVarMeta("energy_pct", "综合精力%", "EnergySnapshot.energy_pct", "当前综合精力百分比（整数）", "82"),
    "battery_pct": TemplateVarMeta("battery_pct", "社交电量%", "EnergySnapshot.battery_pct", "当前拟人社交电量百分比（整数）", "85"),
    "energy_tier": TemplateVarMeta("energy_tier", "精力档位", "EnergySnapshot.tier", "abundant / normal / tired / critical", "abundant"),
    "energy_tier_desc": TemplateVarMeta("energy_tier_desc", "精力状态词", "EnergySnapshot", "精力档位对应的简短口语描述", "精力充沛"),
    "energy_label": TemplateVarMeta("energy_label", "完整精力标签", "EnergySnapshot.state_label", "当前状态体感或兼容摘要", "正在群里聊在兴头上"),
    "subjective_feel": TemplateVarMeta("subjective_feel", "拟人主观体感", "RhythmPlanSnapshot.subjective_feel", "由节律规划器生成的自然口语体感（不暴露 Token 会计数字）", "刚闲下来打开手机精神正好，打算在群里多泡一会儿（约 18 分钟）"),
    "window_5h_pct": TemplateVarMeta("window_5h_pct", "5h 窗口剩余%", "EnergySnapshot.window_5h_pct", "5 小时弹性保险丝剩余百分比", "91"),
    "month_health_pct": TemplateVarMeta("month_health_pct", "月预算健康度%", "EnergySnapshot.month_health", "月度预算进度健康度百分比", "100"),
    "mood_score": TemplateVarMeta("mood_score", "心情分", "MoodSnapshot.score", "0~100 连续心情分值", "62"),
    "mood_label": TemplateVarMeta("mood_label", "心情词", "MoodSnapshot.label", "心情分对应的中文标签（兴高采烈/开心/平静/有点无聊/没兴致）", "平静"),
    "wake_reason": TemplateVarMeta("wake_reason", "唤醒原因完整文本", "SessionPolicy.wake_reason_text", "唤醒事实（兼容旧模板）", "休息期上线刷群"),
    "wake_fact": TemplateVarMeta("wake_fact", "唤醒触发事实", "SessionPolicy.wake_fact", "纯粹描述为何醒来的事实短句（不含工具指令）", "有人在群里直接 @ 了你"),
    "wake_guidance": TemplateVarMeta("wake_guidance", "本轮行动参考", "harness/wake_{mode}.md", "按当前节律渲染的行动指引区块", "【本轮行动参考 · 休息期】..."),
    "is_direct": TemplateVarMeta("is_direct", "是否直接呼叫", "SessionPolicy", "群 @ / 管理员 / 特别私聊 / 计划到点时为真", "true"),
    "is_private": TemplateVarMeta("is_private", "是否私聊触发", "SessionPolicy.is_private_wake", "本次唤醒来自私聊时为真", "false"),
    "per_chat_cap": TemplateVarMeta("per_chat_cap", "单群发信上限", "SessionPolicy.per_chat_max_messages", "本轮单个会话最多发送文字消息条数", "4"),
    "total_cap": TemplateVarMeta("total_cap", "跨群总发信上限", "SessionPolicy.total_max_messages", "本轮跨群总计最多发送文字消息条数", "6"),
    "quota_desc": TemplateVarMeta("quota_desc", "配额简述", "SessionPolicy", "格式化后的单群/跨群配额描述", "单群 ≤ 4 条 / 跨群 ≤ 6 条"),
    "max_steps": TemplateVarMeta("max_steps", "最大步数上限", "SessionPolicy.max_steps", "本轮 Agent Loop 最大工具步数", "8"),
    "max_items": TemplateVarMeta("max_items", "中期池条数上限", "MemoryConfig.board_max_items", "中期记忆池最大容纳条数", "8"),
    "max_total_chars": TemplateVarMeta("max_total_chars", "中期池总字数上限", "MemoryConfig.board_max_total_chars", "中期记忆池最大总字符数", "320"),
    "handoff_section": TemplateVarMeta("handoff_section", "短期交接区块", "ShortTermStateManager", "上次唤醒行为、交接备忘与原话尾巴", "【短期记忆交接】..."),
    "plans_section": TemplateVarMeta("plans_section", "中期记忆池区块", "PlanStateManager", "当前衰减排序后的中期记忆池列表（或空态提示）", "【中期记忆池】..."),
    "serendipity_section": TemplateVarMeta("serendipity_section", "相关印象与联想区块", "LongTermMemoryState", "在场人物标签记忆 + 预检索长期记忆 + 随机联想", "【脑海里顺带浮现的相关印象】..."),
    "extra_blocks_section": TemplateVarMeta("extra_blocks_section", "特殊动态与扩展块", "DeveloperConsole / Capabilities", "开发者投喂、控制台消息及源码扩展注入块", ""),
    "unread_section": TemplateVarMeta("unread_section", "QQ 未读红点栏", "WakeContextBuilder", "按注意力优先级排列的未读会话列表与扫视摘要", "【QQ 消息列表红点】..."),
    "preview_section": TemplateVarMeta("preview_section", "多群自动预览区块", "WakeContextBuilder", "已展开的 1~3 个群最新原话与眼熟发言人印象", "【醒来自动预览】..."),
    "skills_section": TemplateVarMeta("skills_section", "技能目录索引", "SkillManager.format_index()", "极简一行技能索引（供按需 load_skill）", "【可按需启用的技能目录】..."),
}


def classify_prompt_path(rel_path: str) -> str:
    """按五层正交目录约定归类包内相对路径。"""
    cleaned = (rel_path or "").strip().replace("\\", "/").lstrip("/")
    if "/" not in cleaned:
        return "root"
    top = cleaned.split("/", 1)[0].lower()
    if top in LAYER_MAP:
        return top
    return "other"


def estimate_tokens(text: str) -> int:
    """轻量零依赖 Token 估算（CJK 约 1.5 字/Token，ASCII 约 4 字符/Token，用于工坊占比观测）。"""
    if not text:
        return 0
    cjk = 0
    other = 0
    for ch in text:
        code = ord(ch)
        if (
            0x4E00 <= code <= 0x9FFF
            or 0x3400 <= code <= 0x4DBF
            or 0x3000 <= code <= 0x303F
            or 0xFF00 <= code <= 0xFFEF
        ):
            cjk += 1
        else:
            other += 1
    est = (cjk / 1.5) + (other / 4.0)
    return max(1, int(round(est)))


def serialize_layers_meta() -> list[dict[str, Any]]:
    return [
        {
            "id": l.id,
            "label": l.label,
            "order": l.order,
            "description": l.description,
            "color": l.color,
        }
        for l in PROMPT_LAYERS
    ]


def serialize_entries_meta() -> list[dict[str, Any]]:
    return [
        {
            "key": e.key,
            "label": e.label,
            "layer": e.layer,
            "role": e.role,
            "description": e.description,
            "allowed_vars": list(e.allowed_vars),
        }
        for e in PROMPT_ENTRIES
    ]


def serialize_var_meta(name: str) -> dict[str, Any]:
    meta = TEMPLATE_VARS.get(name)
    if meta is None:
        return {
            "name": name,
            "known": False,
            "label": name,
            "source": "自定义/未知变量",
            "description": "未在标准注入变量表中登记的变量（渲染时若未提供将保留原样）",
            "example": "",
        }
    return {
        "name": meta.name,
        "known": True,
        "label": meta.label,
        "source": meta.source,
        "description": meta.description,
        "example": meta.example,
    }
