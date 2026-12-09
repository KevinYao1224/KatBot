"""渐进式 Skill 加载工具与兼容注册入口。

状态类工具（长期记忆、计划栈、人物印象与改名）已统一收敛到 `katbot/state/tools.py`，
由 `BotState.register_tools(broker)` 直接暴露；本模块仅负责 `load_skill` 注册及向后兼容入口。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..skills.manager import SkillManager
from ..state.tools import register_state_tools
from .registry import ToolBroker, ToolExecutionContext, ToolSpec

if TYPE_CHECKING:
    from ..state.manager import BotState


def register_skill_tool(broker: ToolBroker, *, skills: SkillManager) -> None:
    """向 ToolBroker 注册按需加载 Skill 的 `load_skill` 核心工具。"""

    async def handle_load_skill(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        skill_name = str(args.get("skill_name") or "").strip()
        skill = skills.get(skill_name)
        if skill is None:
            avail = ", ".join(s.name for s in skills.list_skills()) or "(暂无)"
            return f"没找到名为 '{skill_name}' 的技能。可用技能：{avail}"

        activated: list[str] = []
        for tool_name in skill.tools:
            if broker.has_tool(tool_name):
                ctx.active_dynamic_tools.add(tool_name)
                activated.append(tool_name)

        extra = f"\n\n[本轮已为你解锁专属工具：{', '.join(activated)}]" if activated else ""
        return f"=== 技能【{skill.name}】说明 ===\n{skill.instructions}{extra}"

    broker.register(
        ToolSpec(
            name="load_skill",
            description="加载Skill说明并解锁其工具。",
            parameters={
                "type": "object",
                "properties": {
                    "skill_name": {"type": "string"},
                    "memo": {"type": "string"},
                    "think_next": {"type": "boolean"},
                },
                "required": ["skill_name"],
            },
            handler=handle_load_skill,
            core=True,
        )
    )


def register_memory_and_skill_tools(
    broker: ToolBroker,
    *,
    state: BotState,
    skills: SkillManager,
) -> None:
    """统一注册状态类工具（经由 BotState）与 `load_skill` 工具。"""
    register_state_tools(broker, state)
    register_skill_tool(broker, skills=skills)
