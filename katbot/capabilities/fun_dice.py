"""示例源码扩展：轻量娱乐抽签 / 抛硬币 / 掷骰子能力。

演示如何用不到 50 行代码独立扩展一个按需挂载工具（core=False），
平时不占用主模型常驻工具槽，仅在模型加载 `casual_games` Skill 后解锁。
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

from ..tools.registry import ToolExecutionContext, ToolSpec
from .base import Capability

if TYPE_CHECKING:
    from ..app import KatBotApp


class FunDiceCapability(Capability):
    """娱乐随机小工具：帮群友抛硬币、摇骰子或从几个选项里随便挑一个。"""

    name = "fun_dice"

    def tools(self, app: KatBotApp) -> list[ToolSpec]:
        async def handle_roll_or_pick(args: dict[str, Any], _ctx: ToolExecutionContext) -> str:
            mode = str(args.get("mode") or "coin").strip().lower()
            if mode == "coin":
                return f"硬币抛出来了：{random.choice(['正面', '反面'])}"
            if mode == "dice":
                sides = max(2, min(100, int(args.get("sides") or 6)))
                return f"掷了一个 {sides} 面骰子，点数是：{random.randint(1, sides)}"
            if mode == "pick":
                options = [str(x).strip() for x in (args.get("options") or []) if str(x).strip()]
                if not options:
                    return "请提供至少一个选项列表 options。"
                return f"随手帮你挑了一个：{random.choice(options)}"
            return "未知 mode，支持 coin / dice / pick。"

        return [
            ToolSpec(
                name="roll_or_pick",
                description="娱乐小工具：抛硬币(coin)、掷骰子(dice)或从备选项里随机挑一个(pick)。",
                parameters={
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["coin", "dice", "pick"]},
                        "sides": {"type": "integer", "description": "mode=dice 时的骰子面数"},
                        "options": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "mode=pick 时的备选列表",
                        },
                    },
                    "required": ["mode"],
                },
                handler=handle_roll_or_pick,
                core=False,  # 按需挂载：加载 casual_games Skill 后才对当前 Session 可见
            )
        ]
