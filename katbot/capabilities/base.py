"""源码级可扩展基类（Capability）。

设计哲学：不建重型插件规范、不搞复杂打包/热加载协议。
需要扩展新能力（如搜网页、收发表情包、群内小游戏、定时爬取等）时，
只需继承 Capability 并实现关心的 1~4 个方法，在 KatBotApp 中传入列表即可接入。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..skills.manager import Skill
from ..store.models import Message
from ..tools.registry import ToolSpec

if TYPE_CHECKING:
    from ..app import KatBotApp


class Capability:
    """极简源码级能力扩展基类。"""

    name: str = "unnamed_capability"

    def tools(self, app: KatBotApp) -> list[ToolSpec]:
        """返回需要向 ToolBroker 注册的工具列表（可设 core=False 配合 Skill 按需挂载）。"""
        return []

    def skills(self, app: KatBotApp) -> list[Skill]:
        """可选：随该能力一并注册的 Skill 描述。"""
        return []

    async def on_message(self, msg: Message, app: KatBotApp) -> None:
        """可选：每条原始消息入库后的轻量旁路钩子（不可阻塞）。"""

    async def build_wake_blocks(self, app: KatBotApp) -> list[str]:
        """可选：在 Agent Session 醒来开头追加一小段当前状态片段。"""
        return []

    async def on_rest_tick(self, app: KatBotApp) -> None:
        """可选：休息期低频维护回调（适合后台清理、采集、巡检等）。"""
