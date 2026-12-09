"""自我认知能力扩展：允许机器人在加载 `self_architecture` Skill 后按需读取项目总览文档。

设计意图：
- 仅开放只读白名单（README.md / docs/ARCHITECTURE.md），绝不暴露 config.toml / models.toml 等敏感文件；
- 工具默认 core=False（平时不占常驻工具槽），仅在模型加载 `self_architecture` Skill 后动态解锁；
- 让机器人对自身机制的认知始终与最新仓库文档同步，避免自相矛盾或编造能力。
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..tools.registry import ToolExecutionContext, ToolSpec
from .base import Capability

if TYPE_CHECKING:
    from ..app import KatBotApp


class SelfOverviewCapability(Capability):
    """按需读取当前 KatBot 项目总览文档的只读自省能力。"""

    name = "self_overview"

    def __init__(self, project_root: Path | None = None, max_chars: int = 3500) -> None:
        self._project_root = (
            project_root.resolve()
            if project_root is not None
            else Path(__file__).resolve().parent.parent.parent
        )
        self._max_chars = max_chars

    def tools(self, app: KatBotApp) -> list[ToolSpec]:
        doc_map = {
            "readme": self._project_root / "README.md",
            "architecture": self._project_root / "docs" / "ARCHITECTURE.md",
            "prompts": self._project_root / "prompts" / "README.md",
        }

        async def handle_read_project_overview(
            args: dict[str, Any], _ctx: ToolExecutionContext
        ) -> str:
            doc_key = str(args.get("doc") or "readme").strip().lower()
            target = doc_map.get(doc_key)
            if target is None:
                return f"仅支持查阅以下总览文档：{', '.join(doc_map.keys())}"
            if not target.is_file():
                return f"当前环境中没有找到 {target.name} 文档。"
            text = target.read_text(encoding="utf-8").strip()
            if len(text) > self._max_chars:
                text = text[: self._max_chars].rstrip() + "\n\n...（后文已截断，请用自己的口语简短转述要点，勿大段复制）"
            return f"=== 项目总览 ({target.name}) ===\n{text}"

        return [
            ToolSpec(
                name="read_project_overview",
                description=(
                    "只读查阅当前 KatBot 项目的总览文档（readme / architecture / prompts），"
                    "用于在群友问及自身原理或需要核对能力边界时获取准确事实。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "doc": {
                            "type": "string",
                            "enum": ["readme", "architecture", "prompts"],
                            "description": "要查阅的总览文档：readme=项目简介, architecture=完整架构设计, prompts=提示词包机制",
                        }
                    },
                },
                handler=handle_read_project_overview,
                core=False,  # 仅在 load_skill("self_architecture") 后按需解锁
            )
        ]
