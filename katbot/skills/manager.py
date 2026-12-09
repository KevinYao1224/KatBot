"""渐进式披露（Progressive Disclosure）Skill 系统。

设计原则：
- Session 启动时只在 Wake Context 中暴露极短的一行目录索引（不浪费 Token，不污染日常闲聊风格）；
- 当机器人判断需要某项技能时，调用 `load_skill(name)` 才拉取详细说明，并同步激活该 Skill 绑定的按需工具；
- 支持从 `skills/*.md`（简单 Frontmatter）加载，也支持在源码中直接注册 Skill 对象。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class Skill:
    """单个技能定义。"""

    name: str
    description: str  # 一句话触发简介（放进 Wake 开头目录）
    instructions: str  # 完整使用指引（仅在 load_skill 后展示给模型）
    tools: list[str] = field(default_factory=list)  # 绑定激活的按需工具名列表


def _parse_markdown_skill(path: Path) -> Skill | None:
    """零第三方依赖解析带简化 YAML Frontmatter 的 Markdown Skill 文件。"""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return None

    meta: dict[str, str] = {}
    body = raw
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            header_text, body = parts[1], parts[2].strip()
            for line in header_text.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or ":" not in line:
                    continue
                k, v = line.split(":", 1)
                meta[k.strip().lower()] = v.strip().strip('"').strip("'")

    name = meta.get("name") or path.stem
    description = meta.get("description") or f"加载技能 {name}"
    tools_raw = meta.get("tools", "")
    tools = [t.strip() for t in tools_raw.strip("[]").split(",") if t.strip()]
    return Skill(name=name, description=description, instructions=body, tools=tools)


class SkillManager:
    """技能注册与检索管理器（隶属 Plane 1）。"""

    def __init__(self, skills_dir: Path | None = None) -> None:
        self._skills: dict[str, Skill] = {}
        if skills_dir is not None:
            self.load_from_dir(skills_dir)

    def register(self, skill: Skill) -> None:
        self._skills[skill.name] = skill

    def load_from_dir(self, skills_dir: Path) -> int:
        if not skills_dir.is_dir():
            return 0
        loaded = 0
        for md_file in sorted(skills_dir.glob("*.md")):
            skill = _parse_markdown_skill(md_file)
            if skill is not None:
                self.register(skill)
                loaded += 1
        return loaded

    _SKILL_ALIASES: dict[str, str] = {
        "person_naming": "person_profile",
    }

    def get(self, name: str) -> Skill | None:
        direct = self._skills.get(name)
        if direct is not None:
            return direct
        alias = self._SKILL_ALIASES.get(name)
        return self._skills.get(alias) if alias else None

    def list_skills(self) -> list[Skill]:
        return list(self._skills.values())

    def format_index(self) -> str:
        """生成极简一行目录，供 Wake 开头轻量注入。"""
        if not self._skills:
            return ""
        return "\n".join(f"- {s.name}: {s.description}" for s in self._skills.values())
