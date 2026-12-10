"""渐进式披露（Progressive Disclosure）Skill 系统。

设计原则：
- Session 启动时只在 Wake Context 中暴露极短的一行目录索引（不浪费 Token，不污染日常闲聊风格）；
- 当机器人判断需要某项技能时，调用 `load_skill(name)` 才拉取详细说明，并同步激活该 Skill 绑定的按需工具；
- 支持从 `skills/*.md`（简单 Frontmatter）加载、在线热编辑与热重载，也支持在源码中直接注册 Skill 对象。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..prompts.catalog import estimate_tokens

_SKILL_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,48}$")


@dataclass(slots=True)
class Skill:
    """单个技能定义。"""

    name: str
    description: str  # 一句话触发简介（放进 Wake 开头目录）
    instructions: str  # 完整使用指引（仅在 load_skill 后展示给模型）
    tools: list[str] = field(default_factory=list)  # 绑定激活的按需工具名列表
    source_path: Path | None = None  # 若来自磁盘 skills/*.md 则记录其路径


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
    return Skill(
        name=name,
        description=description,
        instructions=body,
        tools=tools,
        source_path=path.resolve(),
    )


class SkillManager:
    """技能注册、检索与磁盘热重载管理器（隶属 Plane 1）。"""

    def __init__(self, skills_dir: Path | None = None) -> None:
        self._skills_dir: Path | None = Path(skills_dir).resolve() if skills_dir is not None else None
        self._skills: dict[str, Skill] = {}
        self._code_skills: dict[str, Skill] = {}
        if self._skills_dir is not None:
            self.load_from_dir(self._skills_dir)

    @property
    def skills_dir(self) -> Path | None:
        return self._skills_dir

    def register(self, skill: Skill, *, from_file: bool = False) -> None:
        self._skills[skill.name] = skill
        if not from_file and skill.source_path is None:
            self._code_skills[skill.name] = skill

    def load_from_dir(self, skills_dir: Path) -> int:
        resolved = Path(skills_dir).resolve()
        self._skills_dir = resolved
        if not resolved.is_dir():
            return 0
        loaded = 0
        for md_file in sorted(resolved.glob("*.md")):
            skill = _parse_markdown_skill(md_file)
            if skill is not None:
                self.register(skill, from_file=True)
                loaded += 1
        return loaded

    def reload(self) -> int:
        """重新扫描 skills 目录并保留源码级注册的 Skill（供 WebUI 编辑后热生效）。"""
        self._skills = dict(self._code_skills)
        if self._skills_dir is None:
            return 0
        return self.load_from_dir(self._skills_dir)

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

    # ------------------------------------------------------------------
    # Prompt Studio 在线读写 skills/*.md 接口（严格路径防护 + 自动热重载）
    # ------------------------------------------------------------------

    def _safe_skill_file(self, name_or_file: str) -> Path:
        if self._skills_dir is None:
            raise ValueError("当前未配置 skills_dir，无法编辑磁盘技能文件")
        raw = (name_or_file or "").strip()
        if raw.lower().endswith(".md"):
            raw = raw[:-3]
        if not raw or not _SKILL_NAME_RE.match(raw):
            raise ValueError("技能文件名仅支持 1-48 位字母、数字、下划线或连字符")
        target = (self._skills_dir / f"{raw}.md").resolve()
        try:
            target.relative_to(self._skills_dir)
        except ValueError as exc:
            raise ValueError("路径越界") from exc
        return target

    def list_skills_detail(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in self.list_skills():
            raw = ""
            file_name = ""
            editable = False
            if s.source_path is not None and s.source_path.is_file():
                try:
                    raw = s.source_path.read_text(encoding="utf-8")
                    file_name = s.source_path.name
                    editable = True
                except Exception:
                    raw = s.instructions
            else:
                raw = s.instructions
            out.append(
                {
                    "name": s.name,
                    "file_name": file_name,
                    "description": s.description,
                    "tools": list(s.tools),
                    "editable": editable,
                    "chars": len(raw),
                    "est_tokens": estimate_tokens(raw),
                    "index_line": f"- {s.name}: {s.description}",
                }
            )
        return out

    def read_skill_file(self, name_or_file: str) -> dict[str, Any]:
        sk = self.get(name_or_file)
        if sk is not None and sk.source_path is not None and sk.source_path.is_file():
            raw = sk.source_path.read_text(encoding="utf-8")
            return {
                "name": sk.name,
                "file_name": sk.source_path.name,
                "description": sk.description,
                "tools": list(sk.tools),
                "editable": True,
                "content": raw,
                "chars": len(raw),
                "est_tokens": estimate_tokens(raw),
            }
        target = self._safe_skill_file(name_or_file)
        if target.is_file():
            raw = target.read_text(encoding="utf-8")
            parsed = _parse_markdown_skill(target)
            return {
                "name": parsed.name if parsed else target.stem,
                "file_name": target.name,
                "description": parsed.description if parsed else "",
                "tools": list(parsed.tools) if parsed else [],
                "editable": True,
                "content": raw,
                "chars": len(raw),
                "est_tokens": estimate_tokens(raw),
            }
        raise FileNotFoundError(f"未找到技能文件: {name_or_file}")

    def save_skill_file(self, name_or_file: str, content: str) -> dict[str, Any]:
        target = self._safe_skill_file(name_or_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        self.reload()
        parsed = _parse_markdown_skill(target)
        return {
            "name": parsed.name if parsed else target.stem,
            "file_name": target.name,
            "description": parsed.description if parsed else "",
            "tools": list(parsed.tools) if parsed else [],
            "bytes": len(content.encode("utf-8")),
            "chars": len(content),
            "est_tokens": estimate_tokens(content),
        }

    def delete_skill_file(self, name_or_file: str) -> dict[str, Any]:
        target = self._safe_skill_file(name_or_file)
        if not target.is_file():
            raise FileNotFoundError(f"未找到技能文件: {name_or_file}")
        target.unlink()
        self.reload()
        return {"deleted": target.name}
