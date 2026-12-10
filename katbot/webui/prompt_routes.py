"""WebUI 提示词工坊（Prompt Studio）专用路由处理器。

收口全部提示词包、五层文件、引用关系 DAG、Skills、Tools 覆写、Subagents 与全量场景预览 API，
保持 `katbot/webui/server.py` 精简清晰，并严格执行路径穿越与只读隔离防护。
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from ..config_packs import ConfigPackManager
from ..prompts.catalog import TEMPLATE_VARS, serialize_entries_meta, serialize_layers_meta
from ..prompts.preview import build_scenario_preview

if TYPE_CHECKING:
    from ..app import KatBotApp


def build_prompt_studio_overview(app: KatBotApp, *, pack: str | None = None) -> dict[str, Any]:
    """聚合 Prompt Studio 初始化所需的全量元数据（包清单、指定包 DAG、Subagents、Skills、Tools 统计）。"""
    pm = app.prompts
    pack_names = pm.list_packs()
    target_pack = (pack or app.cfg.prompts.pack or app.cfg.prompts.base_pack or "Basic").strip()
    if target_pack not in pack_names and pack_names:
        target_pack = pack_names[0]

    packs_summary: list[dict[str, Any]] = []
    for pname in pack_names:
        meta = pm.read_pack_meta(pname)
        pdir = pm.base_dir / pname
        own_files = sorted(
            f.relative_to(pdir).as_posix()
            for f in pdir.rglob("*")
            if f.is_file() and f.name != "pack.toml" and f.suffix.lower() in (".md", ".txt", ".toml")
        )
        packs_summary.append(
            {
                "name": pname,
                "extends": meta["extends"],
                "description": meta["description"],
                "chain": pm.get_pack_chain(pname),
                "is_active": pname == app.cfg.prompts.pack,
                "is_base": pname == (app.cfg.prompts.base_pack or "Basic"),
                "own_files_count": len(own_files),
            }
        )

    inspected = pm.inspect_pack(target_pack)
    tools_info = app.broker.describe_tools(skills=app.skills, pack=target_pack)
    subagents_info = app.subagents.serialize_all(cfg=app.cfg, prompts=pm, pack=target_pack)
    skills_info = app.skills.list_skills_detail()

    return {
        "now": time.time(),
        "base_dir": str(pm.base_dir),
        "active_pack": app.cfg.prompts.pack,
        "base_pack": app.cfg.prompts.base_pack,
        "hot_reload": app.cfg.prompts.hot_reload,
        "active_chain": pm.get_pack_chain(),
        "selected_pack": target_pack,
        "packs": packs_summary,
        "inspected": inspected,
        "layers": serialize_layers_meta(),
        "entries_catalog": serialize_entries_meta(),
        "variables_catalog": [
            {
                "name": v.name,
                "label": v.label,
                "source": v.source,
                "description": v.description,
                "example": v.example,
            }
            for v in TEMPLATE_VARS.values()
        ],
        "subagents": subagents_info,
        "skills": skills_info,
        "tools_summary": {
            "core_count": tools_info["core_count"],
            "ondemand_count": tools_info["ondemand_count"],
            "core_schema_chars": tools_info["core_schema_chars"],
            "core_schema_est_tokens": tools_info["core_schema_est_tokens"],
            "overridden_count": sum(1 for t in tools_info["tools"] if t["is_overridden"]),
        },
    }


def handle_prompt_studio_get(
    app: KatBotApp, path: str, query: dict[str, list[str]]
) -> tuple[int, dict[str, Any]] | None:
    """处理所有 GET /api/prompt-studio/* 路由；未命中返回 None。"""
    if not path.startswith("/api/prompt-studio"):
        return None

    pm = app.prompts
    pack_param = (query.get("pack") or [""])[0].strip() or None

    try:
        if path == "/api/prompt-studio/overview":
            return 200, build_prompt_studio_overview(app, pack=pack_param)

        if path == "/api/prompt-studio/file":
            pack = pack_param or app.cfg.prompts.pack
            rel = (query.get("path") or [""])[0].strip()
            return 200, pm.read_pack_file(pack=pack, rel_path=rel)

        if path == "/api/prompt-studio/skills":
            return 200, {
                "now": time.time(),
                "skills_dir": str(app.skills.skills_dir) if app.skills.skills_dir else "",
                "index_preview": app.skills.format_index(),
                "skills": app.skills.list_skills_detail(),
            }

        if path == "/api/prompt-studio/skill":
            name = (query.get("name") or [""])[0].strip()
            return 200, app.skills.read_skill_file(name)

        if path == "/api/prompt-studio/tools":
            eff_pack = pack_param or app.cfg.prompts.pack
            info = app.broker.describe_tools(skills=app.skills, pack=eff_pack)
            ov_rel = (app.cfg.prompts.get_path("tool_overrides") or "tools/overrides.toml").strip()
            raw_toml = ""
            try:
                finfo = pm.read_pack_file(pack=eff_pack, rel_path=ov_rel)
                raw_toml = finfo.get("content") or ""
            except FileNotFoundError:
                raw_toml = ""
            return 200, {
                "now": time.time(),
                "pack": eff_pack,
                "pack_chain": pm.get_pack_chain(eff_pack),
                "overrides_path": ov_rel,
                "overrides_toml": raw_toml,
                **info,
            }

        if path == "/api/prompt-studio/subagents":
            eff_pack = pack_param or app.cfg.prompts.pack
            return 200, {
                "now": time.time(),
                "pack": eff_pack,
                "subagents": app.subagents.serialize_all(cfg=app.cfg, prompts=pm, pack=eff_pack),
            }

        return 404, {"error": f"Unknown prompt-studio GET route: {path}"}
    except FileNotFoundError as exc:
        return 404, {"error": str(exc)}
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_prompt_studio_post(
    app: KatBotApp, path: str, payload: dict[str, Any]
) -> tuple[int, dict[str, Any]] | None:
    """处理所有 POST /api/prompt-studio/* 路由；未命中返回 None。"""
    if not path.startswith("/api/prompt-studio"):
        return None

    pm = app.prompts
    try:
        if path == "/api/prompt-studio/file/save":
            pack = str(payload.get("pack") or app.cfg.prompts.pack).strip()
            rel = str(payload.get("path") or "").strip()
            content = str(payload.get("content") or "")
            res = pm.save_pack_file(pack=pack, rel_path=rel, content=content)
            return 200, {"ok": True, **res, "inspected": pm.inspect_pack(pack)}

        if path == "/api/prompt-studio/file/revert":
            pack = str(payload.get("pack") or app.cfg.prompts.pack).strip()
            rel = str(payload.get("path") or "").strip()
            res = pm.revert_pack_file(pack=pack, rel_path=rel)
            return 200, {"ok": True, **res, "inspected": pm.inspect_pack(pack)}

        if path == "/api/prompt-studio/pack/create":
            name = str(payload.get("name") or "").strip()
            extends = str(payload.get("extends") or app.cfg.prompts.base_pack or "Basic").strip()
            desc = str(payload.get("description") or "").strip()
            persona_content = str(payload.get("persona_content") or "")
            clone_from = str(payload.get("clone_from") or "").strip()
            activate = bool(payload.get("activate", False))
            res = pm.create_pack(
                name=name,
                extends=extends,
                description=desc,
                persona_content=persona_content,
                clone_from=clone_from,
            )
            if activate:
                mgr = ConfigPackManager(app.cfg, db=app.db)
                mgr.apply_patch({"prompts": {"pack": res["name"]}}, persist=True, prompt_manager=pm)
            return 200, {
                "ok": True,
                **res,
                "activated": activate,
                "overview": build_prompt_studio_overview(app, pack=res["name"]),
            }

        if path == "/api/prompt-studio/pack/delete":
            name = str(payload.get("name") or "").strip()
            res = pm.delete_pack(name)
            return 200, {
                "ok": True,
                **res,
                "overview": build_prompt_studio_overview(app),
            }

        if path == "/api/prompt-studio/pack/activate":
            patch: dict[str, Any] = {}
            if "pack" in payload and str(payload.get("pack") or "").strip():
                patch["pack"] = str(payload["pack"]).strip()
            if "hot_reload" in payload:
                patch["hot_reload"] = bool(payload["hot_reload"])
            if not patch:
                raise ValueError("pack 或 hot_reload 至少需提供一个字段")
            mgr = ConfigPackManager(app.cfg, db=app.db)
            res = mgr.apply_patch({"prompts": patch}, persist=True, prompt_manager=pm)
            return 200, {
                "ok": True,
                **res,
                "overview": build_prompt_studio_overview(app, pack=app.cfg.prompts.pack),
            }

        if path == "/api/prompt-studio/skill/save":
            name = str(payload.get("name") or "").strip()
            content = str(payload.get("content") or "")
            res = app.skills.save_skill_file(name, content)
            return 200, {"ok": True, **res, "skills": app.skills.list_skills_detail()}

        if path == "/api/prompt-studio/skill/delete":
            name = str(payload.get("name") or "").strip()
            res = app.skills.delete_skill_file(name)
            return 200, {"ok": True, **res, "skills": app.skills.list_skills_detail()}

        if path == "/api/prompt-studio/tools/overrides":
            pack = str(payload.get("pack") or app.cfg.prompts.pack).strip()
            ov_rel = (app.cfg.prompts.get_path("tool_overrides") or "tools/overrides.toml").strip()
            if bool(payload.get("reset", False)):
                if pack == (app.cfg.prompts.base_pack or "Basic"):
                    empty_toml = pm.render_tool_overrides_toml({})
                    pm.save_pack_file(pack=pack, rel_path=ov_rel, content=empty_toml)
                else:
                    try:
                        pm.revert_pack_file(pack=pack, rel_path=ov_rel)
                    except FileNotFoundError:
                        pass
            elif "toml" in payload and payload["toml"] is not None:
                pm.save_pack_file(pack=pack, rel_path=ov_rel, content=str(payload["toml"]))
            elif isinstance(payload.get("overrides"), dict):
                toml_text = pm.render_tool_overrides_toml(payload["overrides"])
                pm.save_pack_file(pack=pack, rel_path=ov_rel, content=toml_text)
            else:
                raise ValueError("需要提供 overrides 字典、toml 文本或 reset=true")
            info = app.broker.describe_tools(skills=app.skills, pack=pack)
            return 200, {"ok": True, "pack": pack, **info}

        if path == "/api/prompt-studio/preview":
            res = build_scenario_preview(app, payload)
            return 200, {"ok": True, **res}

        return 404, {"error": f"Unknown prompt-studio POST route: {path}"}
    except FileNotFoundError as exc:
        return 404, {"error": str(exc)}
    except ValueError as exc:
        return 400, {"error": str(exc)}
