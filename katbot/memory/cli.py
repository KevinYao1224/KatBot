"""KatBot 记忆管理 CLI（list / export / import / clear）。

并发安全性说明：
- SQLite 运行在 WAL 模式 + busy_timeout=5000，`list` 与 `export` 可在服务运行中直接安全执行，无需停服；
- `clear` 与 `import --replace` 虽不会破坏 SQLite 文件，但建议先停掉 `qqbot-katbot` 服务再执行，
  避免正在运行中的 Agent Session 结束时把内存中的旧交接备忘或后台巩固结果回写进来。
"""

from __future__ import annotations

import asyncio
import base64
import datetime
import json
import time
from pathlib import Path
from typing import Any

from ..config import KatBotConfig
from ..llm.openai_client import OpenAICompatibleLLMClient
from ..store.db import KatBotDB, pack_embedding
from ..store.models import HandoffState, MemoryItem, UserProfile
from ..utils import format_relative_time
from .manager import MemoryManager
from .profiles import UserProfileManager


def _serialize_memory(item: MemoryItem, emb_blob: bytes | None) -> dict[str, Any]:
    return {
        "id": item.id,
        "scope_type": item.scope_type,
        "scope_id": item.scope_id,
        "category": item.category,
        "content": item.content,
        "keywords": item.keywords,
        "importance": item.importance,
        "confidence": item.confidence,
        "access_count": item.access_count,
        "created_at": item.created_at,
        "last_accessed_at": item.last_accessed_at,
        "expires_at": item.expires_at,
        "status": item.status,
        "embedding_b64": base64.b64encode(emb_blob).decode("ascii") if emb_blob else None,
    }


def export_memory_data(
    cfg: KatBotConfig,
    output_path: str | Path,
    *,
    fmt: str = "json",
    include_inactive: bool = False,
) -> dict[str, int]:
    """将长期记忆、待办计划与短期交接导出为 JSON（无损含向量）或易读 Markdown。"""
    db = KatBotDB(cfg.db_path)
    try:
        status_filter = "all" if include_inactive else "active"
        mem_rows = db.list_memories_with_embeddings(status=status_filter, limit=10000)
        plans = db.list_all_plans(limit=1000) if include_inactive else db.list_pending_plans(limit=1000)
        profiles = db.list_user_profiles(limit=1000)
        handoff = db.load_handoff()

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()

        if fmt.lower() == "md":
            lines = [
                f"# KatBot 记忆导出 ({datetime.datetime.fromtimestamp(now).strftime('%Y-%m-%d %H:%M:%S')})",
                "",
                "## 一、短期交接状态（Handoff）",
                f"- 心情：{handoff.mood}",
                f"- 交接备忘：{handoff.short_term_memo or '(空)'}",
                f"- 最后聚焦会话：{handoff.last_focus_chat_name or handoff.last_focus_chat_id or '(无)'}",
            ]
            if handoff.verbatim_tail:
                lines.append("- 最后原话尾巴：")
                for t in handoff.verbatim_tail:
                    lines.append(f"  - `{t.get('sender', '?')}`: {t.get('content', '')}")
            lines.append("")
            lines.append(f"## 二、计划栈（共 {len(plans)} 条）")
            if plans:
                for p in plans:
                    lines.append(f"- #{p.id} [{p.status}] {p.content}")
            else:
                lines.append("- (无)")
            lines.append("")
            lines.append(f"## 三、长期记忆（共 {len(mem_rows)} 条）")
            if mem_rows:
                for item, emb in mem_rows:
                    rel = format_relative_time(item.created_at, now)
                    emb_tag = "VEC" if emb else "FTS"
                    lines.append(
                        f"- #{item.id} [{item.status}/{item.scope_type}:{item.scope_id}/{item.category}/{emb_tag}] "
                        f"(imp={item.importance:.2f}, conf={item.confidence:.2f}, hits={item.access_count}, {rel}) "
                        f"{item.content}"
                    )
            else:
                lines.append("- (无)")
            lines.append("")
            lines.append(f"## 四、群成员印象档案（共 {len(profiles)} 人）")
            if profiles:
                for pr in profiles:
                    cname = pr.canonical_name or pr.last_nickname or pr.user_id
                    nick_note = (
                        f" / 现名:`{pr.last_nickname}`"
                        if pr.last_nickname and pr.last_nickname != cname
                        else ""
                    )
                    lines.append(
                        f"- `{cname}`{nick_note} (QQ:{pr.user_id}) [{pr.familiarity} | 好感 {pr.affinity:+.2f}] "
                        f"{pr.impression or '(暂无印象)'}"
                    )
            else:
                lines.append("- (无)")
            out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            payload = {
                "format_version": 1,
                "exported_at": now,
                "bot_name": cfg.bot.name,
                "handoff": {
                    "short_term_memo": handoff.short_term_memo,
                    "mood": handoff.mood,
                    "last_focus_chat_id": handoff.last_focus_chat_id,
                    "last_focus_chat_name": handoff.last_focus_chat_name,
                    "verbatim_tail": handoff.verbatim_tail,
                    "updated_at": handoff.updated_at,
                },
                "plans": [
                    {
                        "content": p.content,
                        "due_at": p.due_at,
                        "chat_id": p.chat_id,
                        "status": p.status,
                        "created_at": p.created_at,
                    }
                    for p in plans
                ],
                "user_profiles": [
                    {
                        "user_id": pr.user_id,
                        "canonical_name": pr.canonical_name,
                        "last_nickname": pr.last_nickname,
                        "aliases": pr.aliases,
                        "impression": pr.impression,
                        "familiarity": pr.familiarity,
                        "affinity": pr.affinity,
                        "updated_at": pr.updated_at,
                    }
                    for pr in profiles
                ],
                "memories": [_serialize_memory(item, emb) for item, emb in mem_rows],
            }
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return {"memories": len(mem_rows), "plans": len(plans), "profiles": len(profiles)}
    finally:
        db.close()


async def import_memory_data(
    cfg: KatBotConfig,
    input_path: str | Path,
    *,
    replace: bool = False,
    reembed: bool = False,
    include_plans: bool = True,
    include_handoff: bool = True,
) -> dict[str, int]:
    """从 JSON 备份导入长期记忆、计划栈与交接状态（支持增量合并或 --replace 覆盖，支持 --reembed 重算向量）。"""
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"导入文件不存在: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))

    db = KatBotDB(cfg.db_path)
    llm = OpenAICompatibleLLMClient(cfg.llm) if reembed else None
    try:
        if replace:
            db.clear_memories()
            db.clear_user_profiles()
            if include_plans:
                db.clear_plans()
            if include_handoff:
                db.clear_handoff()

        mem_list = data.get("memories") or []
        vectors: list[list[float]] | None = None
        if reembed and llm is not None and mem_list:
            texts = [
                f"{str(m.get('content') or '').strip()} {str(m.get('keywords') or '').strip()}".strip()
                for m in mem_list
            ]
            vectors = await llm.embed(texts)

        imported_mems = 0
        now = time.time()
        for idx, m in enumerate(mem_list):
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            item = MemoryItem(
                scope_type=str(m.get("scope_type") or "self"),
                scope_id=str(m.get("scope_id") or "global"),
                category=str(m.get("category") or "fact"),
                content=content,
                keywords=str(m.get("keywords") or ""),
                importance=float(m.get("importance", 0.6)),
                confidence=float(m.get("confidence", 0.8)),
                access_count=int(m.get("access_count", 0)),
                created_at=float(m.get("created_at", now)),
                last_accessed_at=float(m.get("last_accessed_at", now)),
                expires_at=float(m["expires_at"]) if m.get("expires_at") is not None else None,
                status=str(m.get("status") or "active"),
            )
            emb_blob: bytes | None = None
            if vectors is not None and idx < len(vectors):
                emb_blob = pack_embedding(vectors[idx])
            elif m.get("embedding_b64"):
                emb_blob = base64.b64decode(m["embedding_b64"])
            db.add_memory_raw(item, embedding_blob=emb_blob)
            imported_mems += 1

        imported_plans = 0
        if include_plans:
            for p in data.get("plans") or []:
                p_content = str(p.get("content") or "").strip()
                if not p_content:
                    continue
                created = db.add_plan(
                    p_content,
                    due_at=float(p["due_at"]) if p.get("due_at") is not None else None,
                    chat_id=p.get("chat_id"),
                )
                status = str(p.get("status") or "pending")
                if status != "pending":
                    db.update_plan_status(created.id, status)
                imported_plans += 1

        imported_handoff = 0
        if include_handoff and isinstance(data.get("handoff"), dict):
            h = data["handoff"]
            if h.get("short_term_memo") or h.get("verbatim_tail"):
                db.save_handoff(
                    HandoffState(
                        short_term_memo=str(h.get("short_term_memo") or ""),
                        mood=str(h.get("mood") or "平静"),
                        last_focus_chat_id=h.get("last_focus_chat_id"),
                        last_focus_chat_name=str(h.get("last_focus_chat_name") or ""),
                        verbatim_tail=list(h.get("verbatim_tail") or []),
                        updated_at=float(h.get("updated_at", now)),
                    )
                )
                imported_handoff = 1

        imported_profiles = 0
        for pr in data.get("user_profiles") or []:
            uid = str(pr.get("user_id") or "").strip()
            if not uid:
                continue
            raw_canonical = str(pr.get("canonical_name") or "").strip()
            last_nick = str(pr.get("last_nickname") or uid)
            aliases = list(pr.get("aliases") or [])
            canonical = db.allocate_unique_canonical_name(
                [raw_canonical, last_nick, *aliases],
                uid,
                exclude_user_id=uid,
            )
            db.upsert_user_profile(
                UserProfile(
                    user_id=uid,
                    canonical_name=canonical,
                    last_nickname=last_nick,
                    aliases=aliases,
                    impression=str(pr.get("impression") or ""),
                    familiarity=str(pr.get("familiarity") or "陌生"),
                    affinity=float(pr.get("affinity", 0.0)),
                    updated_at=float(pr.get("updated_at", now)),
                )
            )
            imported_profiles += 1

        return {
            "memories": imported_mems,
            "plans": imported_plans,
            "handoff": imported_handoff,
            "profiles": imported_profiles,
        }
    finally:
        if llm is not None:
            await llm.close()
        db.close()


def clear_memory_data(cfg: KatBotConfig, *, scope: str = "memory_all") -> dict[str, int]:
    """按指定范围清空数据库内容。

    scope 取值：
    - ltm: 仅清空长期记忆（memories + FTS5）
    - handoff: 仅清空短期交接备忘与原文尾巴
    - plans: 仅清空计划栈
    - memory_all: 清空长期记忆 + 短期交接 + 计划栈（保留原始聊天记录 messages）
    - all: 清空全部数据（含消息流、会话、游标与速览缓存）
    """
    db = KatBotDB(cfg.db_path)
    try:
        removed: dict[str, int] = {}
        if scope in ("ltm", "memory_all", "all"):
            removed["memories"] = db.clear_memories()
        if scope in ("profiles", "memory_all", "all"):
            removed["user_profiles"] = db.clear_user_profiles()
        if scope in ("handoff", "memory_all", "all"):
            removed["handoff"] = db.clear_handoff()
        if scope in ("plans", "memory_all", "all"):
            removed["plans"] = db.clear_plans()
        if scope == "all":
            removed["messages"] = db.clear_messages_and_chats()
        return removed
    finally:
        db.close()


def run_memory_cli(cfg: KatBotConfig, args: Any) -> int:
    """执行 `katbot memory <list|export|import|clear>` 子命令。"""
    action = getattr(args, "mem_action", None)
    if action == "list":
        db = KatBotDB(cfg.db_path)
        try:
            # 构造轻量计算留存分（不调 LLM）
            from ..llm.mock_llm import MockLLMClient

            mm = MemoryManager(db, MockLLMClient(), cfg.memory, cfg.horizon)
            now = time.time()
            if args.query:
                hits = db.search_memories_fts(args.query, limit=args.limit)
                rows = [(item, None) for item, _ in hits]
            else:
                rows = db.list_memories_with_embeddings(status=args.status, limit=args.limit)
            counts = db.get_table_counts()
            print(
                f"数据库: {cfg.db_path} | 记忆={counts['memories']} 条 | 人物档案={counts['user_profiles']} 人 | "
                f"计划={counts['plans']} 条 | 消息流={counts['messages']} 条"
            )
            if not rows:
                print("(暂无匹配的记忆条目)")
                return 0
            for item, emb in rows:
                ret = mm.compute_retention(item, now)
                rel = format_relative_time(item.created_at, now)
                vec_mark = "VEC" if emb else ("FTS" if not args.query else "HIT")
                print(
                    f"#{item.id:<4d} [{item.status}/{item.scope_type}:{item.scope_id}/{item.category}/{vec_mark}] "
                    f"ret={ret:.2f} imp={item.importance:.2f} hits={item.access_count} ({rel}) {item.content}"
                )
            return 0
        finally:
            db.close()

    if action == "export":
        fmt = args.format
        if not fmt:
            fmt = "md" if str(args.output).lower().endswith(".md") else "json"
        res = export_memory_data(
            cfg,
            args.output,
            fmt=fmt,
            include_inactive=args.include_inactive,
        )
        print(
            f"导出完成 -> {args.output}（格式={fmt}，记忆 {res['memories']} 条，计划 {res['plans']} 条）"
        )
        return 0

    if action == "import":
        res = asyncio.run(
            import_memory_data(
                cfg,
                args.input,
                replace=args.replace,
                reembed=args.reembed,
                include_plans=not args.no_plans,
                include_handoff=not args.no_handoff,
            )
        )
        print(
            f"导入完成 <- {args.input}（记忆 {res['memories']} 条，计划 {res['plans']} 条，"
            f"交接={'已更新' if res['handoff'] else '跳过'}）"
        )
        return 0

    if action == "profiles":
        db = KatBotDB(cfg.db_path)
        try:
            pm = UserProfileManager(db, cfg.profiles, cfg.bot)
            profs = db.list_user_profiles(limit=args.limit)
            if not profs:
                print("(暂无群成员印象档案)")
                return 0
            for pr in profs:
                ev = pm.evaluate_at_gate(pr.user_id)
                prob_str = "100%(豁免)" if ev.exempt else f"{ev.accept_prob:.0%}"
                cname = pr.canonical_name or pr.last_nickname or pr.user_id
                nick_part = (
                    f" / 现名:{pr.last_nickname}"
                    if pr.last_nickname and pr.last_nickname != cname
                    else ""
                )
                print(
                    f"{cname}{nick_part} (QQ:{pr.user_id}) [{pr.familiarity} | 好感={pr.affinity:+.2f} | "
                    f"@响应率={prob_str} | 1h成功@={ev.success_60m}] {pr.impression or '(暂无印象)'}"
                )
            return 0
        finally:
            db.close()

    if action == "clear":
        db = KatBotDB(cfg.db_path)
        counts = db.get_table_counts()
        db.close()
        if not args.yes:
            print(f"预览清空范围: --scope {args.scope}（数据库：{cfg.db_path}）")
            print(f"当前库统计: {counts}")
            print("为防止误删，尚未执行任何删除；确认清空请追加参数 --yes。")
            return 0
        removed = clear_memory_data(cfg, scope=args.scope)
        print(f"清空完成（scope={args.scope}）：{removed}")
        return 0

    print("请指定 memory 子命令：list / export / import / clear（加 -h 查看参数）")
    return 1
