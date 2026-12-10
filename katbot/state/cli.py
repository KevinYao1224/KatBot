"""KatBot 状态与记忆管理 CLI（list / profiles / export / import / clear）。

基于统一状态模块（katbot.state）构建，保持 `katbot memory ...` 命令完全向后兼容。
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
from ..store.models import HandoffState, LastWakeRecord, MemoryItem, UserProfile
from ..utils import format_relative_time
from .console import DeveloperConsoleManager
from .long_term import LongTermMemoryState
from .people import PeopleStateManager
from .psyche import PsycheStateManager


def feed_tokens_cli(
    cfg: KatBotConfig,
    amount: int,
    *,
    note: str = "",
    source: str = "cli",
    notify_ai: bool = True,
    console_message: str = "",
) -> dict[str, Any]:
    """命令行热投喂 Token：经由统一 DeveloperConsoleManager 写入 SQLite WAL，无需重启即可热生效。"""
    db = KatBotDB(cfg.db_path)
    try:
        psyche = PsycheStateManager(db, cfg.rhythm, cfg.energy, cfg.session, full_cfg=cfg)
        console = DeveloperConsoleManager(db=db, cfg=cfg, psyche=psyche)
        res = console.feed_tokens(
            amount,
            note=note,
            source=source,
            notify_ai=notify_ai,
            console_message=console_message,
        )
        res["cost"] = cfg.llm.estimate_effective_tokens_cost(amount, cfg.energy)
        res["daily_budget_cost"] = cfg.llm.estimate_effective_tokens_cost(
            res["energy"]["daily_effective_budget"], cfg.energy
        )
        return res
    finally:
        db.close()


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
        "person_ids": list(item.person_ids),
        "embedding_b64": base64.b64encode(emb_blob).decode("ascii") if emb_blob else None,
    }


def export_state_bundle_dict(
    cfg: KatBotConfig,
    *,
    include_inactive: bool = False,
    include_usage: bool = True,
    db: KatBotDB | None = None,
) -> dict[str, Any]:
    """将整个机器人的全部记忆与状态一口气打包为无损 JSON 字典（format_version=2，CLI 与 WebUI 共用）。

    包含：长期记忆（含 float32 向量）、计划栈、完整人物档案（含互动与@时间戳）、
    短期交接、上次唤醒行为、拟人身心状态（心情条 + 四池 ODE 余额 + 防刷屏记录）、
    ROI 性价比统计、开发者投喂记录、近 30 天 Token 用量账本、会话游标元数据及当前脱敏配置快照。
    """
    from ..config_packs import snapshot_config_dict

    own_db = db is None
    conn = db if db is not None else KatBotDB(cfg.db_path)
    try:
        now = time.time()
        status_filter = "all" if include_inactive else "active"
        mem_rows = conn.list_memories_with_embeddings(status=status_filter, limit=20000)
        plans = conn.list_all_plans(limit=2000) if include_inactive else conn.list_pending_plans(limit=2000)
        profiles = conn.list_user_profiles(limit=5000)
        handoff = conn.load_handoff()
        last_wake = conn.load_last_wake()
        roi_stats = conn.list_roi_stats(limit=5000)
        feeds = conn.list_recent_feeds(limit=500)
        usage_rows = (
            conn.list_token_usage_rows(since_ts=now - 30 * 86400, limit=20000)
            if include_usage
            else []
        )
        chat_cursors = conn.list_chat_cursor_stats(limit=500)

        psyche_state = {
            "mood": conn.get_state("mood"),
            "social_battery": conn.get_state("social_battery"),
            "energy_calibration": conn.get_state("energy_calibration"),
            "energy_reservoirs": conn.get_state("energy_reservoirs"),
            "energy_adaptive": conn.get_state("energy_adaptive"),
            "energy_recharging": conn.get_state("energy_recharging"),
            "chatter_brake": conn.get_state("chatter_brake"),
            "proactive_state": conn.get_state("proactive_state"),
        }

        return {
            "format_version": 2,
            "bundle_type": "katbot_state_bundle",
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
            "last_wake": (
                {
                    "session_id": last_wake.session_id,
                    "wake_reason": last_wake.wake_reason,
                    "wake_summary": last_wake.wake_summary,
                    "close_reason": last_wake.close_reason,
                    "steps": last_wake.steps,
                    "messages_sent": last_wake.messages_sent,
                    "focus_chat_id": last_wake.focus_chat_id,
                    "focus_chat_name": last_wake.focus_chat_name,
                    "next_wake_hint": last_wake.next_wake_hint,
                    "started_at": last_wake.started_at,
                    "ended_at": last_wake.ended_at,
                }
                if last_wake is not None
                else None
            ),
            "psyche": psyche_state,
            "roi_stats": roi_stats,
            "token_feeds": list(reversed(feeds)),
            "token_usage": usage_rows,
            "chat_cursors": [
                {
                    "chat_id": c["chat_id"],
                    "chat_type": c["chat_type"],
                    "name": c["name"],
                    "status": c["status"],
                    "last_read_seq": c["last_read_seq"],
                    "latest_seq": c["latest_seq"],
                    "last_interaction_summary": c.get("last_interaction_summary", ""),
                    "last_interaction_at": c.get("last_interaction_at", 0.0),
                }
                for c in chat_cursors
            ],
            "plans": [
                {
                    "content": p.content,
                    "due_at": p.due_at,
                    "chat_id": p.chat_id,
                    "status": p.status,
                    "created_at": p.created_at,
                    "base_priority": p.base_priority,
                    "priority_tier": p.priority_tier,
                    "last_boosted_at": p.last_boosted_at,
                    "boost_count": p.boost_count,
                    "promoted_to_ltm": p.promoted_to_ltm,
                    "person_ids": list(p.person_ids),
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
                    "at_attempt_ts": list(pr.at_attempt_ts),
                    "at_success_ts": list(pr.at_success_ts),
                    "last_interaction_summary": pr.last_interaction_summary,
                    "last_interaction_at": pr.last_interaction_at,
                    "first_seen_chat_id": pr.first_seen_chat_id,
                    "first_seen_chat_name": pr.first_seen_chat_name,
                    "updated_at": pr.updated_at,
                }
                for pr in profiles
            ],
            "memories": [_serialize_memory(item, emb) for item, emb in mem_rows],
            "config_snapshot": snapshot_config_dict(cfg, db=conn),
        }
    finally:
        if own_db:
            conn.close()


def export_state_markdown(
    cfg: KatBotConfig,
    *,
    include_inactive: bool = False,
    db: KatBotDB | None = None,
) -> str:
    """将全量状态与记忆导出为人类可读 Markdown 报告。"""
    bundle = export_state_bundle_dict(
        cfg, include_inactive=include_inactive, include_usage=False, db=db
    )
    now = float(bundle["exported_at"])
    ho = bundle["handoff"]
    lw = bundle.get("last_wake")
    psy = bundle.get("psyche") or {}
    plans = bundle.get("plans") or []
    memories = bundle.get("memories") or []
    profiles = bundle.get("user_profiles") or []
    roi_stats = bundle.get("roi_stats") or []

    lines = [
        f"# KatBot 全量记忆与状态导出 ({datetime.datetime.fromtimestamp(now).strftime('%Y-%m-%d %H:%M:%S')})",
        "",
        "## 一、短期交接与上次唤醒（Handoff & LastWake）",
        f"- 心情标签：{ho['mood']}",
        f"- 交接备忘：{ho['short_term_memo'] or '(空)'}",
        f"- 最后聚焦会话：{ho['last_focus_chat_name'] or ho['last_focus_chat_id'] or '(无)'}",
    ]
    if lw:
        lines.append(
            f"- 上次唤醒：{lw['wake_reason']} / steps={lw['steps']} / "
            f"sent={lw['messages_sent']} / close={lw['close_reason']}"
        )
    if ho.get("verbatim_tail"):
        lines.append("- 最后原话尾巴：")
        for t in ho["verbatim_tail"]:
            lines.append(f"  - `{t.get('sender', '?')}`: {t.get('content', '')}")

    lines.append("")
    lines.append("## 二、拟人身心状态与 ROI（Psyche & ROI）")
    mood_d = psy.get("mood") or {}
    bat_d = psy.get("social_battery") or {}
    cal_d = psy.get("energy_calibration") or {}
    pro_d = psy.get("proactive_state") or {}
    lines.append(
        f"- 连续心情条：{mood_d.get('score', 50.0)}/100 "
        f"(last_vibe={mood_d.get('last_vibe', 'neutral')}, long_ema={mood_d.get('long_ema', 50.0)}, "
        f"pos×{mood_d.get('pos_gain', 1.0)} / neg×{mood_d.get('neg_gain', 1.0)} / bias={mood_d.get('delta_bias', 0.0):+.2f})"
    )
    if bat_d:
        lines.append(
            f"- 拟人社交电量：{bat_d.get('battery', 100.0):.1f}% "
            f"(小憩锁={bat_d.get('recharging', False)}, 5h保险丝锁={bat_d.get('window_cooldown', False)})"
        )
    if cal_d and float(cal_d.get("ema_pts") or 0.0) > 0:
        tpp = float(cal_d.get("ema_tok") or 0.0) / max(1.0, float(cal_d.get("ema_pts") or 1.0))
        lines.append(
            f"- 在线成本自校准：{tpp:,.1f} tok/点（单波约 {tpp * 70:,.0f} tok）· "
            f"单次巡检 {float(cal_d.get('peek_ema_tok') or 0.0):,.0f} tok · "
            f"累计 {float(cal_d.get('sample_waves') or 0.0):.1f} 波 ({cal_d.get('source_model') or '-'})"
        )
    if pro_d:
        lines.append(
            f"- 主动挑起话题：近7天触发 {len(pro_d.get('trigger_ts') or [])} 次"
        )
    lines.append(f"- ROI 统计实体数：{len(roi_stats)} 个")

    lines.append("")
    lines.append(f"## 三、计划栈（共 {len(plans)} 条）")
    if plans:
        for idx, p in enumerate(plans, 1):
            lines.append(f"- #{idx} [{p['status']}] {p['content']}")
    else:
        lines.append("- (无)")

    lines.append("")
    lines.append(f"## 四、长期记忆（共 {len(memories)} 条）")
    if memories:
        for m in memories:
            rel = format_relative_time(float(m["created_at"]), now)
            emb_tag = "VEC" if m.get("embedding_b64") else "FTS"
            lines.append(
                f"- #{m['id']} [{m['status']}/{m['scope_type']}:{m['scope_id']}/{m['category']}/{emb_tag}] "
                f"(imp={m['importance']:.2f}, conf={m['confidence']:.2f}, hits={m['access_count']}, {rel}) "
                f"{m['content']}"
            )
    else:
        lines.append("- (无)")

    lines.append("")
    lines.append(f"## 五、群成员印象档案（共 {len(profiles)} 人）")
    if profiles:
        for pr in profiles:
            cname = pr.get("canonical_name") or pr.get("last_nickname") or pr["user_id"]
            last_nick = pr.get("last_nickname") or ""
            nick_note = f" / 现名:`{last_nick}`" if last_nick and last_nick != cname else ""
            lines.append(
                f"- `{cname}`{nick_note} (QQ:{pr['user_id']}) [{pr['familiarity']} | 好感 {pr['affinity']:+.2f}] "
                f"{pr.get('impression') or '(暂无印象)'}"
            )
    else:
        lines.append("- (无)")
    return "\n".join(lines) + "\n"


def export_memory_data(
    cfg: KatBotConfig,
    output_path: str | Path,
    *,
    fmt: str = "json",
    include_inactive: bool = False,
    include_usage: bool = True,
) -> dict[str, int]:
    """将全量记忆与状态导出为无损 JSON（v2，含向量/身心/四池/ROI/投喂/档案）或 Markdown。"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if fmt.lower() == "md":
        bundle = export_state_bundle_dict(
            cfg, include_inactive=include_inactive, include_usage=False
        )
        out.write_text(
            export_state_markdown(cfg, include_inactive=include_inactive),
            encoding="utf-8",
        )
        return {
            "memories": len(bundle["memories"]),
            "plans": len(bundle["plans"]),
            "profiles": len(bundle["user_profiles"]),
            "roi_stats": len(bundle["roi_stats"]),
            "feeds": len(bundle["token_feeds"]),
            "usage": 0,
        }

    bundle = export_state_bundle_dict(
        cfg, include_inactive=include_inactive, include_usage=include_usage
    )
    out.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "memories": len(bundle["memories"]),
        "plans": len(bundle["plans"]),
        "profiles": len(bundle["user_profiles"]),
        "roi_stats": len(bundle["roi_stats"]),
        "feeds": len(bundle["token_feeds"]),
        "usage": len(bundle["token_usage"]),
    }


async def import_state_bundle_dict(
    cfg: KatBotConfig,
    data: dict[str, Any],
    *,
    replace: bool = False,
    reembed: bool = False,
    include_plans: bool = True,
    include_handoff: bool = True,
    include_psyche: bool = True,
    include_roi: bool = True,
    include_feeds: bool = True,
    include_usage: bool = False,
    db: KatBotDB | None = None,
    app_state: Any = None,
    llm_client: Any = None,
) -> dict[str, int]:
    """从 JSON 字典导入全量记忆与状态（同时兼容 v1 旧备份与 v2 全量状态包，CLI 与 WebUI 共用）。

    事务与校验保证：
    1. 先完整校验、反序列化全部记录并分批完成可选 `--reembed`（batch_size=32），绝不在解析失败前清空现有库；
    2. `replace=True` 清空与全部写入包裹在单一 `conn.atomic()` 事务内，任意异常均完整回滚。
    """
    if not isinstance(data, dict):
        raise ValueError("导入的 JSON 顶层必须是对象")

    now = time.time()

    # ---------- 阶段 1：预校验与完整解析（不触碰数据库） ----------
    raw_mems = data.get("memories") or []
    if not isinstance(raw_mems, list):
        raise ValueError("memories 字段必须是列表")
    parsed_mems: list[tuple[MemoryItem, bytes | None, str]] = []
    for m in raw_mems:
        if not isinstance(m, dict):
            raise ValueError("memories 中存在非对象条目")
        content = str(m.get("content") or "").strip()
        if not content:
            continue
        keywords = str(m.get("keywords") or "")
        item = MemoryItem(
            scope_type=str(m.get("scope_type") or "self"),
            scope_id=str(m.get("scope_id") or "global"),
            category=str(m.get("category") or "fact"),
            content=content,
            keywords=keywords,
            importance=float(m.get("importance", 0.6)),
            confidence=float(m.get("confidence", 0.8)),
            access_count=int(m.get("access_count", 0)),
            created_at=float(m.get("created_at", now)),
            last_accessed_at=float(m.get("last_accessed_at", now)),
            expires_at=float(m["expires_at"]) if m.get("expires_at") is not None else None,
            status=str(m.get("status") or "active"),
            person_ids=[str(u).strip() for u in (m.get("person_ids") or []) if str(u).strip()],
        )
        emb_blob: bytes | None = None
        if not reembed and m.get("embedding_b64"):
            raw_b64 = m["embedding_b64"]
            if not isinstance(raw_b64, str):
                raise ValueError("embedding_b64 必须是字符串")
            emb_blob = base64.b64decode(raw_b64, validate=True)
        embed_text = f"{content} {keywords.strip()}".strip()
        parsed_mems.append((item, emb_blob, embed_text))

    parsed_plans: list[dict[str, Any]] = []
    if include_plans and data.get("plans") is not None:
        raw_plans = data.get("plans") or []
        if not isinstance(raw_plans, list):
            raise ValueError("plans 字段必须是列表")
        for p in raw_plans:
            if not isinstance(p, dict):
                raise ValueError("plans 中存在非对象条目")
            p_content = str(p.get("content") or "").strip()
            if not p_content:
                continue
            parsed_plans.append(
                {
                    "content": p_content,
                    "due_at": float(p["due_at"]) if p.get("due_at") is not None else None,
                    "chat_id": str(p["chat_id"]) if p.get("chat_id") is not None else None,
                    "status": str(p.get("status") or "pending"),
                    "created_at": float(p["created_at"]) if p.get("created_at") is not None else now,
                    "base_priority": float(p.get("base_priority", 0.72)),
                    "priority_tier": str(p.get("priority_tier") or "mid"),
                    "last_boosted_at": float(p["last_boosted_at"]) if p.get("last_boosted_at") is not None else None,
                    "boost_count": int(p.get("boost_count", 0)),
                    "promoted_to_ltm": bool(p.get("promoted_to_ltm", False)),
                    "person_ids": [str(u).strip() for u in (p.get("person_ids") or []) if str(u).strip()],
                }
            )

    parsed_handoff: HandoffState | None = None
    if include_handoff and isinstance(data.get("handoff"), dict):
        h = data["handoff"]
        if h.get("short_term_memo") or h.get("verbatim_tail"):
            parsed_handoff = HandoffState(
                short_term_memo=str(h.get("short_term_memo") or ""),
                mood=str(h.get("mood") or "平静"),
                last_focus_chat_id=h.get("last_focus_chat_id"),
                last_focus_chat_name=str(h.get("last_focus_chat_name") or ""),
                verbatim_tail=list(h.get("verbatim_tail") or []),
                updated_at=float(h.get("updated_at", now)),
            )

    parsed_last_wake: LastWakeRecord | None = None
    if include_handoff and isinstance(data.get("last_wake"), dict):
        lw = data["last_wake"]
        parsed_last_wake = LastWakeRecord(
            session_id=str(lw.get("session_id") or ""),
            wake_reason=str(lw.get("wake_reason") or ""),
            wake_summary=str(lw.get("wake_summary") or ""),
            close_reason=str(lw.get("close_reason") or ""),
            steps=int(lw.get("steps") or 0),
            messages_sent=int(lw.get("messages_sent") or 0),
            focus_chat_id=lw.get("focus_chat_id"),
            focus_chat_name=str(lw.get("focus_chat_name") or ""),
            next_wake_hint=str(lw.get("next_wake_hint") or "normal"),
            started_at=float(lw.get("started_at") or 0.0),
            ended_at=float(lw.get("ended_at") or 0.0),
        )

    raw_profiles = data.get("user_profiles") or []
    if not isinstance(raw_profiles, list):
        raise ValueError("user_profiles 字段必须是列表")
    parsed_profiles: list[dict[str, Any]] = []
    for pr in raw_profiles:
        if not isinstance(pr, dict):
            raise ValueError("user_profiles 中存在非对象条目")
        uid = str(pr.get("user_id") or "").strip()
        if not uid:
            continue
        parsed_profiles.append(
            {
                "user_id": uid,
                "raw_canonical": str(pr.get("canonical_name") or "").strip(),
                "last_nickname": str(pr.get("last_nickname") or uid),
                "aliases": [str(a) for a in (pr.get("aliases") or [])],
                "impression": str(pr.get("impression") or ""),
                "familiarity": str(pr.get("familiarity") or "陌生"),
                "affinity": float(pr.get("affinity", 0.0)),
                "at_attempt_ts": [float(x) for x in (pr.get("at_attempt_ts") or [])],
                "at_success_ts": [float(x) for x in (pr.get("at_success_ts") or [])],
                "last_interaction_summary": str(pr.get("last_interaction_summary") or ""),
                "last_interaction_at": float(pr.get("last_interaction_at", 0.0) or 0.0),
                "first_seen_chat_id": str(pr.get("first_seen_chat_id") or ""),
                "first_seen_chat_name": str(pr.get("first_seen_chat_name") or ""),
                "updated_at": float(pr.get("updated_at", now)),
            }
        )

    parsed_psyche: list[tuple[str, dict[str, Any]]] = []
    if include_psyche and isinstance(data.get("psyche"), dict):
        psy = data["psyche"]
        for state_key in (
            "mood",
            "social_battery",
            "energy_calibration",
            "energy_reservoirs",
            "energy_adaptive",
            "energy_recharging",
            "chatter_brake",
            "proactive_state",
        ):
            val = psy.get(state_key)
            if isinstance(val, dict):
                parsed_psyche.append((state_key, val))

    parsed_chat_interactions: list[dict[str, Any]] = []
    if isinstance(data.get("chat_cursors"), list):
        for cc in data["chat_cursors"]:
            if not isinstance(cc, dict) or not cc.get("chat_id"):
                continue
            summary = str(cc.get("last_interaction_summary") or "").strip()
            at_ts = float(cc.get("last_interaction_at") or 0.0)
            if summary or at_ts > 0:
                parsed_chat_interactions.append(
                    {
                        "chat_id": str(cc["chat_id"]),
                        "chat_type": str(cc.get("chat_type") or "group"),
                        "name": str(cc.get("name") or cc["chat_id"]),
                        "status": str(cc.get("status") or "active"),
                        "summary": summary,
                        "at": at_ts,
                    }
                )

    parsed_roi: list[dict[str, Any]] = []
    if include_roi and isinstance(data.get("roi_stats"), list):
        for rs in data["roi_stats"]:
            if not isinstance(rs, dict) or not rs.get("entity_key"):
                continue
            parsed_roi.append(
                {
                    "entity_key": str(rs["entity_key"]),
                    "eff_n": float(rs["eff_n"]),
                    "pos_weight": float(rs["pos_weight"]),
                    "neg_weight": float(rs["neg_weight"]),
                    "ema_mood_delta": float(rs["ema_mood_delta"]),
                    "ema_cost": float(rs["ema_cost"]),
                    "last_seen_at": float(rs["last_seen_at"]),
                    "updated_at": float(rs["updated_at"]),
                }
            )

    parsed_feeds: list[dict[str, Any]] = []
    if include_feeds and isinstance(data.get("token_feeds"), list):
        for rec in data["token_feeds"]:
            if not isinstance(rec, dict):
                continue
            amt = int(rec.get("amount") or 0)
            if amt <= 0:
                continue
            parsed_feeds.append(
                {
                    "day_key": str(rec.get("day_key") or ""),
                    "amount": amt,
                    "mood_bonus": float(rec.get("mood_bonus") or 0.0),
                    "note": str(rec.get("note") or ""),
                    "source": str(rec.get("source") or "import"),
                    "consumed_at": (
                        float(rec["consumed_at"]) if rec.get("consumed_at") is not None else None
                    ),
                    "created_at": float(rec.get("created_at") or now),
                }
            )

    parsed_usage: list[dict[str, Any]] = []
    if include_usage and isinstance(data.get("token_usage"), list):
        for u in data["token_usage"]:
            if not isinstance(u, dict):
                continue
            eff_tok = float(u.get("effective_tokens") or 0.0)
            if eff_tok <= 0:
                continue
            parsed_usage.append(
                {
                    "ts": float(u.get("ts") or now),
                    "day_key": str(u.get("day_key") or ""),
                    "role": str(u.get("role") or "main"),
                    "model": str(u.get("model") or ""),
                    "prompt_tokens": int(u.get("prompt_tokens") or 0),
                    "cached_tokens": int(u.get("cached_tokens") or 0),
                    "completion_tokens": int(u.get("completion_tokens") or 0),
                    "reasoning_tokens": int(u.get("reasoning_tokens") or 0),
                    "effective_tokens": eff_tok,
                }
            )

    # ---------- 阶段 2：在改动数据库前分批计算 --reembed（batch_size=32） ----------
    own_llm = reembed and llm_client is None
    llm = llm_client if llm_client is not None else (OpenAICompatibleLLMClient(cfg.llm) if reembed else None)
    own_db = db is None
    conn = db if db is not None else KatBotDB(cfg.db_path)
    try:
        if reembed and llm is not None and parsed_mems:
            batch_size = 32
            reembedded_mems: list[tuple[MemoryItem, bytes | None, str]] = []
            for start in range(0, len(parsed_mems), batch_size):
                chunk = parsed_mems[start : start + batch_size]
                chunk_texts = [t for _, _, t in chunk]
                chunk_vecs = await llm.embed(chunk_texts)
                for idx, (item, old_blob, txt) in enumerate(chunk):
                    if chunk_vecs is not None and idx < len(chunk_vecs):
                        reembedded_mems.append((item, pack_embedding(chunk_vecs[idx]), txt))
                    else:
                        reembedded_mems.append((item, old_blob, txt))
            parsed_mems = reembedded_mems

        # ---------- 阶段 3：单一原子事务落盘 ----------
        with conn.atomic():
            if replace:
                conn.clear_memories()
                conn.clear_user_profiles()
                if include_plans:
                    conn.clear_plans()
                if include_handoff:
                    conn.clear_handoff()
                if include_psyche:
                    for k in (
                        "mood",
                        "social_battery",
                        "energy_calibration",
                        "energy_reservoirs",
                        "energy_adaptive",
                        "energy_recharging",
                        "chatter_brake",
                        "proactive_state",
                    ):
                        conn.delete_state(k)
                if include_roi:
                    conn.clear_roi_stats()
                if include_feeds:
                    conn.clear_token_feeds()
                if include_usage:
                    conn.clear_token_usage()

            imported_mems = 0
            for item, emb_blob, _ in parsed_mems:
                conn.add_memory_raw(item, embedding_blob=emb_blob)
                imported_mems += 1

            imported_plans = 0
            for pp in parsed_plans:
                conn.add_plan(
                    pp["content"],
                    due_at=pp["due_at"],
                    chat_id=pp["chat_id"],
                    base_priority=pp["base_priority"],
                    priority_tier=pp["priority_tier"],
                    last_boosted_at=pp["last_boosted_at"],
                    boost_count=pp["boost_count"],
                    promoted_to_ltm=pp["promoted_to_ltm"],
                    person_ids=pp["person_ids"],
                    created_at=pp["created_at"],
                    status=pp["status"],
                )
                imported_plans += 1

            imported_handoff = 0
            if parsed_handoff is not None:
                conn.save_handoff(parsed_handoff)
                imported_handoff = 1
            if parsed_last_wake is not None:
                conn.save_last_wake(parsed_last_wake)

            imported_profiles = 0
            for pr in parsed_profiles:
                uid = pr["user_id"]
                canonical = conn.allocate_unique_canonical_name(
                    [pr["raw_canonical"], pr["last_nickname"], *pr["aliases"]],
                    uid,
                    exclude_user_id=uid,
                )
                conn.upsert_user_profile(
                    UserProfile(
                        user_id=uid,
                        canonical_name=canonical,
                        last_nickname=pr["last_nickname"],
                        aliases=pr["aliases"],
                        impression=pr["impression"],
                        familiarity=pr["familiarity"],
                        affinity=pr["affinity"],
                        at_attempt_ts=pr["at_attempt_ts"],
                        at_success_ts=pr["at_success_ts"],
                        last_interaction_summary=pr["last_interaction_summary"],
                        last_interaction_at=pr["last_interaction_at"],
                        first_seen_chat_id=pr["first_seen_chat_id"],
                        first_seen_chat_name=pr["first_seen_chat_name"],
                        updated_at=pr["updated_at"],
                    )
                )
                imported_profiles += 1

            imported_psyche = 0
            for state_key, val in parsed_psyche:
                conn.set_state(state_key, val)
                imported_psyche += 1

            for ci in parsed_chat_interactions:
                conn.upsert_chat(
                    ci["chat_id"],
                    ci["chat_type"],
                    ci["name"],
                    ci["at"] or now,
                    preserve_left=True,
                )
                if ci["status"] == "left":
                    conn.mark_chat_left(ci["chat_id"])
                if ci["summary"]:
                    conn.update_chat_last_interaction(ci["chat_id"], ci["summary"], ci["at"] or now)

            imported_roi = 0
            for rs in parsed_roi:
                conn.upsert_roi_stat(rs)
                imported_roi += 1

            imported_feeds = 0
            for rec in parsed_feeds:
                conn.insert_token_feed_raw(rec)
                imported_feeds += 1

            imported_usage = 0
            for u in parsed_usage:
                conn.record_token_usage(**u)
                imported_usage += 1

        if app_state is not None:
            try:
                app_state.psyche.energy_engine._load_chatter()
            except Exception:
                pass

        return {
            "memories": imported_mems,
            "plans": imported_plans,
            "handoff": imported_handoff,
            "profiles": imported_profiles,
            "psyche": imported_psyche,
            "roi_stats": imported_roi,
            "feeds": imported_feeds,
            "usage": imported_usage,
        }
    finally:
        if own_llm and llm is not None:
            await llm.close()
        if own_db:
            conn.close()


async def import_memory_data(
    cfg: KatBotConfig,
    input_path: str | Path,
    *,
    replace: bool = False,
    reembed: bool = False,
    include_plans: bool = True,
    include_handoff: bool = True,
    include_psyche: bool = True,
    include_roi: bool = True,
    include_feeds: bool = True,
    include_usage: bool = False,
) -> dict[str, int]:
    """从 JSON 备份文件导入全量记忆与状态（兼容 v1 与 v2 格式）。"""
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"导入文件不存在: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    return await import_state_bundle_dict(
        cfg,
        data,
        replace=replace,
        reembed=reembed,
        include_plans=include_plans,
        include_handoff=include_handoff,
        include_psyche=include_psyche,
        include_roi=include_roi,
        include_feeds=include_feeds,
        include_usage=include_usage,
    )


def clear_memory_data(cfg: KatBotConfig, *, scope: str = "memory_all") -> dict[str, int]:
    """按指定范围清空数据库状态内容。"""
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
    """执行 `katbot memory <list|profiles|export|import|clear>` 子命令。"""
    action = getattr(args, "mem_action", None)
    if action == "list":
        db = KatBotDB(cfg.db_path)
        try:
            from ..llm.mock_llm import MockLLMClient

            ltm = LongTermMemoryState(db, MockLLMClient(), cfg.memory, cfg.horizon)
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
                ret = ltm.compute_retention(item, now)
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
            include_inactive=getattr(args, "include_inactive", False),
            include_usage=not getattr(args, "no_usage", False),
        )
        print(
            f"导出完成 -> {args.output}（格式={fmt}，记忆 {res['memories']} 条，档案 {res['profiles']} 人，"
            f"计划 {res['plans']} 条，ROI {res['roi_stats']} 条，投喂 {res['feeds']} 条，用量 {res['usage']} 条）"
        )
        return 0

    if action == "import":
        res = asyncio.run(
            import_memory_data(
                cfg,
                args.input,
                replace=args.replace,
                reembed=args.reembed,
                include_plans=not getattr(args, "no_plans", False),
                include_handoff=not getattr(args, "no_handoff", False),
                include_psyche=not getattr(args, "no_psyche", False),
                include_roi=not getattr(args, "no_roi", False),
                include_feeds=not getattr(args, "no_feeds", False),
                include_usage=getattr(args, "include_usage", False),
            )
        )
        print(
            f"导入完成 <- {args.input}（记忆 {res['memories']} 条，档案 {res['profiles']} 人，"
            f"计划 {res['plans']} 条，身心 {res['psyche']} 项，ROI {res['roi_stats']} 条，"
            f"投喂 {res['feeds']} 条，交接={'已更新' if res['handoff'] else '跳过'}）"
        )
        return 0

    if action == "profiles":
        db = KatBotDB(cfg.db_path)
        try:
            pm = PeopleStateManager(db, cfg.profiles, cfg.bot)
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

    print("请指定 memory 子命令：list / profiles / export / import / clear（加 -h 查看参数）")
    return 1


def run_config_cli(cfg: KatBotConfig, args: Any) -> int:
    """执行 `katbot config <list|apply|export|import>` 子命令（与 WebUI 配置包完全同源）。"""
    from ..config_packs import ConfigPackManager

    db = KatBotDB(cfg.db_path) if cfg.db_path.is_file() else None
    try:
        mgr = ConfigPackManager(cfg, db=db)
        psyche = (
            PsycheStateManager(db, cfg.rhythm, cfg.energy, cfg.session, full_cfg=cfg)
            if db is not None
            else None
        )
        action = getattr(args, "cfg_action", None)

        if action == "list":
            packs = mgr.list_packs()
            print(
                f"配置包目录: {mgr.configs_dir} | 当前激活包: {cfg.config_pack or '(未绑定/自定义)'} | "
                f"运行期覆写: {mgr.runtime_override_path}"
            )
            if not packs:
                print("(暂无配置包)")
                return 0
            for p in packs:
                mark = "* " if p["is_active"] else "  "
                chain = " -> ".join(p["chain"])
                print(f"{mark}{p['name']} [{chain}] {p['description']}")
            return 0

        if action == "apply":
            try:
                res = mgr.apply_pack(args.pack, persist=True, psyche=psyche)
            except Exception as exc:
                print(f"应用配置包失败: {exc}")
                return 1
            print(
                f"已应用配置包 {res['pack']}（继承链: {' -> '.join(res['chain'])}）并持久化至 {res['persisted_to']}\n"
                f"- 生效模块: {', '.join(res['applied_sections'])}"
            )
            for n in res.get("notices") or []:
                print(f"- 提示: {n}")
            for w in res.get("budget_warnings") or []:
                print(f"- 预算告警: {w}")
            return 0

        if action == "export":
            fmt = args.format
            if not fmt:
                fmt = "json" if str(args.output).lower().endswith(".json") else "toml"
            try:
                text, _ = mgr.export_pack_text(
                    fmt=fmt,
                    pack_name=args.pack or None,
                    name=args.name or "",
                    description=args.desc or "",
                )
            except Exception as exc:
                print(f"导出配置包失败: {exc}")
                return 1
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            print(f"配置包导出完成 -> {out}（格式={fmt}，零密钥脱敏，已自动附带单耗校准先验）")
            return 0

        if action == "import":
            src = Path(args.input)
            if not src.is_file():
                print(f"配置文件不存在: {src}")
                return 1
            fmt = args.format
            if not fmt:
                fmt = "json" if src.suffix.lower() == ".json" else "toml"
            try:
                res = mgr.import_pack_text(
                    src.read_text(encoding="utf-8"),
                    fmt=fmt,
                    save_as=args.save_pack or "",
                    apply_now=args.apply or (not args.save_pack),
                    psyche=psyche,
                )
            except Exception as exc:
                print(f"导入配置包失败: {exc}")
                return 1
            print(
                f"配置包导入成功 <- {src}（格式={res['format']}，包含模块: {', '.join(res['sections'])}）"
            )
            if res.get("saved_pack"):
                print(f"- 已存入配置包库: {res['saved_pack']} ({res['saved_path']})")
            if res.get("applied"):
                ar = res["apply_result"] or {}
                print(f"- 已写入运行期配置: {ar.get('persisted_to', '')}（服务重启后持久生效）")
                for n in ar.get("notices") or []:
                    print(f"- 提示: {n}")
                for w in ar.get("budget_warnings") or []:
                    print(f"- 预算告警: {w}")
            return 0

        print("请指定 config 子命令：list / apply / export / import（加 -h 查看参数）")
        return 1
    finally:
        if db is not None:
            db.close()


def run_console_cli(cfg: KatBotConfig, args: Any) -> int:
    """执行 `katbot console <msg|mood|energy|log>` 开发者调试台热干预命令（无需停服）。"""
    action = getattr(args, "console_action", None)
    db = KatBotDB(cfg.db_path)
    try:
        psyche = PsycheStateManager(db, cfg.rhythm, cfg.energy, cfg.session, full_cfg=cfg)
        console = DeveloperConsoleManager(db=db, cfg=cfg, psyche=psyche)

        if action == "msg":
            res = console.send_console_message(args.message, source="cli")
            ev = res["event"]
            print(f"已写入 Console Message (#{ev['id']})，Bot 下次醒来时将看到：{ev['console_message']}")
            return 0

        if action == "mood":
            res = console.adjust_mood(
                score=args.score,
                delta=args.delta,
                notify_ai=bool(args.notify or args.message),
                console_message=args.message or "",
                source="cli",
            )
            m = res["mood"]
            print(
                f"心情调整完成：{m['score']}/100 ({m['label']}, EMA={m['long_ema']}, "
                f"notify_ai={res['event']['notify_ai']})"
            )
            return 0

        if action == "energy":
            res = console.adjust_energy(
                mode=args.mode,
                battery_pct=getattr(args, "battery", None),
                window_5h_val=getattr(args, "window_5h", None),
                hour_val=args.hour,
                day_val=args.day,
                week_val=args.week,
                month_val=args.month,
                refill_all=bool(args.refill),
                clear_chatter=bool(args.clear_chatter),
                reset_calibration=bool(getattr(args, "reset_calibration", False)),
                notify_ai=bool(args.notify or args.message),
                console_message=args.message or "",
                source="cli",
            )
            e = res["energy"]
            print(
                f"精力调整完成：综合 {e['energy_pct']}% ({e['tier']}) | "
                f"社交电量 {e['battery_pct']}% / 5h窗口 {e['window_5h_pct']}% / "
                f"月健康度 {e['month_health'] * 100:.0f}%"
            )
            return 0

        if action == "log":
            events = console.list_recent_events(limit=args.limit)
            if not events:
                print("(暂无开发者调试台干预记录)")
                return 0
            now = time.time()
            for ev in events:
                rel = format_relative_time(ev["created_at"], now)
                st = (
                    "待感知"
                    if (ev["notify_ai"] and not ev["consumed_at"])
                    else ("已感知" if ev["notify_ai"] else "静默")
                )
                msg_part = f" | msg={ev['console_message']}" if ev["console_message"] else ""
                print(f"#{ev['id']:<4d} [{ev['action']}/{ev['source']}/{st}] ({rel}){msg_part}")
            return 0

        print("请指定 console 子命令：msg / mood / energy / log（加 -h 查看参数）")
        return 1
    except ValueError as exc:
        print(f"调试台命令执行失败: {exc}")
        return 1
    finally:
        db.close()
