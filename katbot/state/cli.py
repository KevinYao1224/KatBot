"""KatBot 状态与记忆管理 CLI（list / profiles / export / import / clear）。

基于统一状态模块（katbot.state）构建，保持 `katbot memory ...` 命令完全向后兼容。
"""

from __future__ import annotations

import asyncio
import base64
import datetime
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import fields
from pathlib import Path
from typing import Any

from ..config import KatBotConfig
from ..llm.openai_client import OpenAICompatibleLLMClient
from ..store.db import KatBotDB, pack_embedding
from ..store.models import HandoffState, LastWakeRecord, MemoryItem, UserProfile
from ..utils import format_relative_time
from .console import DeveloperConsoleManager
from .energy import TokenEnergyEngine, local_month_bounds
from .long_term import LongTermMemoryState
from .people import PeopleStateManager
from .proactive import ProactiveTopicManager
from .psyche import PsycheStateManager


_STATE_BUNDLE_TYPE = "katbot_state_bundle"
_STATE_BUNDLE_VERSION = 3
_STATE_LIST_SECTIONS = ("memories", "plans", "user_profiles", "roi_stats", "token_feeds", "chat_interactions")
_V3_ORIGINAL_PSYCHE_KEYS = (
    "mood", "social_battery", "energy_calibration", "energy_reservoirs", "energy_adaptive",
    "energy_recharging", "chatter_brake", "proactive_state",
)
_PSYCHE_KEYS = (*_V3_ORIGINAL_PSYCHE_KEYS, "cost_variants", "rhythm_planner")
_USAGE_FIELDS = (
    "ts", "day_key", "role", "model", "prompt_tokens", "cached_tokens",
    "completion_tokens", "reasoning_tokens", "effective_tokens",
)
_USAGE_CONTEXT_FIELDS = (
    "session_id", "wake_reason", "step_index", "thinking_enabled", "thinking_requested", "compact_chars",
)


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
    """导出指定范围的一致性快照；不包含原始消息、游标、缓存或可应用配置。"""
    own_db = db is None
    conn = db if db is not None else KatBotDB(cfg.db_path)
    try:
        return _export_state_snapshot(cfg, conn, include_inactive, include_usage)
    finally:
        if own_db:
            conn.close()


def _export_state_snapshot(
    cfg: KatBotConfig, conn: KatBotDB, include_inactive: bool, include_usage: bool
) -> dict[str, Any]:
    from ..config_packs import snapshot_config_dict

    with conn.atomic():
        now = time.time()
        status_filter = "all" if include_inactive else "active"
        mem_rows = conn.list_memories_with_embeddings(status=status_filter, limit=-1)
        plans = conn.list_all_plans(limit=-1) if include_inactive else conn.list_pending_plans(limit=-1)
        profiles = conn.list_user_profiles(limit=-1)
        handoff = conn.load_handoff() if conn.get_state("handoff") is not None else None
        last_wake = conn.load_last_wake()
        roi_stats = conn.list_roi_stats(limit=-1)
        feeds = conn.list_recent_feeds(limit=-1)
        psyche_state = {key: conn.get_state(key) for key in _PSYCHE_KEYS}
        if not psyche_state["chatter_brake"]:
            legacy = conn.get_state("homeostasis")
            if legacy and isinstance(legacy.get("sent_ts"), list):
                psyche_state["chatter_brake"] = {"sent_ts": legacy["sent_ts"]}

        bundle = {
            "format_version": _STATE_BUNDLE_VERSION,
            "bundle_type": _STATE_BUNDLE_TYPE,
            "exported_at": now,
            "bot_name": cfg.bot.name,
            "handoff": (
                {
                    "short_term_memo": handoff.short_term_memo,
                    "mood": handoff.mood,
                    "last_focus_chat_id": handoff.last_focus_chat_id,
                    "last_focus_chat_name": handoff.last_focus_chat_name,
                    "verbatim_tail": handoff.verbatim_tail,
                    "updated_at": handoff.updated_at,
                }
                if handoff is not None
                else None
            ),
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
            "chat_interactions": conn.list_state_chat_interactions(),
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
                    "use_count": p.use_count,
                    "last_used_at": p.last_used_at,
                    "idle_wakes": p.idle_wakes,
                    "last_idle_counted_at": p.last_idle_counted_at,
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
        if include_usage:
            bundle["token_usage"] = conn.list_token_usage_rows(limit=-1)
        sections = (*_STATE_LIST_SECTIONS, "token_usage") if include_usage else _STATE_LIST_SECTIONS
        bundle["scope"] = {
            "include_inactive": include_inactive,
            "include_usage": include_usage,
            "counts": {section: len(bundle[section]) for section in sections},
        }
        return bundle


def export_state_markdown(
    cfg: KatBotConfig,
    *,
    include_inactive: bool = False,
    db: KatBotDB | None = None,
) -> str:
    """将声明范围内的记忆与状态导出为人类可读 Markdown 报告。"""
    return _render_state_markdown(export_state_bundle_dict(
        cfg, include_inactive=include_inactive, include_usage=False, db=db
    ))


def _render_state_markdown(bundle: dict[str, Any]) -> str:
    now = float(bundle["exported_at"])
    ho = bundle["handoff"] or {}
    lw = bundle.get("last_wake")
    psy = bundle.get("psyche") or {}
    plans = bundle.get("plans") or []
    memories = bundle.get("memories") or []
    profiles = bundle.get("user_profiles") or []
    roi_stats = bundle.get("roi_stats") or []

    lines = [
        f"# KatBot 记忆与状态报告 ({datetime.datetime.fromtimestamp(now).strftime('%Y-%m-%d %H:%M:%S')})",
        "",
        "## 一、短期交接与上次唤醒（Handoff & LastWake）",
        f"- 心情标签：{ho.get('mood') or '平静'}",
        f"- 交接备忘：{ho.get('short_term_memo') or '(空)'}",
        f"- 最后聚焦会话：{ho.get('last_focus_chat_name') or ho.get('last_focus_chat_id') or '(无)'}",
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
    plan_d = psy.get("rhythm_planner") or {}
    cv_d = psy.get("cost_variants") or {}
    bat_d = psy.get("social_battery") or {}
    cal_d = psy.get("energy_calibration") or {}
    pro_d = psy.get("proactive_state") or {}
    lines.append(
        f"- 连续心情条：{mood_d.get('score', 50.0)}/100 "
        f"(last_vibe={mood_d.get('last_vibe', 'neutral')}, long_ema={mood_d.get('long_ema', 50.0)}, "
        f"pos×{mood_d.get('pos_gain', 1.0)} / neg×{mood_d.get('neg_gain', 1.0)} / bias={mood_d.get('delta_bias', 0.0):+.2f})"
    )
    if plan_d:
        bout_d = plan_d.get("bout") if isinstance(plan_d.get("bout"), dict) else {}
        lines.append(
            f"- 节律规划器：{plan_d.get('awake_day_key', '-')} · 已完成波次 {int(plan_d.get('completed_bouts') or 0)} "
            f"(进行中={bool(bout_d.get('active', False))})"
        )
    if cv_d and isinstance(cv_d.get("variants"), dict):
        v_parts = [
            f"{k}:{int(v.get('samples') or 0)}样本"
            for k, v in cv_d["variants"].items()
            if isinstance(v, dict) and float(v.get("samples") or 0) > 0
        ]
        lines.append(
            f"- 变体单耗校准：{cv_d.get('model') or '-'} · " + (" / ".join(v_parts) if v_parts else "初始先验")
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
    """导出声明范围内的 JSON 状态包或 Markdown 报告。"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if fmt.lower() == "md":
        bundle = export_state_bundle_dict(
            cfg, include_inactive=include_inactive, include_usage=False
        )
        out.write_text(
            _render_state_markdown(bundle),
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
    out.write_text(json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return {
        "memories": len(bundle["memories"]),
        "plans": len(bundle["plans"]),
        "profiles": len(bundle["user_profiles"]),
        "roi_stats": len(bundle["roi_stats"]),
        "feeds": len(bundle["token_feeds"]),
        "usage": len(bundle.get("token_usage", [])),
    }


def _bundle_sections(data: dict[str, Any], replace: bool) -> tuple[int, bool, bool]:
    if not isinstance(data, dict):
        raise ValueError("导入的 JSON 顶层必须是对象")
    version = data.get("format_version", 1)
    if type(version) is not int or version not in (1, 2, _STATE_BUNDLE_VERSION):
        raise ValueError("不支持的状态包版本")
    if data.get("bundle_type", _STATE_BUNDLE_TYPE) != _STATE_BUNDLE_TYPE:
        raise ValueError("文件不是 KatBot 状态包")
    if version != _STATE_BUNDLE_VERSION:
        if replace:
            raise ValueError("旧状态包可能已截断，只支持增量导入；覆盖还原需要 v3 状态包")
        known_sections = (*_STATE_LIST_SECTIONS, "handoff", "last_wake", "psyche", "chat_cursors", "token_usage")
        if not any(key in data for key in known_sections):
            raise ValueError("旧状态包没有可导入的区段")
        return version, True, "token_usage" in data

    scope = data.get("scope")
    if data.get("bundle_type") != _STATE_BUNDLE_TYPE or not isinstance(scope, dict):
        raise ValueError("缺少 v3 状态包的类型或导出范围")
    inactive = scope.get("include_inactive")
    usage = scope.get("include_usage")
    if type(inactive) is not bool or type(usage) is not bool or usage != ("token_usage" in data):
        raise ValueError("状态包的导出范围无效")
    sections = (*_STATE_LIST_SECTIONS, "token_usage") if usage else _STATE_LIST_SECTIONS
    counts = scope.get("counts")
    if not isinstance(counts, dict) or set(counts) != set(sections):
        raise ValueError("状态包缺少完整的区段清单")
    for key in sections:
        rows = _rows(data, key)
        if key not in data or type(counts[key]) is not int or counts[key] != len(rows):
            raise ValueError(f"状态包区段 {key} 不完整")
    if not all(key in data for key in ("handoff", "last_wake", "psyche")):
        raise ValueError("状态包缺少交接、唤醒或身心区段")
    for key, record_type in (("handoff", HandoffState), ("last_wake", LastWakeRecord)):
        record = _optional_object(data, key)
        if record is not None and any(field.name not in record for field in fields(record_type)):
            raise ValueError(f"状态包区段 {key} 不完整")
    psyche = _optional_object(data, "psyche")
    if psyche is None or set(psyche) not in (set(_V3_ORIGINAL_PSYCHE_KEYS), set(_PSYCHE_KEYS)):
        raise ValueError("状态包身心区段不完整")
    for key in _PSYCHE_KEYS:
        _optional_object(psyche, key)
    return version, inactive, usage


def _rows(data: dict[str, Any], key: str) -> list[dict[str, Any]]:
    rows = data.get(key, [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{key} 必须是对象列表")
    return rows


def _optional_object(data: dict[str, Any], key: str) -> dict[str, Any] | None:
    val = data.get(key)
    if val is not None and not isinstance(val, dict):
        raise ValueError(f"{key} 必须是对象或 null")
    return val


def _optional_string(data: dict[str, Any], key: str) -> str | None:
    val = data.get(key)
    if val is not None and not isinstance(val, str):
        raise ValueError(f"{key} 必须是字符串或 null")
    return val


def _array(data: dict[str, Any], key: str) -> list[Any]:
    val = data.get(key, [])
    if not isinstance(val, list):
        raise ValueError(f"{key} 必须是列表")
    return val


def _nonempty(data: dict[str, Any], key: str) -> str:
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{key} 必须是非空字符串")
    return val


def _finite(val: Any) -> float:
    if isinstance(val, bool):
        raise ValueError("状态包数值不能是布尔值")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError("状态包不允许非有限数值")
    return num


def _timestamp(val: Any) -> None:
    try:
        datetime.datetime.fromtimestamp(_finite(val))
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError("状态包的时间戳无效") from exc


def _reject_nonfinite_json(val: Any) -> None:
    if isinstance(val, dict):
        for value in val.values():
            _reject_nonfinite_json(value)
    elif isinstance(val, list):
        for value in val:
            _reject_nonfinite_json(value)
    elif isinstance(val, float):
        _finite(val)


def _count(val: Any) -> int:
    num = int(val)
    if isinstance(val, bool) or (isinstance(val, float) and val != num) or not 0 <= num < 1 << 63:
        raise ValueError("计数必须是 SQLite 范围内的非负整数")
    return num


def _flag(val: Any) -> bool:
    if type(val) not in (bool, int) or val not in (0, 1):
        raise ValueError("状态包的布尔字段必须是布尔值或 0/1")
    return bool(val)


def _merge_feed_records(conn: KatBotDB, rows: list[dict[str, Any]], *, replace: bool) -> int:
    if replace:
        for row in rows:
            conn.insert_token_feed_raw(row)
        return len(rows)
    if not rows:
        return 0
    keys = ("day_key", "amount", "mood_bonus", "note", "source", "created_at")
    existing = defaultdict(list)
    # 已消耗的记录优先配对，这样旧包不会让已到账的投喂再次生效。
    for row in sorted(conn.list_recent_feeds(limit=-1), key=lambda r: r["consumed_at"] is not None):
        existing[tuple(row[key] for key in keys)].append(row)
    changed = 0
    for row in sorted(rows, key=lambda r: r["consumed_at"] is None):
        matches = existing.get(tuple(row[key] for key in keys))
        if not matches:
            conn.insert_token_feed_raw(row)
            changed += 1
            continue
        match = matches.pop()
        if match["consumed_at"] is None and row["consumed_at"] is not None:
            conn.restore_token_feed_consumption(match["id"], row["consumed_at"])
            changed += 1
    return changed


def _merge_usage_records(
    conn: KatBotDB, rows: list[dict[str, Any]], *, legacy: bool, replace: bool, now: float,
) -> int:
    earliest = min((row["ts"] for row in rows), default=now)
    if replace:
        month_start = local_month_bounds(now)[1]
        conn.clear_token_usage_before(month_start)
        earliest = max(earliest, month_start)
    if not rows:
        return 0
    # 旧包没有调用上下文；比较其能表示的字段，避免将同一笔用量重复计账。
    keys = _USAGE_FIELDS if legacy else (*_USAGE_FIELDS, *_USAGE_CONTEXT_FIELDS)
    existing = Counter(
        tuple(row[key] for key in keys)
        for row in conn.list_token_usage_rows(since_ts=earliest, limit=-1)
    )
    added = 0
    for row in rows:
        key = tuple(row[k] for k in keys)
        if existing[key]:
            existing[key] -= 1
        else:
            conn.record_token_usage(**row)
            added += 1
    return added


def _validate_psyche(cfg: KatBotConfig, conn: KatBotDB, now: float) -> PsycheStateManager:
    """用实际加载器确认导入的数据可用于启动，不触发运行期评估的持久化副作用。"""
    try:
        psyche = PsycheStateManager(conn, cfg.rhythm, cfg.energy, cfg.session, full_cfg=cfg)
        psyche.mood.evaluate(now)
        psyche.energy_engine._load_battery(now)
        psyche.energy_engine.calibrator.snapshot(now)
        planner = psyche.energy_engine.planner
        if planner is not None:
            planner.costs._load_state()
            planner._parse_bout(planner._load_runtime_state(now)["bout"])
        ProactiveTopicManager(conn, cfg.energy, cfg.rhythm)._load()
    except (TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise ValueError(f"身心状态无法初始化: {exc}") from exc
    return psyche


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
    include_usage: bool | None = None,
    db: KatBotDB | None = None,
    app_state: Any = None,
    llm_client: Any = None,
) -> dict[str, int]:
    """导入 v3 状态包；旧包兼容增量导入，不允许覆盖。"""
    version, include_inactive, has_usage = _bundle_sections(data, replace)
    restore_usage = has_usage and (replace if include_usage is None else include_usage)
    now = time.time()

    # ---------- 阶段 1：预校验与完整解析（不触碰数据库） ----------
    raw_mems = _rows(data, "memories")
    parsed_mems: list[tuple[MemoryItem, bytes | None, str]] = []
    for m in raw_mems:
        content = _nonempty(m, "content")
        keywords = str(m.get("keywords") or "")
        item = MemoryItem(
            scope_type=str(m.get("scope_type") or "self"),
            scope_id=str(m.get("scope_id") or "global"),
            category=str(m.get("category") or "fact"),
            content=content,
            keywords=keywords,
            importance=_finite(m.get("importance", 0.6)),
            confidence=_finite(m.get("confidence", 0.8)),
            access_count=_count(m.get("access_count", 0)),
            created_at=_finite(m.get("created_at", now)),
            last_accessed_at=_finite(m.get("last_accessed_at", now)),
            expires_at=_finite(m["expires_at"]) if m.get("expires_at") is not None else None,
            status=_nonempty(m, "status") if "status" in m else "active",
            person_ids=[str(u).strip() for u in _array(m, "person_ids") if str(u).strip()],
        )
        if not include_inactive and item.status != "active":
            raise ValueError("状态包包含声明范围之外的记忆")
        emb_blob: bytes | None = None
        raw_b64 = m.get("embedding_b64")
        if raw_b64 is not None:
            if not isinstance(raw_b64, str):
                raise ValueError("embedding_b64 必须是字符串或 null")
            emb_blob = base64.b64decode(raw_b64, validate=True) or None
            if emb_blob is not None and len(emb_blob) % 4:
                raise ValueError("embedding_b64 不是完整的 float32 向量")
        embed_text = f"{content} {keywords.strip()}".strip() if reembed else ""
        parsed_mems.append((item, emb_blob, embed_text))

    parsed_plans: list[dict[str, Any]] = []
    if include_plans:
        for p in _rows(data, "plans"):
            p_content = _nonempty(p, "content")
            status = _nonempty(p, "status") if "status" in p else "pending"
            if not include_inactive and status != "pending":
                raise ValueError("状态包包含声明范围之外的计划")
            parsed_plans.append(
                {
                    "content": p_content,
                    "due_at": _finite(p["due_at"]) if p.get("due_at") is not None else None,
                    "chat_id": str(p["chat_id"]) if p.get("chat_id") is not None else None,
                    "status": status,
                    "created_at": _finite(p["created_at"]) if p.get("created_at") is not None else now,
                    "base_priority": _finite(p.get("base_priority", 0.72)),
                    "priority_tier": str(p.get("priority_tier") or "mid"),
                    "last_boosted_at": _finite(p["last_boosted_at"]) if p.get("last_boosted_at") is not None else None,
                    "boost_count": _count(p.get("boost_count", 0)),
                    "promoted_to_ltm": _flag(p.get("promoted_to_ltm", False)),
                    "person_ids": [str(u).strip() for u in _array(p, "person_ids") if str(u).strip()],
                    "use_count": _count(p.get("use_count", 0)),
                    "last_used_at": _finite(p.get("last_used_at", 0.0)),
                    "idle_wakes": _count(p.get("idle_wakes", 0)),
                    "last_idle_counted_at": _finite(p.get("last_idle_counted_at", 0.0)),
                }
            )

    parsed_handoff: HandoffState | None = None
    h = _optional_object(data, "handoff") if include_handoff else None
    if h is not None and (version == _STATE_BUNDLE_VERSION or h.get("short_term_memo") or h.get("verbatim_tail")):
        tail = _rows(h, "verbatim_tail")
        for entry in tail:
            _timestamp(entry.get("created_at", now))
        parsed_handoff = HandoffState(
            short_term_memo=str(h.get("short_term_memo") or ""),
            mood=str(h.get("mood") or "平静"),
            last_focus_chat_id=_optional_string(h, "last_focus_chat_id"),
            last_focus_chat_name=str(h.get("last_focus_chat_name") or ""),
            verbatim_tail=tail,
            updated_at=_finite(h.get("updated_at", now)),
        )

    parsed_last_wake: LastWakeRecord | None = None
    lw = _optional_object(data, "last_wake") if include_handoff else None
    if lw:
        parsed_last_wake = LastWakeRecord(
            session_id=str(lw.get("session_id") or ""),
            wake_reason=str(lw.get("wake_reason") or ""),
            wake_summary=str(lw.get("wake_summary") or ""),
            close_reason=str(lw.get("close_reason") or ""),
            steps=_count(lw.get("steps", 0)),
            messages_sent=_count(lw.get("messages_sent", 0)),
            focus_chat_id=_optional_string(lw, "focus_chat_id"),
            focus_chat_name=str(lw.get("focus_chat_name") or ""),
            next_wake_hint=str(lw.get("next_wake_hint") or "normal"),
            started_at=_finite(lw.get("started_at", 0.0)),
            ended_at=_finite(lw.get("ended_at", 0.0)),
        )

    parsed_profiles: list[dict[str, Any]] = []
    seen_profiles: set[str] = set()
    for pr in _rows(data, "user_profiles"):
        uid = _nonempty(pr, "user_id").strip()
        if uid in seen_profiles:
            raise ValueError(f"状态包含有重复的人物档案 {uid}")
        seen_profiles.add(uid)
        parsed_profiles.append(
            {
                "user_id": uid,
                "raw_canonical": str(pr.get("canonical_name") or "").strip(),
                "last_nickname": str(pr.get("last_nickname") or uid),
                "aliases": [str(a) for a in _array(pr, "aliases")],
                "impression": str(pr.get("impression") or ""),
                "familiarity": str(pr.get("familiarity") or "陌生"),
                "affinity": _finite(pr.get("affinity", 0.0)),
                "at_attempt_ts": [_finite(x) for x in _array(pr, "at_attempt_ts")],
                "at_success_ts": [_finite(x) for x in _array(pr, "at_success_ts")],
                "last_interaction_summary": str(pr.get("last_interaction_summary") or ""),
                "last_interaction_at": _finite(pr.get("last_interaction_at", 0.0)),
                "first_seen_chat_id": str(pr.get("first_seen_chat_id") or ""),
                "first_seen_chat_name": str(pr.get("first_seen_chat_name") or ""),
                "updated_at": _finite(pr.get("updated_at", now)),
            }
        )

    parsed_psyche: list[tuple[str, dict[str, Any]]] = []
    psy = _optional_object(data, "psyche") if include_psyche else None
    if psy is not None:
        for state_key in _PSYCHE_KEYS:
            val = _optional_object(psy, state_key)
            if val is not None:
                if state_key == "chatter_brake":
                    for ts in _array(val, "sent_ts"):
                        _finite(ts)
                elif state_key == "proactive_state":
                    for ts in _array(val, "trigger_ts"):
                        _timestamp(ts)
                    for key in ("group_opens", "group_ats"):
                        for entries in (_optional_object(val, key) or {}).values():
                            if not isinstance(entries, list):
                                raise ValueError(f"{key} 必须包含时间戳列表")
                            for ts in entries:
                                _finite(ts)
                _reject_nonfinite_json(val)
                parsed_psyche.append((state_key, val))

    parsed_chat_interactions: list[dict[str, Any]] = []
    chat_key = "chat_interactions" if version == _STATE_BUNDLE_VERSION else "chat_cursors"
    seen_chats: set[str] = set()
    for cc in _rows(data, chat_key):
        chat_id = _nonempty(cc, "chat_id")
        if chat_id in seen_chats:
            raise ValueError(f"状态包含有重复的会话互动 {chat_id}")
        seen_chats.add(chat_id)
        summary = str(cc.get("last_interaction_summary") or "")
        at_ts = _finite(cc.get("last_interaction_at", 0.0))
        if summary or at_ts != 0:
            parsed_chat_interactions.append({
                "chat_id": chat_id,
                "chat_type": str(cc.get("chat_type") or "group"),
                "name": str(cc.get("name") or chat_id),
                "status": str(cc.get("status") or "active"),
                "last_interaction_summary": summary,
                "last_interaction_at": at_ts,
            })

    parsed_roi: list[dict[str, Any]] = []
    if include_roi:
        seen_roi: set[str] = set()
        for rs in _rows(data, "roi_stats"):
            key = _nonempty(rs, "entity_key")
            if key in seen_roi:
                raise ValueError(f"状态包含有重复的 ROI 实体 {key}")
            seen_roi.add(key)
            parsed_roi.append({
                "entity_key": key,
                **{field: _finite(rs[field]) for field in (
                    "eff_n", "pos_weight", "neg_weight", "ema_mood_delta", "ema_cost", "last_seen_at", "updated_at",
                )},
            })
    parsed_feeds: list[dict[str, Any]] = []
    if include_feeds:
        for rec in _rows(data, "token_feeds"):
            amt = _count(rec.get("amount", 0))
            if not amt:
                raise ValueError("投喂数量必须大于零")
            consumed = rec.get("consumed_at")
            parsed_feeds.append({
                "day_key": _nonempty(rec, "day_key"),
                "amount": amt,
                "mood_bonus": _finite(rec.get("mood_bonus", 0.0)),
                "note": str(rec.get("note") or ""),
                "source": str(rec.get("source", "import")),
                "consumed_at": _finite(consumed) if consumed is not None else None,
                "created_at": _finite(rec["created_at"]),
            })

    parsed_usage: list[dict[str, Any]] = []
    if restore_usage:
        for u in _rows(data, "token_usage"):
            if version == _STATE_BUNDLE_VERSION and (
                any(key not in u for key in _USAGE_FIELDS) or any(key not in u for key in _USAGE_CONTEXT_FIELDS)
            ):
                raise ValueError("Token 用量记录不完整")
            eff_tok = _finite(u["effective_tokens"])
            if eff_tok < 0:
                raise ValueError("Token 用量不能为负数")
            parsed_usage.append({
                "ts": _finite(u["ts"]),
                "day_key": _nonempty(u, "day_key"),
                "role": str(u.get("role") or "main"),
                "model": str(u.get("model") or ""),
                "prompt_tokens": _count(u.get("prompt_tokens", 0)),
                "cached_tokens": _count(u.get("cached_tokens", 0)),
                "completion_tokens": _count(u.get("completion_tokens", 0)),
                "reasoning_tokens": _count(u.get("reasoning_tokens", 0)),
                "effective_tokens": eff_tok,
                "session_id": str(u.get("session_id") or ""),
                "wake_reason": str(u.get("wake_reason") or ""),
                "step_index": _count(u.get("step_index", 0)),
                "thinking_enabled": _flag(u.get("thinking_enabled", False)),
                "thinking_requested": _flag(u.get("thinking_requested", False)),
                "thinking_level": str(u.get("thinking_level") or ""),
                "thinking_scene": str(u.get("thinking_scene") or ""),
                "compact_chars": _count(u.get("compact_chars", 0)),
            })

    # ---------- 阶段 2：分批嵌入；在替换状态前单独记下本次真实消耗 ----------
    own_llm = reembed and llm_client is None
    llm = llm_client if llm_client is not None else (OpenAICompatibleLLMClient(cfg.llm) if reembed else None)
    own_db = db is None
    conn = db if db is not None else KatBotDB(cfg.db_path)
    try:
        if reembed and llm is not None and parsed_mems:
            if own_llm:
                engine = TokenEnergyEngine(
                    conn, cfg.energy, cfg.session, rhythm_cfg=cfg.rhythm, full_cfg=cfg
                )
                engine.bind_client(llm)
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
        with conn.atomic(immediate=True):
            if replace:
                conn.reset_memory_work(clear_sleep_queue=True)
                conn.clear_memories(active_only=not include_inactive)
                conn.clear_user_profiles()
                conn.clear_state_chat_interactions()
                if include_plans:
                    conn.clear_plans(pending_only=not include_inactive)
                if include_handoff:
                    conn.clear_handoff()
                if include_psyche:
                    for k in (*_PSYCHE_KEYS, "homeostasis"):
                        conn.delete_state(k)
                if include_roi:
                    conn.clear_roi_stats()
                if include_feeds:
                    conn.clear_token_feeds()

            for state_key, val in parsed_psyche:
                conn.set_state(state_key, val)
            restored_psyche = _validate_psyche(cfg, conn, now) if include_psyche and (replace or parsed_psyche) else None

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
                    use_count=pp["use_count"],
                    last_used_at=pp["last_used_at"],
                    idle_wakes=pp["idle_wakes"],
                    last_idle_counted_at=pp["last_idle_counted_at"],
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

            for ci in parsed_chat_interactions:
                conn.restore_state_chat_interaction(ci)

            imported_roi = 0
            for rs in parsed_roi:
                conn.upsert_roi_stat(rs)
                imported_roi += 1

            imported_feeds = _merge_feed_records(conn, parsed_feeds, replace=replace)
            imported_usage = (
                _merge_usage_records(
                    conn, parsed_usage, legacy=version != _STATE_BUNDLE_VERSION, replace=replace, now=time.time()
                )
                if restore_usage
                else 0
            )

        if app_state is not None and restored_psyche is not None:
            app_state.psyche.energy_engine._sent_ts = restored_psyche.energy_engine._sent_ts

        return {
            "memories": imported_mems,
            "plans": imported_plans,
            "handoff": imported_handoff,
            "profiles": imported_profiles,
            "psyche": len(parsed_psyche),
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
    include_usage: bool | None = None,
) -> dict[str, int]:
    """从 JSON 状态包文件导入或覆盖恢复声明范围。"""
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"导入文件不存在: {src}")
    data = json.loads(src.read_text(encoding="utf-8-sig"))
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
        with db.atomic(immediate=True):
            removed: dict[str, int] = {}
            if scope in ("ltm", "profiles", "plans", "memory_all", "all"):
                db.reset_memory_work(clear_sleep_queue=scope in ("memory_all", "all"))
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
                include_usage=getattr(args, "include_usage", None),
            )
        )
        print(
            f"导入完成 <- {args.input}（记忆 {res['memories']} 条，档案 {res['profiles']} 人，"
            f"计划 {res['plans']} 条，身心 {res['psyche']} 项，ROI {res['roi_stats']} 条，"
            f"投喂 {res['feeds']} 条，用量 {res['usage']} 条，交接={'已更新' if res['handoff'] else '无记录'}）"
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

    if action == "consolidate":
        from ..prompts.manager import PromptManager
        from .manager import BotState

        async def _run_cons() -> dict[str, Any]:
            db = KatBotDB(cfg.db_path)
            llm = OpenAICompatibleLLMClient(cfg.llm)
            try:
                prompts = PromptManager(cfg.prompts)
                state = BotState(cfg=cfg, db=db, llm=llm, prompts=prompts)
                force = not bool(getattr(args, "no_force", False))
                return await state.maybe_run_sleep_consolidation(force=force)
            finally:
                await llm.close()
                db.close()

        stats = asyncio.run(_run_cons())
        print(f"夜晚级全局记忆整理结果: {json.dumps(stats, ensure_ascii=False)}")
        return 0

    if action == "plans":
        from .manager import BotState
        from .plans import PlanStateManager

        sub_act = getattr(args, "plan_action", None) or "list"
        db = KatBotDB(cfg.db_path)
        llm = OpenAICompatibleLLMClient(cfg.llm) if sub_act == "promote" else None
        try:
            people = PeopleStateManager(db, cfg.profiles, cfg.bot)
            plans = PlanStateManager(db, cfg.memory, people=people)
            now = time.time()

            if sub_act == "list":
                items = plans.list_pending_sorted(limit=max(20, plans.max_items + 5), now=now)
                usage = plans.get_usage(items)
                print(
                    f"中期记忆板：{usage['count']}/{usage['max_items']} 条 · "
                    f"{usage['chars']}/{usage['max_total_chars']} 字"
                )
                if not items:
                    print("(当前为空)")
                    return 0
                for p in items:
                    s = plans.serialize_item(p, now)
                    tags = " ".join(f"@{nm}" for nm in s["person_names"])
                    tag_part = f" {tags}" if tags else ""
                    rev = " [待评估]" if s["needs_review"] else ""
                    print(
                        f"#{p.id} [{s['heat']}·{s['effective_priority']:.2f} | {p.priority_tier} | "
                        f"用×{max(p.use_count, p.boost_count)} | 闲×{p.idle_wakes}]{rev}{tag_part} {p.content}"
                    )
                return 0

            psyche = PsycheStateManager(db, cfg.rhythm, cfg.energy, cfg.session, full_cfg=cfg)
            long_term = (
                BotState(cfg=cfg, db=db, llm=llm).long_term
                if llm is not None
                else None
            )
            console = DeveloperConsoleManager(
                db=db, cfg=cfg, psyche=psyche, long_term=long_term, people=people, plans=plans
            )

            async def _run_plan_op() -> dict[str, Any]:
                if sub_act == "add":
                    return await console.mutate_plan(
                        op="add",
                        content=args.content,
                        priority=args.priority,
                        people=args.people,
                        chat_id=(args.chat_id or None),
                        delay_minutes=args.delay_minutes,
                        source="cli",
                    )
                if sub_act == "edit":
                    return await console.mutate_plan(
                        op="update",
                        plan_id=args.id,
                        content=args.content,
                        priority=args.priority,
                        people=(args.people if args.people is not None else ...),
                        delay_minutes=args.delay_minutes,
                        clear_due=bool(args.clear_due),
                        reset_decay=bool(args.reset_decay),
                        source="cli",
                    )
                if sub_act == "ping":
                    return await console.mutate_plan(op="ping", plan_id=args.id, source="cli")
                if sub_act == "promote":
                    return await console.mutate_plan(
                        op="promote", plan_id=args.id, category=args.category, source="cli"
                    )
                if sub_act == "drop":
                    return await console.mutate_plan(
                        op="delete", plan_id=args.id, hard_delete=bool(args.hard), source="cli"
                    )
                if sub_act == "clear":
                    return await console.mutate_plan(
                        op="clear", pending_only=not bool(args.clear_all), source="cli"
                    )
                raise ValueError(f"不支持的 plans 子命令: {sub_act}")

            try:
                res = asyncio.run(_run_plan_op())
            except ValueError as exc:
                print(f"操作失败: {exc}")
                return 1
            if "plan" in res:
                pl = res["plan"]
                extra = f" -> 长期记忆 #{res['memory_id']}" if "memory_id" in res else ""
                print(
                    f"操作 {sub_act} 成功：#{pl['id']} [{pl['heat']}·{pl['effective_priority']:.2f} | "
                    f"status={pl['status']}] {pl['content']}{extra}"
                )
            elif "cleared" in res:
                print(f"已清空 {res['cleared']} 条中期记忆（pending_only={res['pending_only']}）。")
            else:
                print(f"操作 {sub_act} 成功：#{res.get('plan_id')} (status={res.get('status')})")
            return 0
        finally:
            if llm is not None:
                asyncio.run(llm.close())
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
