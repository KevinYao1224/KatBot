"""开发者控制台与统一状态干预引擎（katbot.state.console）。

将原先分散的「投喂 Token」抽象为统一的开发者状态干预管道（DeveloperConsoleManager）：
1. 允许开发者通过 WebUI「调试台」或 CLI 手动修改任意内部状态数值：
   - 投喂 Token（`feed_tokens`，向后完全兼容旧接口与账本）；
   - 连续心情条与心情死区自适应系数（`adjust_mood`）；
   - Token 四池 ODE 余额、15 分钟防刷屏刹车与精力死区节奏乘子（`adjust_energy`）；
   - 长期记忆直接增/改/归档/删除（`mutate_memory`）；
   - 人物印象档案、好感度、熟络度、称呼与 `@` 惩罚清零（`adjust_profile`）；
   - 生物节律强切 `ACTIVE / RESTING / SLEEPING`（`adjust_rhythm`）；
   - 纯发送开发者 Console Message（`send_console_message`）。
2. 每一次干预均可独立选择：
   - 是否静默生效（`notify_ai=False`）或向 AI 下次唤醒注入 `console_message`（`notify_ai=True`）；
   - 所有操作统一落盘至 SQLite `console_events` 审计表，支持待感知队列撤销与历史回溯。
"""

from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING, Any

from ..config import KatBotConfig
from ..store.db import KatBotDB, tokenize_for_fts
from ..store.models import UserProfile
from ..utils import format_relative_time
from .psyche import RhythmState

if TYPE_CHECKING:
    from .long_term import LongTermMemoryState
    from .people import PeopleStateManager
    from .plans import PlanStateManager
    from .psyche import PsycheStateManager

logger = logging.getLogger(__name__)


class DeveloperConsoleManager:
    """开发者手动状态干预与 Console Message 统一管理器。"""

    def __init__(
        self,
        *,
        db: KatBotDB,
        cfg: KatBotConfig,
        psyche: PsycheStateManager,
        long_term: LongTermMemoryState | None = None,
        people: PeopleStateManager | None = None,
        plans: PlanStateManager | None = None,
    ) -> None:
        self._db = db
        self._cfg = cfg
        self._psyche = psyche
        self._long_term = long_term
        self._people = people
        self._plans = plans
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        """幂等创建 console_events 审计与消息队列表（不依赖旧库迁移时机）。"""
        self._db._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS console_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                action TEXT NOT NULL,
                changes_json TEXT NOT NULL DEFAULT '{}',
                console_message TEXT NOT NULL DEFAULT '',
                notify_ai INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL DEFAULT 'webui',
                created_at REAL NOT NULL,
                consumed_at REAL
            );
            CREATE INDEX IF NOT EXISTS idx_console_events_pending
                ON console_events(notify_ai, consumed_at, created_at);
            CREATE INDEX IF NOT EXISTS idx_console_events_created
                ON console_events(created_at DESC);
            """
        )
        self._db._conn.commit()

    # ------------------------------------------------------------------
    # console_events 底层读写与队列管理
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_event(row: Any) -> dict[str, Any]:
        try:
            changes = json.loads(row["changes_json"] or "{}")
        except json.JSONDecodeError:
            changes = {}
        return {
            "id": int(row["id"]),
            "action": str(row["action"]),
            "changes": changes if isinstance(changes, dict) else {},
            "console_message": str(row["console_message"] or ""),
            "notify_ai": bool(row["notify_ai"]),
            "source": str(row["source"] or "webui"),
            "created_at": float(row["created_at"]),
            "consumed_at": float(row["consumed_at"]) if row["consumed_at"] is not None else None,
        }

    def record_event(
        self,
        *,
        action: str,
        changes: dict[str, Any],
        notify_ai: bool = False,
        console_message: str = "",
        source: str = "webui",
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = now if now is not None else time.time()
        msg = (console_message or "").strip()[:1200]
        should_notify = bool(notify_ai and msg)
        cur = self._db._conn.execute(
            """
            INSERT INTO console_events (
                action, changes_json, console_message, notify_ai, source, created_at, consumed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                str(action),
                json.dumps(changes, ensure_ascii=False),
                msg,
                1 if should_notify else 0,
                str(source or "webui"),
                ts,
            ),
        )
        self._db._conn.commit()
        return {
            "id": int(cur.lastrowid),
            "action": str(action),
            "changes": changes,
            "console_message": msg,
            "notify_ai": should_notify,
            "source": str(source or "webui"),
            "created_at": ts,
            "consumed_at": None,
        }

    def list_pending_events(self, limit: int = 30) -> list[dict[str, Any]]:
        rows = self._db._conn.execute(
            """
            SELECT * FROM console_events
            WHERE notify_ai = 1 AND consumed_at IS NULL
            ORDER BY created_at ASC, id ASC
            LIMIT ?
            """,
            (max(1, min(100, int(limit))),),
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def list_recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._db._conn.execute(
            """
            SELECT * FROM console_events
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (max(1, min(200, int(limit))),),
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def dismiss_pending_event(self, event_id: int, now: float | None = None) -> bool:
        """撤销一条尚未被 AI 看到的待发送 Console Message（标记为已消费但不删审计日志）。"""
        ts = now if now is not None else time.time()
        cur = self._db._conn.execute(
            "UPDATE console_events SET consumed_at = ? WHERE id = ? AND consumed_at IS NULL",
            (ts, int(event_id)),
        )
        self._db._conn.commit()
        return cur.rowcount > 0

    def consume_pending_for_wake(
        self, now: float | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """原子消费本次唤醒待送达的全部 console_events 与遗留未关联 token_feeds。"""
        ts = now if now is not None else time.time()
        events = self.list_pending_events(limit=30)
        if events:
            ids = [int(e["id"]) for e in events]
            placeholders = ",".join("?" for _ in ids)
            self._db._conn.execute(
                f"UPDATE console_events SET consumed_at = ? WHERE id IN ({placeholders})",
                [ts, *ids],
            )
            self._db._conn.commit()

        # 同时消费 token_feeds（兼容旧路径或独立 CLI 写入），去重已由 console_events 承载的 feed_id
        feeds = self._psyche.consume_pending_feeds(ts)
        linked_feed_ids = {
            int(e["changes"]["feed_id"])
            for e in events
            if e["action"] == "token_feed" and isinstance(e["changes"].get("feed_id"), int)
        }
        unlinked_feeds = [f for f in feeds if int(f.get("id") or 0) not in linked_feed_ids]
        return events, unlinked_feeds

    def peek_pending_for_wake(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """只读预览待送达的 console_events 与遗留未关联 token_feeds。"""
        events = self.list_pending_events(limit=30)
        feeds = self._psyche.list_pending_feeds()
        linked_feed_ids = {
            int(e["changes"]["feed_id"])
            for e in events
            if e["action"] == "token_feed" and isinstance(e["changes"].get("feed_id"), int)
        }
        unlinked_feeds = [f for f in feeds if int(f.get("id") or 0) not in linked_feed_ids]
        return events, unlinked_feeds

    @staticmethod
    def format_wake_section(
        events: list[dict[str, Any]],
        legacy_feeds: list[dict[str, Any]] | None = None,
        now: float | None = None,
    ) -> str:
        """将待消费的开发者投喂与 Console Message 渲染为模型醒来可见的自然段。"""
        ts = now if now is not None else time.time()
        feed_lines: list[str] = []
        console_lines: list[str] = []

        for e in events:
            rel = format_relative_time(float(e["created_at"]), ts)
            if e["action"] == "token_feed":
                feed_lines.append(f"- ({rel}) {e['console_message']}")
            else:
                console_lines.append(f"- ({rel}) {e['console_message']}")

        for f in legacy_feeds or []:
            rel = format_relative_time(float(f["created_at"]), ts)
            note_part = f"（开发者留言：{f['note']}）" if f.get("note") else ""
            feed_lines.append(
                f"- ({rel}) 开发者给你投喂了 +{int(f['amount']):,} 等效 Token{note_part}，"
                f"今日精力上限提升了，心情变好了 (+{float(f['mood_bonus']):.1f})！"
            )

        blocks: list[str] = []
        if feed_lines:
            blocks.append("【收到开发者的特殊投喂】\n" + "\n".join(feed_lines))
        if console_lines:
            blocks.append(
                "【来自开发者控制台的消息 (Console Message)】\n" + "\n".join(console_lines)
            )
        return "\n\n".join(blocks)

    # ------------------------------------------------------------------
    # 干预 1：投喂 Token（统一收口原有 feed_tokens 流程）
    # ------------------------------------------------------------------

    def feed_tokens(
        self,
        amount: int,
        *,
        note: str = "",
        source: str = "webui",
        notify_ai: bool = True,
        console_message: str = "",
        now: float | None = None,
    ) -> dict[str, Any]:
        """开发者投喂 Token：提高当日/本月额度 + 小幅增心情 + 走统一 console_events 通道通知 AI。"""
        ts = now if now is not None else time.time()
        res = self._psyche.feed_tokens(amount, note=note, source=source, now=ts)
        f = res["feed"]
        if not notify_ai:
            # 静默投喂：同步将 token_feeds 标为已消费，避免 legacy 通道重复提醒
            self._db.mark_feeds_consumed([int(f["id"])], now=ts)
        msg = (console_message or "").strip()
        if notify_ai and not msg:
            note_part = f"（开发者留言：{f['note']}）" if f.get("note") else ""
            msg = (
                f"开发者给你投喂了 +{int(f['amount']):,} 等效 Token{note_part}，"
                f"今日精力上限提升了，心情变好了 (+{float(f['mood_bonus']):.1f})！"
            )
        ev = self.record_event(
            action="token_feed",
            changes={
                "feed_id": int(f["id"]),
                "amount": int(f["amount"]),
                "mood_bonus": float(f["mood_bonus"]),
                "note": str(f.get("note") or ""),
                "mood_after": res["mood"]["score"],
                "energy_after_pct": res["energy"]["energy_pct"],
            },
            notify_ai=notify_ai,
            console_message=msg,
            source=source,
            now=ts,
        )
        return {**res, "event": ev}

    # ------------------------------------------------------------------
    # 干预 2：心情与心情死区自适应系数手动调整
    # ------------------------------------------------------------------

    def adjust_mood(
        self,
        *,
        score: float | None = None,
        delta: float | None = None,
        long_ema: float | None = None,
        pos_gain: float | None = None,
        neg_gain: float | None = None,
        delta_bias: float | None = None,
        last_vibe: str | None = None,
        notify_ai: bool = False,
        console_message: str = "",
        source: str = "webui",
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = now if now is not None else time.time()
        before = self._psyche.mood.evaluate(ts)

        new_score = before.score
        if score is not None:
            new_score = float(score)
        elif delta is not None:
            new_score = before.score + float(delta)
        new_score = round(max(0.0, min(100.0, new_score)), 1)

        new_ema = (
            round(max(0.0, min(100.0, float(long_ema))), 2)
            if long_ema is not None
            else before.long_ema
        )
        new_pos = (
            round(max(0.45, min(1.65, float(pos_gain))), 3)
            if pos_gain is not None
            else before.pos_gain
        )
        new_neg = (
            round(max(0.45, min(1.65, float(neg_gain))), 3)
            if neg_gain is not None
            else before.neg_gain
        )
        new_bias = (
            round(max(-4.0, min(4.0, float(delta_bias))), 2)
            if delta_bias is not None
            else before.delta_bias
        )
        vibe = (last_vibe or "console").strip()[:32]

        self._db.set_state(
            "mood",
            {
                "score": new_score,
                "last_vibe": vibe,
                "updated_at": ts,
                "long_ema": new_ema,
                "pos_gain": new_pos,
                "neg_gain": new_neg,
                "delta_bias": new_bias,
            },
        )
        after = self._psyche.mood.evaluate(ts)
        changes = {
            "score": {"before": before.score, "after": after.score},
            "long_ema": {"before": before.long_ema, "after": after.long_ema},
            "pos_gain": {"before": before.pos_gain, "after": after.pos_gain},
            "neg_gain": {"before": before.neg_gain, "after": after.neg_gain},
            "delta_bias": {"before": before.delta_bias, "after": after.delta_bias},
        }
        msg = (console_message or "").strip()
        if notify_ai and not msg:
            msg = f"开发者手动调整了你的心情状态：{before.score:.1f} → {after.score:.1f}（{after.label}）。"
        ev = self.record_event(
            action="mood_adjust",
            changes=changes,
            notify_ai=notify_ai,
            console_message=msg,
            source=source,
            now=ts,
        )
        return {
            "mood": {
                "score": after.score,
                "label": after.label,
                "long_ema": after.long_ema,
                "deadband_zone": after.deadband_zone,
                "pos_gain": after.pos_gain,
                "neg_gain": after.neg_gain,
                "delta_bias": after.delta_bias,
            },
            "event": ev,
        }

    # ------------------------------------------------------------------
    # 干预 3：拟人社交电量、5h/月财务偏置、充能锁与在线单耗自校准手动调整
    # ------------------------------------------------------------------

    def adjust_energy(
        self,
        *,
        mode: str = "percent",  # "percent" | "set" | "delta"
        battery_pct: float | None = None,
        window_5h_val: float | None = None,
        hour_val: float | None = None,
        day_val: float | None = None,
        week_val: float | None = None,
        month_val: float | None = None,
        refill_all: bool = False,
        clear_chatter: bool = False,
        recharging: bool | None = None,
        window_cooldown: bool | None = None,
        reset_calibration: bool = False,
        energy_ema: float | None = None,
        tick_pace_mult: float | None = None,
        at_willingness_mult: float | None = None,
        proactive_pace_mult: float | None = None,
        notify_ai: bool = False,
        console_message: str = "",
        source: str = "webui",
        now: float | None = None,
    ) -> dict[str, Any]:
        _ = (week_val, energy_ema, tick_pace_mult, at_willingness_mult, proactive_pace_mult)
        ts = now if now is not None else time.time()
        eng = self._psyche.energy_engine
        before_e = eng.evaluate(ts)

        # 向后兼容旧字段映射：hour_val -> battery_pct（percent/delta）或 window_5h_val；day_val -> window_5h_val
        mode_norm = (mode or "percent").strip().lower()
        eff_battery = battery_pct
        eff_5h = window_5h_val
        if eff_battery is None and hour_val is not None:
            if mode_norm in ("percent", "delta") and abs(float(hour_val)) <= 100.0:
                eff_battery = float(hour_val)
            else:
                eff_5h = float(hour_val)
        if eff_5h is None and day_val is not None:
            eff_5h = float(day_val)

        after_e = eng.adjust_state(
            battery_pct=eff_battery,
            window_5h_val=eff_5h,
            month_val=month_val,
            mode=mode_norm,
            refill_all=refill_all,
            recharging=recharging,
            window_cooldown=window_cooldown,
            clear_chatter=clear_chatter,
            reset_calibration=reset_calibration,
            now=ts,
        )
        after_ea = self._psyche.energy_pace.evaluate(ts)

        changes = {
            "mode": "refill_all" if refill_all else mode_norm,
            "energy_pct": {"before": before_e.energy_pct, "after": after_e.energy_pct},
            "battery_pct": {"before": before_e.battery_pct, "after": after_e.battery_pct},
            "window_5h_pct": {"before": before_e.window_5h_pct, "after": after_e.window_5h_pct},
            "remaining_5h": {"before": round(before_e.remaining_5h, 1), "after": round(after_e.remaining_5h, 1)},
            "remaining_month": {"before": round(before_e.remaining_month, 1), "after": round(after_e.remaining_month, 1)},
            "clear_chatter": clear_chatter,
            "reset_calibration": reset_calibration,
        }
        msg = (console_message or "").strip()
        if notify_ai and not msg:
            msg = (
                f"开发者手动调整了你的精力状态：社交电量 {before_e.battery_pct:.0f}% → "
                f"{after_e.battery_pct:.0f}%（5h窗口 {after_e.window_5h_pct:.0f}% / 月健康度 {after_e.month_health * 100:.0f}%）。"
            )
        ev = self.record_event(
            action="energy_adjust",
            changes=changes,
            notify_ai=notify_ai,
            console_message=msg,
            source=source,
            now=ts,
        )
        return {
            "energy": {
                "energy_pct": after_e.energy_pct,
                "battery_pct": after_e.battery_pct,
                "tier": after_e.tier,
                "window_5h_pct": after_e.window_5h_pct,
                "remaining_5h": after_e.remaining_5h,
                "window_5h_budget": after_e.window_5h_budget,
                "window_5h_cooldown": after_e.window_5h_cooldown,
                "month_health": after_e.month_health,
                "recharging": after_e.recharging,
                "recharge_reason": after_e.recharge_reason,
                "hour_energy_pct": after_e.hour_energy_pct,
                "day_energy_pct": after_e.day_energy_pct,
                "week_energy_pct": after_e.week_energy_pct,
                "month_energy_pct": after_e.month_energy_pct,
                "remaining_hour": after_e.remaining_hour,
                "remaining_today": after_e.remaining_today,
                "remaining_week": after_e.remaining_week,
                "remaining_month": after_e.remaining_month,
                "msgs_15m": after_e.msgs_15m,
                "calibration": after_e.calibration.to_dict(),
            },
            "energy_adaptive": {
                "energy_ema": after_ea.energy_ema,
                "deadband_zone": after_ea.deadband_zone,
                "tick_pace_mult": after_ea.tick_pace_mult,
                "at_willingness_mult": after_ea.at_willingness_mult,
                "proactive_pace_mult": after_ea.proactive_pace_mult,
            },
            "event": ev,
        }

    # ------------------------------------------------------------------
    # 干预 4：长期记忆直接增 / 改 / 归档 / 失效 / 删除
    # ------------------------------------------------------------------

    async def mutate_memory(
        self,
        *,
        op: str,  # "add" | "update" | "delete"
        memory_id: int | None = None,
        scope_type: str = "self",
        scope_id: str = "global",
        category: str = "fact",
        content: str | None = None,
        keywords: str | None = None,
        importance: float | None = None,
        confidence: float | None = None,
        status: str | None = None,
        hard_delete: bool = False,
        notify_ai: bool = False,
        console_message: str = "",
        source: str = "webui",
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = now if now is not None else time.time()
        op_norm = (op or "").strip().lower()

        if op_norm == "add":
            clean_content = (content or "").strip()
            if not clean_content:
                raise ValueError("新增记忆的 content 不能为空")
            sc_type = scope_type if scope_type in ("user", "group", "self") else "self"
            sc_id = (scope_id or "global").strip() or "global"
            cat = category if category in ("fact", "preference", "episode", "meme", "relation") else "fact"
            kw = (keywords or "").strip()
            imp = max(0.05, min(1.0, float(importance if importance is not None else 0.7)))
            conf = max(0.05, min(1.0, float(confidence if confidence is not None else 0.9)))

            if self._long_term is not None:
                item = await self._long_term.anote_impression(
                    content=clean_content,
                    scope_type=sc_type,
                    scope_id=sc_id,
                    category=cat,
                    keywords=kw,
                    importance=imp,
                    confidence=conf,
                )
            else:
                from ..store.models import MemoryItem

                item = self._db.add_memory(
                    MemoryItem(
                        scope_type=sc_type,
                        scope_id=sc_id,
                        category=cat,
                        content=clean_content,
                        keywords=kw,
                        importance=imp,
                        confidence=conf,
                    )
                )
            changes = {
                "op": "add",
                "memory_id": item.id,
                "scope": f"{item.scope_type}:{item.scope_id}",
                "category": item.category,
                "content": item.content,
            }
            msg = (console_message or "").strip()
            if notify_ai and not msg:
                msg = f"开发者为你补充了一条长期记忆（#{item.id}）：{item.content}"
            ev = self.record_event(
                action="memory_add",
                changes=changes,
                notify_ai=notify_ai,
                console_message=msg,
                source=source,
                now=ts,
            )
            return {"memory_id": item.id, "content": item.content, "status": item.status, "event": ev}

        if memory_id is None or int(memory_id) <= 0:
            raise ValueError("修改或删除记忆时必须提供有效的 memory_id")
        mid = int(memory_id)
        existing = self._db.get_memory(mid)
        if existing is None:
            raise ValueError(f"未找到记忆 #{mid}")

        if op_norm == "delete":
            if hard_delete:
                self._db._conn.execute("DELETE FROM memories WHERE id = ?", (mid,))
                self._db._conn.commit()
                new_status = "deleted"
            else:
                self._db.update_memory(mid, status="invalidated")
                new_status = "invalidated"
            changes = {
                "op": "delete",
                "hard_delete": bool(hard_delete),
                "memory_id": mid,
                "content_before": existing.content,
                "status_after": new_status,
            }
            msg = (console_message or "").strip()
            if notify_ai and not msg:
                msg = f"开发者移除/作废了你的旧记忆 #{mid}（原内容：{existing.content[:60]}）。"
            ev = self.record_event(
                action="memory_delete",
                changes=changes,
                notify_ai=notify_ai,
                console_message=msg,
                source=source,
                now=ts,
            )
            return {"memory_id": mid, "status": new_status, "event": ev}

        if op_norm == "update":
            new_content = content.strip() if content is not None and content.strip() else existing.content
            new_kw = keywords.strip() if keywords is not None else existing.keywords
            new_imp = (
                max(0.05, min(1.0, float(importance)))
                if importance is not None
                else existing.importance
            )
            new_conf = (
                max(0.05, min(1.0, float(confidence)))
                if confidence is not None
                else existing.confidence
            )
            new_status = (
                status
                if status in ("active", "archived", "invalidated")
                else existing.status
            )

            emb_vec: list[float] | None = None
            if (
                self._long_term is not None
                and (new_content != existing.content or new_kw != existing.keywords)
            ):
                try:
                    emb_vec = await self._long_term._embed_single(f"{new_content} {new_kw}".strip())
                except Exception:
                    emb_vec = None

            self._db.update_memory(
                mid,
                content=new_content,
                keywords=new_kw,
                importance=new_imp,
                confidence=new_conf,
                status=new_status,
                embedding=emb_vec,
            )
            # 若仅修改 keywords 未改 content，也确保 search_tokens 同步更新
            if new_kw != existing.keywords or new_content != existing.content:
                self._db._conn.execute(
                    "UPDATE memories SET search_tokens = ? WHERE id = ?",
                    (tokenize_for_fts(f"{new_content} {new_kw}"), mid),
                )
                self._db._conn.commit()

            changes = {
                "op": "update",
                "memory_id": mid,
                "content": {"before": existing.content, "after": new_content},
                "status": {"before": existing.status, "after": new_status},
                "importance": {"before": existing.importance, "after": new_imp},
            }
            msg = (console_message or "").strip()
            if notify_ai and not msg:
                msg = f"开发者修订了你的长期记忆 #{mid}：{new_content}"
            ev = self.record_event(
                action="memory_update",
                changes=changes,
                notify_ai=notify_ai,
                console_message=msg,
                source=source,
                now=ts,
            )
            return {
                "memory_id": mid,
                "content": new_content,
                "status": new_status,
                "importance": new_imp,
                "event": ev,
            }

        raise ValueError(f"不支持的记忆操作 op='{op}'（仅支持 add / update / delete）")

    # ------------------------------------------------------------------
    # 干预 5：人物印象档案与好感度手动调整
    # ------------------------------------------------------------------

    def adjust_profile(
        self,
        *,
        user_id: str,
        affinity: float | None = None,
        affinity_delta: float | None = None,
        familiarity: str | None = None,
        impression: str | None = None,
        canonical_name: str | None = None,
        clear_at_penalties: bool = False,
        notify_ai: bool = False,
        console_message: str = "",
        source: str = "webui",
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = now if now is not None else time.time()
        uid = str(user_id or "").strip()
        if not uid:
            raise ValueError("必须指定 user_id")
        prof = self._db.get_user_profile(uid)
        if prof is None:
            prof = self._db.find_user_profile(uid)
        if prof is None:
            raise ValueError(f"未找到用户档案: {uid}")

        before_aff = prof.affinity
        before_fam = prof.familiarity
        before_imp = prof.impression
        before_name = prof.canonical_name

        if canonical_name is not None and canonical_name.strip():
            cleaned = KatBotDB.sanitize_canonical_name(canonical_name)
            if not cleaned:
                raise ValueError("固定称呼不能为空或非法字符")
            if self._db.is_canonical_name_taken(cleaned, exclude_user_id=prof.user_id):
                raise ValueError(f"称呼「{cleaned}」已被另一位群友占用")
            if prof.canonical_name and prof.canonical_name not in prof.aliases:
                prof.aliases.append(prof.canonical_name)
            if cleaned not in prof.aliases:
                prof.aliases.append(cleaned)
            prof.aliases = prof.aliases[-12:]
            prof.canonical_name = cleaned

        if affinity is not None:
            prof.affinity = round(max(-1.0, min(1.0, float(affinity))), 3)
        elif affinity_delta is not None:
            prof.affinity = round(max(-1.0, min(1.0, prof.affinity + float(affinity_delta))), 3)

        if familiarity in ("陌生", "眼熟", "熟络", "开发者"):
            prof.familiarity = familiarity
        if impression is not None:
            prof.impression = impression.strip()[:200]
        if clear_at_penalties:
            prof.at_attempt_ts = []
            prof.at_success_ts = []

        prof.updated_at = ts
        self._db.upsert_user_profile(prof)

        changes = {
            "user_id": prof.user_id,
            "canonical_name": {"before": before_name, "after": prof.canonical_name},
            "affinity": {"before": before_aff, "after": prof.affinity},
            "familiarity": {"before": before_fam, "after": prof.familiarity},
            "impression_changed": prof.impression != before_imp,
            "clear_at_penalties": clear_at_penalties,
        }
        msg = (console_message or "").strip()
        if notify_ai and not msg:
            msg = (
                f"开发者手动调整了你对【{prof.canonical_name or prof.user_id}】的档案"
                f"（好感 {before_aff:+.2f} → {prof.affinity:+.2f}，熟络度 {prof.familiarity}）。"
            )
        ev = self.record_event(
            action="profile_adjust",
            changes=changes,
            notify_ai=notify_ai,
            console_message=msg,
            source=source,
            now=ts,
        )
        return {
            "profile": {
                "user_id": prof.user_id,
                "canonical_name": prof.canonical_name,
                "familiarity": prof.familiarity,
                "affinity": prof.affinity,
                "impression": prof.impression,
            },
            "event": ev,
        }

    # ------------------------------------------------------------------
    # 干预 6：生物节律强切（ACTIVE / RESTING / SLEEPING）
    # ------------------------------------------------------------------

    def adjust_rhythm(
        self,
        *,
        target_state: str,
        notify_ai: bool = False,
        console_message: str = "",
        source: str = "webui",
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = now if now is not None else time.time()
        rhythm = self._psyche.rhythm
        before_state = rhythm.state.value
        key = (target_state or "").strip().lower()
        mapping = {
            "active": RhythmState.ACTIVE,
            "resting": RhythmState.RESTING,
            "rest": RhythmState.RESTING,
            "sleeping": RhythmState.SLEEPING,
            "sleep": RhythmState.SLEEPING,
        }
        if key not in mapping:
            raise ValueError("target_state 仅支持 active / resting / sleeping")
        new_st = mapping[key]
        planner = self._psyche.energy_engine.planner
        planner_on = bool(getattr(self._cfg.energy, "planner_enabled", True) and planner is not None)
        st_bat = self._psyche.energy_engine._load_battery(ts)
        if new_st == RhythmState.ACTIVE:
            if planner_on and planner is not None:
                bout = planner.start_active_bout(
                    ts, source="console", month_offset=st_bat.month_offset, force=True
                )
                if bout is None:
                    raise ValueError("本月预算已耗尽，无法切入 ACTIVE 活跃状态")
            rhythm.state = new_st
            rhythm._one_shot_override_sec = None
            rhythm.active_since = ts
            rhythm.last_interaction_at = ts
        else:
            rhythm.state = new_st
            rhythm._one_shot_override_sec = None
            rhythm.active_since = 0.0
            if planner is not None:
                planner.end_active_bout(ts, month_offset=st_bat.month_offset)

        changes = {"rhythm": {"before": before_state, "after": new_st.value}}
        msg = (console_message or "").strip()
        if notify_ai and not msg:
            msg = f"开发者手动将你的节律状态切换为 {new_st.value.upper()}。"
        ev = self.record_event(
            action="rhythm_adjust",
            changes=changes,
            notify_ai=notify_ai,
            console_message=msg,
            source=source,
            now=ts,
        )
        return {"rhythm_state": new_st.value, "state_label": rhythm.state_label(), "event": ev}

    # ------------------------------------------------------------------
    # 干预 7：纯发送开发者 Console Message
    # ------------------------------------------------------------------

    def send_console_message(
        self,
        message: str,
        *,
        source: str = "webui",
        now: float | None = None,
    ) -> dict[str, Any]:
        clean = (message or "").strip()
        if not clean:
            raise ValueError("console_message 不能为空")
        ev = self.record_event(
            action="console_message",
            changes={"message_len": len(clean)},
            notify_ai=True,
            console_message=clean,
            source=source,
            now=now,
        )
        return {"event": ev}

    # ------------------------------------------------------------------
    # 干预 8：手动管理中期记忆板（新增 / 编辑 / 轻续命 / 续火 / 沉淀长期 / 删除 / 清空）
    # ------------------------------------------------------------------

    async def mutate_plan(
        self,
        *,
        op: str,
        plan_id: int | None = None,
        content: str | None = None,
        priority: Any = None,
        people: Any = ...,
        chat_id: Any = ...,
        delay_minutes: float | None = None,
        due_at: Any = ...,
        clear_due: bool = False,
        reset_decay: bool = False,
        reset_idle: bool = False,
        category: str = "",
        hard_delete: bool = False,
        pending_only: bool = True,
        notify_ai: bool = False,
        console_message: str = "",
        source: str = "webui",
        now: float | None = None,
    ) -> dict[str, Any]:
        if self._plans is None:
            raise ValueError("中期记忆板管理器未初始化")
        ts = now if now is not None else time.time()
        action = (op or "").strip().lower()

        if action == "add":
            text = (content or "").strip()
            if not text:
                raise ValueError("新增中期记忆必须填写 content")
            ok, detail, item = self._plans.add_note(
                text,
                delay_minutes=delay_minutes,
                due_at=(None if due_at is ... else due_at),
                chat_id=(None if chat_id is ... else (str(chat_id).strip() or None)),
                priority=priority if priority not in (None, "") else "mid",
                people=(None if people is ... else people),
                strict_length=False,
                now=ts,
            )
            if not ok or item is None:
                raise ValueError(detail or "新增中期记忆失败")
            msg = (console_message or "").strip()
            if notify_ai and not msg:
                msg = f"开发者在你的中期记忆板新增了 #{item.id}：{item.content}"
            ev = self.record_event(
                action="plan_add",
                changes={"op": "add", "plan_id": item.id, "content": item.content, "priority": item.priority_tier},
                notify_ai=notify_ai,
                console_message=msg,
                source=source,
                now=ts,
            )
            return {"plan": self._plans.serialize_item(item, ts), "detail": detail, "event": ev}

        if action == "clear":
            cleared = self._db.clear_plans(pending_only=bool(pending_only))
            msg = (console_message or "").strip()
            if notify_ai and not msg:
                msg = f"开发者清空了你的中期记忆板（共移除 {cleared} 条）。"
            ev = self.record_event(
                action="plan_clear",
                changes={"op": "clear", "pending_only": bool(pending_only), "cleared": cleared},
                notify_ai=notify_ai,
                console_message=msg,
                source=source,
                now=ts,
            )
            return {"cleared": cleared, "pending_only": bool(pending_only), "event": ev}

        if plan_id is None or int(plan_id) <= 0:
            raise ValueError("必须指定有效的 plan_id")
        pid = int(plan_id)
        existing = self._plans.get_item(pid)
        if existing is None:
            raise ValueError(f"未找到中期记忆 #{pid}")

        if action == "update":
            updated = self._plans.edit_note(
                pid,
                content=content,
                priority=priority,
                people=people,
                chat_id=chat_id,
                due_at=due_at,
                delay_minutes=delay_minutes,
                clear_due=clear_due,
                reset_decay=reset_decay,
                reset_idle=reset_idle,
                now=ts,
            )
            if updated is None:
                raise ValueError(f"未找到中期记忆 #{pid}")
            msg = (console_message or "").strip()
            if notify_ai and not msg:
                msg = f"开发者修订了你的中期记忆 #{pid}：{updated.content}"
            ev = self.record_event(
                action="plan_update",
                changes={
                    "op": "update",
                    "plan_id": pid,
                    "content": {"before": existing.content, "after": updated.content},
                    "priority": {"before": existing.priority_tier, "after": updated.priority_tier},
                },
                notify_ai=notify_ai,
                console_message=msg,
                source=source,
                now=ts,
            )
            return {"plan": self._plans.serialize_item(updated, ts), "event": ev}

        if action == "ping":
            updated = self._plans.ping_note(pid, now=ts, passive=False)
            if updated is None:
                raise ValueError(f"中期记忆 #{pid} 当前不是活跃状态，无法续命")
            msg = (console_message or "").strip()
            if notify_ai and not msg:
                msg = f"开发者为你的中期记忆 #{pid} 续了命：{updated.content}"
            ev = self.record_event(
                action="plan_ping",
                changes={"op": "ping", "plan_id": pid, "use_count": updated.use_count},
                notify_ai=notify_ai,
                console_message=msg,
                source=source,
                now=ts,
            )
            return {"plan": self._plans.serialize_item(updated, ts), "event": ev}

        if action == "boost":
            updated = self._plans.boost_note(pid, priority=priority, now=ts)
            if updated is None:
                raise ValueError(f"中期记忆 #{pid} 当前不是活跃状态，无法续火")
            msg = (console_message or "").strip()
            if notify_ai and not msg:
                msg = f"开发者重置了你的中期记忆 #{pid} 衰减：{updated.content}"
            ev = self.record_event(
                action="plan_boost",
                changes={"op": "boost", "plan_id": pid, "boost_count": updated.boost_count, "priority": updated.priority_tier},
                notify_ai=notify_ai,
                console_message=msg,
                source=source,
                now=ts,
            )
            return {"plan": self._plans.serialize_item(updated, ts), "event": ev}

        if action == "promote":
            if self._long_term is None:
                raise ValueError("长期记忆管理器未初始化")
            mem = await self._long_term.promote_midterm_item(
                existing,
                category=category,
                now=ts,
            )
            if mem is None:
                raise ValueError(f"中期记忆 #{pid} 转入长期记忆失败")
            updated = self._plans.mark_promoted_to_ltm(pid, remove_from_board=True, now=ts)
            msg = (console_message or "").strip()
            if notify_ai and not msg:
                msg = f"开发者将你的中期记忆 #{pid} 沉淀为长期记忆 #{mem.id}：{existing.content}"
            ev = self.record_event(
                action="plan_promote",
                changes={"op": "promote", "plan_id": pid, "memory_id": mem.id, "content": existing.content},
                notify_ai=notify_ai,
                console_message=msg,
                source=source,
                now=ts,
            )
            return {
                "plan": self._plans.serialize_item(updated or existing, ts),
                "memory_id": mem.id,
                "event": ev,
            }

        if action == "delete":
            if hard_delete:
                self._plans.delete_note(pid)
                final_status = "deleted"
            else:
                self._plans.remove_note(pid, status="done")
                final_status = "done"
            msg = (console_message or "").strip()
            if notify_ai and not msg:
                msg = f"开发者从你的中期记忆板移除了 #{pid}：{existing.content}"
            ev = self.record_event(
                action="plan_delete",
                changes={"op": "delete", "plan_id": pid, "hard_delete": bool(hard_delete), "content": existing.content},
                notify_ai=notify_ai,
                console_message=msg,
                source=source,
                now=ts,
            )
            return {"plan_id": pid, "status": final_status, "event": ev}

        raise ValueError(
            f"不支持的中期记忆操作 op='{op}'（仅支持 add / update / ping / boost / promote / delete / clear）"
        )
