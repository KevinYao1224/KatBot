"""[状态域 3] 优先级衰减中期记忆池（PlanStateManager / MidTermBoardManager）。

定位：位于「短期交接（上轮摘要+原话尾巴）」与「长期记忆库（按需 RAG）」之间的**中期工作记忆池**（默认 8 条 / 320 字）。
v1.11.0 重构核心机制：
1. **三档优先级 + 快速时间衰减**：
   - `low`(0.45, 半衰期 18h) / `mid`(0.72, 半衰期 36h) / `high`(1.00, 半衰期 60h)，衰减节奏远快于长期记忆；
   - 每次醒来按实时衰减后的有效优先级降序呈现，附带热度标签（高/中/低）、驻留时长、续火次数与关联人物 `@唯一称呼`；
2. **满额自动淘汰最低优先级（0 额外步数）**：
   - 写入新条目时无需先删再写；若满条数或满字数，程序自动淘汰有效优先级最低的旧条目（未到点的定时提醒享 `+0.35` 保护）；
   - 高相似度（Jaccard >= 0.75）近似重复写入自动就地合并续火，防止同话题占坑；
3. **重置/续火（boost）与双条件自动晋升长期记忆**：
   - 模型在 `close_session` / `send_message(..., and_close=true)` 中通过 `notes` 参数顺手新增、续火或移除条目（0 额外 Tool Call）；
   - 满足「久留且仍保热（默认 ≥36h 且有效优先级 ≥0.42）」或「被主动续火 ≥2 次且驻留 ≥12h」的条目自动晋升进长期记忆（保留全部人物标签、混合去重防重复）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..config import MemoryConfig
from ..store.db import KatBotDB, tokenize_for_fts
from ..store.models import PlanItem
from ..utils import format_relative_time

if TYPE_CHECKING:
    from .people import PeopleStateManager

_TIER_BASE_PRIORITY: dict[str, float] = {
    "low": 0.45,
    "mid": 0.72,
    "high": 1.00,
}

_TIER_ALIASES: dict[str, str] = {
    "low": "low",
    "l": "low",
    "低": "low",
    "淡": "low",
    "mid": "mid",
    "medium": "mid",
    "m": "mid",
    "normal": "mid",
    "中": "mid",
    "温": "mid",
    "high": "high",
    "h": "high",
    "高": "high",
    "热": "high",
}


def normalize_priority(raw: Any, default: str = "mid") -> tuple[str, float]:
    """将 'low'/'mid'/'high' 或 0~1 数值规范化为 (priority_tier, base_priority)。"""
    if raw is None or raw == "":
        tier = default if default in _TIER_BASE_PRIORITY else "mid"
        return tier, _TIER_BASE_PRIORITY[tier]
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = max(0.20, min(1.00, float(raw)))
        if val <= 0.55:
            return "low", round(val, 3)
        if val <= 0.85:
            return "mid", round(val, 3)
        return "high", round(val, 3)
    s = str(raw).strip().lower()
    if s in _TIER_ALIASES:
        tier = _TIER_ALIASES[s]
        return tier, _TIER_BASE_PRIORITY[tier]
    try:
        val = max(0.20, min(1.00, float(s)))
        if val <= 0.55:
            return "low", round(val, 3)
        if val <= 0.85:
            return "mid", round(val, 3)
        return "high", round(val, 3)
    except ValueError:
        tier = default if default in _TIER_BASE_PRIORITY else "mid"
        return tier, _TIER_BASE_PRIORITY[tier]


def _jaccard_tokens(a: str, b: str) -> float:
    ta = set(tokenize_for_fts(a).split())
    tb = set(tokenize_for_fts(b).split())
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return (inter / union) if union > 0 else 0.0


def _format_short_age(created_at: float, now: float) -> str:
    sec = max(0.0, now - created_at)
    if sec < 3600:
        mins = max(1, int(sec // 60))
        return f"{mins}m"
    hours = sec / 3600.0
    if hours < 48:
        return f"{int(round(hours))}h"
    days = hours / 24.0
    return f"{days:.1f}d"


@dataclass(slots=True)
class NoteMutationResult:
    """单次批量中期记忆池操作（add / boost / drop / replace）的执行结果。"""

    added: list[PlanItem] = field(default_factory=list)
    updated: list[PlanItem] = field(default_factory=list)
    boosted: list[PlanItem] = field(default_factory=list)
    dropped: list[PlanItem] = field(default_factory=list)
    evicted: list[PlanItem] = field(default_factory=list)
    promotable_evicted: list[PlanItem] = field(default_factory=list)
    people_updated: list[str] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(
            self.added
            or self.updated
            or self.boosted
            or self.dropped
            or self.evicted
            or self.people_updated
        )

    def format_brief(self) -> str:
        parts: list[str] = []
        if self.added:
            parts.append(f"新记 {len(self.added)} 条")
        if self.updated:
            parts.append(f"更新 {len(self.updated)} 条")
        if self.boosted:
            parts.append(f"续火 {len(self.boosted)} 条")
        if self.dropped:
            parts.append(f"移除 {len(self.dropped)} 条")
        if self.evicted:
            parts.append(f"自动淘汰 {len(self.evicted)} 条最低优先级旧条目")
        if self.people_updated:
            parts.append(f"更新 {len(self.people_updated)} 位人物印象")
        return "、".join(parts)


class PlanStateManager:
    """优先级衰减中期记忆池与可选定时提醒管理器（向后兼容旧 PlanStateManager 接口）。"""

    _DUE_REMINDER_EVICT_PROTECTION = 0.35

    def __init__(
        self,
        db: KatBotDB,
        memory_cfg: MemoryConfig | None = None,
        people: PeopleStateManager | None = None,
    ) -> None:
        self._db = db
        self._cfg = memory_cfg or MemoryConfig()
        self._people = people

    def set_people(self, people: PeopleStateManager | None) -> None:
        self._people = people

    @property
    def max_items(self) -> int:
        return max(1, int(self._cfg.board_max_items))

    @property
    def max_total_chars(self) -> int:
        return max(40, int(self._cfg.board_max_total_chars))

    @property
    def max_item_chars(self) -> int:
        return max(15, int(self._cfg.board_max_item_chars))

    def half_life_hours(self, tier: str) -> float:
        t = (tier or "mid").strip().lower()
        if t == "low":
            return max(2.0, float(self._cfg.board_half_life_low_hours))
        if t == "high":
            return max(4.0, float(self._cfg.board_half_life_high_hours))
        return max(3.0, float(self._cfg.board_half_life_mid_hours))

    def compute_effective_priority(self, item: PlanItem, now: float | None = None) -> float:
        """计算条目在当前时刻衰减后的有效优先级 [0, 1]。"""
        ts = now if now is not None else time.time()
        ref_ts = item.last_boosted_at if item.last_boosted_at > 0 else item.created_at
        dt_hours = max(0.0, (ts - ref_ts) / 3600.0)
        hl = self.half_life_hours(item.priority_tier)
        eff = float(item.base_priority) * (0.5 ** (dt_hours / hl))
        return max(0.0, min(1.0, eff))

    def compute_eviction_score(self, item: PlanItem, now: float | None = None) -> float:
        """计算淘汰保护分（未到点的定时提醒额外加 +0.35 保护，避免被普通碎念挤掉）。"""
        ts = now if now is not None else time.time()
        eff = self.compute_effective_priority(item, ts)
        if item.due_at is not None and item.due_at > ts:
            return eff + self._DUE_REMINDER_EVICT_PROTECTION
        return eff

    @staticmethod
    def heat_label(eff: float) -> str:
        if eff >= 0.70:
            return "高"
        if eff >= 0.40:
            return "中"
        return "低"

    def is_promotable(self, item: PlanItem, now: float | None = None) -> bool:
        """判断条目是否满足自动晋升长期记忆的双条件之一（防安静群幸存者偏差）。"""
        if item.promoted_to_ltm:
            return False
        ts = now if now is not None else time.time()
        age_hours = max(0.0, (ts - item.created_at) / 3600.0)
        eff = self.compute_effective_priority(item, ts)
        min_age = max(0.5, float(self._cfg.board_promote_min_age_hours))
        min_eff = max(0.05, float(self._cfg.board_promote_min_eff_priority))
        if age_hours >= min_age and eff >= min_eff:
            return True
        boost_req = max(1, int(self._cfg.board_promote_boost_count))
        boost_age = max(0.5, float(self._cfg.board_promote_boost_min_age_hours))
        if item.boost_count >= boost_req and age_hours >= boost_age:
            return True
        return False

    def collect_promotable_items(self, now: float | None = None) -> list[PlanItem]:
        """扫描当前活跃中期池中所有已满足晋升长期记忆门槛且尚未晋升过的条目。"""
        ts = now if now is not None else time.time()
        active = self.list_pending(limit=self.max_items + 20)
        return [p for p in active if self.is_promotable(p, ts)]

    def mark_promoted_to_ltm(self, plan_id: int) -> None:
        self._db.update_plan(plan_id, promoted_to_ltm=True)

    def get_item(self, plan_id: int) -> PlanItem | None:
        return self._db.get_plan(plan_id)

    def get_usage(self, items: list[PlanItem] | None = None) -> dict[str, int]:
        active = items if items is not None else self.list_pending(limit=self.max_items + 20)
        used_chars = sum(len(p.content) for p in active)
        return {
            "count": len(active),
            "max_items": self.max_items,
            "chars": used_chars,
            "max_total_chars": self.max_total_chars,
            "remaining_chars": max(0, self.max_total_chars - used_chars),
        }

    def resolve_person_ids(self, raw_people: Any) -> list[str]:
        """将模型传入的人名/唯一称呼/QQ号列表解析为底层稳定 user_id 列表。"""
        if not raw_people:
            return []
        if isinstance(raw_people, str):
            raw_list = [x.strip() for x in raw_people.replace("，", ",").split(",") if x.strip()]
        elif isinstance(raw_people, list):
            raw_list = [str(x).strip() for x in raw_people if str(x).strip()]
        else:
            return []
        out: list[str] = []
        for token in raw_list:
            clean = token.lstrip("@").strip()
            if not clean:
                continue
            uid = ""
            if self._people is not None:
                prof = self._people.find(clean)
                if prof is not None:
                    uid = prof.user_id
            elif clean.isdigit():
                uid = clean
            if not uid and clean.isdigit():
                uid = clean
            if uid and uid not in out:
                out.append(uid)
        return out

    def format_person_tags(self, person_ids: list[str]) -> list[str]:
        """将底层 user_id 列表实时映射为最新全局唯一称呼（改名后零滞后）。"""
        names: list[str] = []
        for uid in person_ids or []:
            if self._people is not None:
                name = self._people.get_canonical_name(uid, uid)
            else:
                prof = self._db.get_user_profile(uid)
                name = (prof.canonical_name or prof.last_nickname or uid) if prof else uid
            if name and name not in names:
                names.append(name)
        return names

    def add(
        self,
        content: str,
        *,
        delay_minutes: float | None = None,
        due_at: float | None = None,
        chat_id: str | None = None,
        priority: Any = "mid",
        person_ids: list[str] | None = None,
        created_at: float | None = None,
        last_boosted_at: float | None = None,
        boost_count: int = 0,
        promoted_to_ltm: bool = False,
        status: str = "pending",
    ) -> PlanItem:
        """程序级直接写入条目（供状态包导入或测试使用，不触发自动淘汰）。"""
        now = float(created_at) if created_at is not None else time.time()
        resolved_due = due_at
        if resolved_due is None and delay_minutes is not None and delay_minutes > 0:
            resolved_due = now + float(delay_minutes) * 60.0
        tier, bp = normalize_priority(priority)
        return self._db.add_plan(
            content.strip(),
            due_at=resolved_due,
            chat_id=chat_id,
            base_priority=bp,
            priority_tier=tier,
            last_boosted_at=last_boosted_at if last_boosted_at is not None else now,
            boost_count=boost_count,
            promoted_to_ltm=promoted_to_ltm,
            person_ids=person_ids,
            created_at=now,
            status=status,
        )

    def add_note(
        self,
        content: str,
        *,
        delay_minutes: float | None = None,
        due_at: float | None = None,
        chat_id: str | None = None,
        priority: Any = "mid",
        people: Any = None,
        person_ids: list[str] | None = None,
        replace_id: int | None = None,
        strict_length: bool = True,
        now: float | None = None,
    ) -> tuple[bool, str, PlanItem | None]:
        """写入/更新中期记忆池：满额时自动淘汰有效优先级最低条目，无需拒绝重试。"""
        ts = now if now is not None else time.time()
        clean = " ".join((content or "").strip().split())
        if not clean:
            return False, "笔记内容不能为空。", None
        if len(clean) > self.max_item_chars:
            if strict_length:
                return (
                    False,
                    f"单条笔记过长（{len(clean)} 字 > 上限 {self.max_item_chars} 字），请压缩成更精炼的一句话再写。",
                    None,
                )
            clean = clean[: max(10, self.max_item_chars - 1)].rstrip() + "…"

        tier, bp = normalize_priority(priority)
        pids = list(person_ids) if person_ids is not None else self.resolve_person_ids(people)
        resolved_due = due_at
        if resolved_due is None and delay_minutes is not None and delay_minutes > 0:
            resolved_due = ts + float(delay_minutes) * 60.0

        # 1. 显式原位替换模式（replace_id）
        if replace_id is not None:
            existing = self._db.get_plan(int(replace_id))
            if existing is not None and existing.status == "pending":
                merged_pids = list(dict.fromkeys([*existing.person_ids, *pids]))
                updated = self._db.update_plan(
                    existing.id,
                    content=clean,
                    due_at=resolved_due if resolved_due is not None else existing.due_at,
                    base_priority=max(existing.base_priority, bp),
                    priority_tier=tier if bp >= existing.base_priority else existing.priority_tier,
                    last_boosted_at=ts,
                    boost_count=existing.boost_count + 1,
                    person_ids=merged_pids,
                )
                usage = self.get_usage()
                return (
                    True,
                    f"已原地更新中期记忆 #{existing.id}（续×{existing.boost_count + 1}）：{clean} "
                    f"[容量 {usage['count']}/{usage['max_items']} 条 · {usage['chars']}/{usage['max_total_chars']} 字]",
                    updated,
                )

        active = self.list_pending(limit=self.max_items + 20)

        # 2. 高相似度近似重复合并（Jaccard >= 0.75 自动合并续火，避免同话题占多个坑位）
        for cur in active:
            if _jaccard_tokens(cur.content, clean) >= 0.75:
                merged_pids = list(dict.fromkeys([*cur.person_ids, *pids]))
                new_bp = max(cur.base_priority, bp)
                new_tier = tier if bp >= cur.base_priority else cur.priority_tier
                updated = self._db.update_plan(
                    cur.id,
                    content=clean,
                    due_at=resolved_due if resolved_due is not None else cur.due_at,
                    base_priority=new_bp,
                    priority_tier=new_tier,
                    last_boosted_at=ts,
                    boost_count=cur.boost_count + 1,
                    person_ids=merged_pids,
                )
                usage = self.get_usage()
                return (
                    True,
                    f"检测到相似条目，已就地合并续火 #{cur.id}：{clean} "
                    f"[容量 {usage['count']}/{usage['max_items']} 条 · {usage['chars']}/{usage['max_total_chars']} 字]",
                    updated,
                )

        # 3. 满额自动淘汰有效优先级最低的旧条目（兼顾总条数与总字数预算）
        evicted_items: list[PlanItem] = []
        working = list(active)
        while working and (
            len(working) >= self.max_items
            or (sum(len(p.content) for p in working) + len(clean)) > self.max_total_chars
        ):
            working.sort(
                key=lambda p: (
                    self.compute_eviction_score(p, ts),
                    p.last_boosted_at if p.last_boosted_at > 0 else p.created_at,
                    p.id,
                )
            )
            victim = working.pop(0)
            self._db.update_plan(victim.id, status="evicted")
            victim.status = "evicted"
            evicted_items.append(victim)

        item = self._db.add_plan(
            clean,
            due_at=resolved_due,
            chat_id=chat_id,
            base_priority=bp,
            priority_tier=tier,
            last_boosted_at=ts,
            boost_count=0,
            promoted_to_ltm=False,
            person_ids=pids,
            created_at=ts,
        )
        new_usage = self.get_usage([*working, item])
        due_part = (
            f"（{int(round(delay_minutes))} 分钟后提醒）"
            if delay_minutes and delay_minutes > 0
            else ""
        )
        evict_part = (
            f"；自动淘汰最低优先级旧条目 {'、'.join(f'#{v.id}' for v in evicted_items)}"
            if evicted_items
            else ""
        )
        return (
            True,
            (
                f"已写入中期记忆池（#{item.id} · {tier}）：{item.content}{due_part}{evict_part} "
                f"[容量 {new_usage['count']}/{new_usage['max_items']} 条 · {new_usage['chars']}/{new_usage['max_total_chars']} 字]"
            ),
            item,
        )

    def boost_note(
        self,
        plan_id: int,
        *,
        priority: Any = None,
        now: float | None = None,
    ) -> PlanItem | None:
        """重置/续火已有条目的衰减计时，并累加 boost_count（无显式档位时温和升档）。"""
        ts = now if now is not None else time.time()
        existing = self._db.get_plan(int(plan_id))
        if existing is None or existing.status != "pending":
            return None
        new_bc = existing.boost_count + 1
        if priority is not None and priority != "":
            new_tier, new_bp = normalize_priority(priority)
        else:
            if existing.priority_tier == "low":
                new_tier, new_bp = "mid", _TIER_BASE_PRIORITY["mid"]
            elif existing.priority_tier == "mid" and new_bc >= 2:
                new_tier, new_bp = "high", _TIER_BASE_PRIORITY["high"]
            else:
                new_tier, new_bp = existing.priority_tier, max(existing.base_priority, _TIER_BASE_PRIORITY.get(existing.priority_tier, 0.72))
        return self._db.update_plan(
            existing.id,
            base_priority=new_bp,
            priority_tier=new_tier,
            last_boosted_at=ts,
            boost_count=new_bc,
        )

    def apply_batch_ops(
        self,
        notes_payload: Any,
        *,
        chat_id: str | None = None,
        now: float | None = None,
    ) -> NoteMutationResult:
        """应用 close_session / send_message 中附带的紧凑 notes 批量操作包：
        {
          "add": [{"text": "...", "priority": "low|mid|high", "people": ["阿杰"], "delay_minutes": 30, "replace": 12}],
          "boost": [12, 15],  # 也支持 [{"id": 12, "priority": "high"}]
          "drop": [8]
        }
        """
        res = NoteMutationResult()
        if not isinstance(notes_payload, dict):
            return res
        ts = now if now is not None else time.time()

        # 1. 先处理显式 drop，释放位置避免误淘汰其他条目
        raw_drop = notes_payload.get("drop")
        if isinstance(raw_drop, (int, str)):
            raw_drop = [raw_drop]
        if isinstance(raw_drop, list):
            for entry in raw_drop:
                try:
                    pid = int(str(entry).lstrip("#").strip())
                except (TypeError, ValueError):
                    continue
                existing = self._db.get_plan(pid)
                if existing is not None and existing.status == "pending":
                    self._db.update_plan(pid, status="done")
                    existing.status = "done"
                    res.dropped.append(existing)

        # 2. 再处理 boost（在 add 之前续火，确保刚续火的条目不会被紧接着的 add 淘汰）
        raw_boost = notes_payload.get("boost")
        if isinstance(raw_boost, (int, str, dict)):
            raw_boost = [raw_boost]
        if isinstance(raw_boost, list):
            for entry in raw_boost:
                if isinstance(entry, dict):
                    raw_id = entry.get("id") if entry.get("id") is not None else entry.get("note_id")
                    prio = entry.get("priority")
                else:
                    raw_id = entry
                    prio = None
                try:
                    pid = int(str(raw_id).lstrip("#").strip())
                except (TypeError, ValueError):
                    continue
                boosted = self.boost_note(pid, priority=prio, now=ts)
                if boosted is not None:
                    res.boosted.append(boosted)

        # 3. 最后处理 add（支持多条写入、原位 replace、相似度去重与自动淘汰最低优先级）
        raw_add = notes_payload.get("add")
        if isinstance(raw_add, (str, dict)):
            raw_add = [raw_add]
        if isinstance(raw_add, list):
            for entry in raw_add[:6]:
                if isinstance(entry, str):
                    entry = {"text": entry}
                if not isinstance(entry, dict):
                    continue
                text = str(entry.get("text") if entry.get("text") is not None else entry.get("content") or "").strip()
                if not text:
                    continue
                prio = entry.get("priority") if entry.get("priority") is not None else entry.get("p")
                raw_people = entry.get("people") if entry.get("people") is not None else entry.get("about")
                delay_raw = entry.get("delay_minutes")
                delay_min = float(delay_raw) if delay_raw not in (None, "", 0, "0") else None
                rep_raw = entry.get("replace") if entry.get("replace") is not None else entry.get("replace_id")
                rep_id: int | None = None
                if rep_raw is not None:
                    try:
                        rep_id = int(str(rep_raw).lstrip("#").strip())
                    except (TypeError, ValueError):
                        rep_id = None

                # 记录写入前活跃列表以精确追踪本次被自动淘汰的条目
                before_map = {p.id: p for p in self.list_pending(limit=self.max_items + 20)}
                ok, _msg, item = self.add_note(
                    text,
                    delay_minutes=delay_min,
                    chat_id=chat_id,
                    priority=prio if prio is not None else "mid",
                    people=raw_people,
                    replace_id=rep_id,
                    strict_length=False,
                    now=ts,
                )
                if not ok or item is None:
                    continue
                after_ids = {p.id for p in self.list_pending(limit=self.max_items + 20)}
                if item.id in before_map:
                    res.updated.append(item)
                else:
                    res.added.append(item)
                for old_id, old_item in before_map.items():
                    if old_id not in after_ids:
                        old_item.status = "evicted"
                        res.evicted.append(old_item)
                        if self.is_promotable(old_item, ts):
                            res.promotable_evicted.append(old_item)
        return res

    def remove_note(self, plan_id: int, *, status: str = "done") -> PlanItem | None:
        item = self._db.get_plan(plan_id)
        if item is None:
            return None
        self._db.update_plan(plan_id, status=status)
        item.status = status
        return item

    def list_pending(self, limit: int = 20) -> list[PlanItem]:
        return self._db.list_pending_plans(limit=limit)

    def list_pending_sorted(self, *, limit: int = 20, now: float | None = None) -> list[PlanItem]:
        ts = now if now is not None else time.time()
        items = self.list_pending(limit=max(limit, self.max_items + 10))
        items.sort(
            key=lambda p: (
                1 if (p.due_at is not None and p.due_at <= ts) else 0,
                self.compute_effective_priority(p, ts),
                p.last_boosted_at if p.last_boosted_at > 0 else p.created_at,
            ),
            reverse=True,
        )
        return items[:limit]

    def list_pending_by_person(self, user_id: str, now: float | None = None) -> list[PlanItem]:
        uid = str(user_id or "").strip()
        if not uid:
            return []
        return [
            p
            for p in self.list_pending_sorted(limit=self.max_items + 10, now=now)
            if uid in p.person_ids
        ]

    def list_all(self, limit: int = 500) -> list[PlanItem]:
        return self._db.list_all_plans(limit=limit)

    def get_due(self, now: float | None = None) -> list[PlanItem]:
        return self._db.get_due_plans(now)

    def mark_status(self, plan_id: int, status: str) -> None:
        self._db.update_plan_status(plan_id, status)

    def serialize_item(self, item: PlanItem, now: float | None = None) -> dict[str, Any]:
        """序列化单条中期记忆（供 WebUI 监控台展示实时衰减优先级与人物标签）。"""
        ts = now if now is not None else time.time()
        eff = self.compute_effective_priority(item, ts)
        return {
            "id": item.id,
            "content": item.content,
            "due_at": item.due_at,
            "chat_id": item.chat_id,
            "status": item.status,
            "created_at": item.created_at,
            "base_priority": round(float(item.base_priority), 3),
            "priority_tier": item.priority_tier,
            "effective_priority": round(eff, 3),
            "heat": self.heat_label(eff),
            "last_boosted_at": item.last_boosted_at,
            "boost_count": item.boost_count,
            "promoted_to_ltm": item.promoted_to_ltm,
            "promotable": self.is_promotable(item, ts) if item.status == "pending" else False,
            "person_ids": list(item.person_ids),
            "person_names": self.format_person_tags(item.person_ids),
        }

    def format_wake_section(
        self, plans: list[PlanItem] | None = None, now: float | None = None
    ) -> str:
        """格式化为 Wake Observation 中的优先级衰减中期记忆池栏目（按有效优先级降序）。"""
        current = now if now is not None else time.time()
        items = (
            list(plans)
            if plans is not None
            else self.list_pending_sorted(limit=self.max_items, now=current)
        )
        if not items:
            return (
                f"【中期记忆池（0/{self.max_items} 条 · 空）】\n"
                "目前空着。无论发言还是潜水，退场时若看到值得记 1–3 天的群话题、人物近况或待跟进事，"
                "可在 close_session / send_message 的 notes.add 中顺手记下（memo 仅用于下轮瞬时衔接）。"
            )
        items.sort(
            key=lambda p: (
                1 if (p.due_at is not None and p.due_at <= current) else 0,
                self.compute_effective_priority(p, current),
                p.last_boosted_at if p.last_boosted_at > 0 else p.created_at,
            ),
            reverse=True,
        )
        usage = self.get_usage(items)
        lines: list[str] = []
        for p in items:
            eff = self.compute_effective_priority(p, current)
            heat = self.heat_label(eff)
            age_s = _format_short_age(p.created_at, current)
            boost_part = f" | 续×{p.boost_count}" if p.boost_count > 0 else ""
            prom_part = " | 已入长期" if p.promoted_to_ltm else ""
            people_names = self.format_person_tags(p.person_ids)
            people_prefix = (" ".join(f"@{n}" for n in people_names[:3]) + " ") if people_names else ""
            due_tag = ""
            if p.due_at:
                if p.due_at <= current:
                    due_tag = " [已到点]"
                else:
                    due_tag = f" [约{int((p.due_at - current) // 60) + 1}分钟后]"
            lines.append(
                f"- #{p.id} [{heat}·{eff:.2f} | {age_s}{boost_part}{prom_part}] {people_prefix}{p.content}{due_tag}"
            )
        return (
            f"【中期记忆池（{usage['count']}/{usage['max_items']} 条 · {usage['chars']}/{usage['max_total_chars']} 字；"
            "随时间自然衰减，满额自动淘汰最低优先级，久留/多次续火自动转长期；退出时可用 notes 顺手新增/续火/移除）】\n"
            + "\n".join(lines)
        )

    def format_list_for_tool(self, limit: int = 20, now: float | None = None) -> str:
        """格式化为兼容工具 manage_notes(action='list') 的输出。"""
        current = now if now is not None else time.time()
        items = self.list_pending_sorted(limit=limit, now=current)
        usage = self.get_usage(items)
        header = (
            f"中期记忆池（{usage['count']}/{usage['max_items']} 条 · "
            f"{usage['chars']}/{usage['max_total_chars']} 字，满额自动淘汰最低优先级）："
        )
        if not items:
            return f"{header}\n(目前空着，可在退出时通过 notes.add 记下近期在意的事)"
        lines: list[str] = [header]
        for p in items:
            eff = self.compute_effective_priority(p, current)
            heat = self.heat_label(eff)
            people_names = self.format_person_tags(p.person_ids)
            people_prefix = (" ".join(f"@{n}" for n in people_names[:3]) + " ") if people_names else ""
            due_hint = ""
            if p.due_at:
                if p.due_at <= current:
                    due_hint = "（已到点）"
                else:
                    due_hint = f"（约 {int((p.due_at - current) // 60) + 1} 分钟后）"
            lines.append(
                f"- #{p.id} [{heat}·{eff:.2f} | 续×{p.boost_count}] {people_prefix}{p.content}{due_hint} "
                f"[{format_relative_time(p.created_at, current)}记下]"
            )
        return "\n".join(lines)


# 语义别名
MidTermBoardManager = PlanStateManager
