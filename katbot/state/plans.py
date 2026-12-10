"""[状态域 3] 快速衰减中期记忆池（PlanStateManager / MidTermBoardManager）。

定位：位于「短期交接（上轮摘要+原话尾巴）」与「长期记忆库（按需 RAG）」之间的**1~3 轮活跃期中期工作记忆池**（默认 8 条 / 320 字）。
核心机制：
1. **三档快速衰减 + 真正的自动过期退场（不再长期占位）**：
   - `low`(0.45, 半衰期 3h) / `mid`(0.72, 半衰期 6h) / `high`(1.00, 半衰期 10h)，约 1~3 轮 ACTIVE 期自然淡出；
   - 有效优先级跌破过期阈值（默认 `0.18`）或连续闲置超过上限（默认 `6` 轮有效唤醒）时自动标为 `expired` 移出板子（未到期定时提醒豁免）；
2. **零额外开销轻续命（Ping）与闲置评估闭环**：
   - 模型在 `send_message` / `close_session` 的 `notes.ping` 中顺手声明用到了某条（0 额外步数），或发消息命中中期记忆关键词/关联人物时程序 0-Token 自动轻续命（带冷却、单次小幅回血、不升档）；
   - 连续几轮有效唤醒未用到（默认 `3` 轮，带 30 分钟防抖）后标为「待评估」并施加温和加速衰减，提醒模型决定转长期、续命还是忘掉；
3. **易晋升长期记忆，且晋升即出板**：
   - 模型可通过 `notes.promote` 一键沉淀进长期记忆并移出中期板；
   - 被实际复用/续命达到门槛（默认 ≥2 次且驻留 ≥2h）自动晋升长期记忆（查重合并、保留人物标签）并默认立即移出中期板释放槽位。
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..config import MemoryConfig
from ..store.db import KatBotDB, tokenize_for_fts
from ..store.models import Message, PlanItem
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

_AUTO_PING_STOPWORDS: frozenset[str] = frozenset(
    {
        "好的", "不是", "可以", "就是", "这个", "那个", "一下", "什么", "怎么",
        "哈哈", "呵呵", "确实", "感觉", "其实", "应该", "可能", "有点", "今天",
        "明天", "昨天", "现在", "大家", "群里", "我们", "你们", "他们", "还是",
        "觉得", "知道", "没有", "已经", "真的", "然后", "不过", "所以", "因为",
        "如果", "这样", "那样", "一个", "一些", "出来", "起来", "这么", "那么",
    }
)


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


def _meaningful_tokens(text: str) -> set[str]:
    """提取用于 0-Token 自动被动 Ping 的有效实词/双字切片（过滤单字与高频虚词）。"""
    raw = tokenize_for_fts(text or "").split()
    out: set[str] = set()
    for tok in raw:
        t = tok.strip().lower()
        if len(t) < 2:
            continue
        if t in _AUTO_PING_STOPWORDS:
            continue
        out.add(t)
    return out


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
class NotePromoteRequest:
    """模型在 notes.promote 中显式请求立即沉淀为长期记忆的中期条目。"""

    item: PlanItem
    category: str = ""
    extra_person_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class NoteMutationResult:
    """单次批量中期记忆池操作（add / ping / boost / promote / drop / replace）的执行结果。"""

    added: list[PlanItem] = field(default_factory=list)
    updated: list[PlanItem] = field(default_factory=list)
    pinged: list[PlanItem] = field(default_factory=list)
    boosted: list[PlanItem] = field(default_factory=list)
    dropped: list[PlanItem] = field(default_factory=list)
    promoted: list[PlanItem] = field(default_factory=list)
    requested_promotes: list[NotePromoteRequest] = field(default_factory=list)
    evicted: list[PlanItem] = field(default_factory=list)
    promotable_evicted: list[PlanItem] = field(default_factory=list)
    people_updated: list[str] = field(default_factory=list)

    @property
    def touched_ids(self) -> set[int]:
        ids: set[int] = set()
        for group in (self.added, self.updated, self.pinged, self.boosted, self.dropped, self.promoted):
            for it in group:
                if it.id:
                    ids.add(it.id)
        for req in self.requested_promotes:
            if req.item.id:
                ids.add(req.item.id)
        return ids

    @property
    def has_changes(self) -> bool:
        return bool(
            self.added
            or self.updated
            or self.pinged
            or self.boosted
            or self.dropped
            or self.promoted
            or self.evicted
            or self.people_updated
        )

    def format_brief(self) -> str:
        parts: list[str] = []
        if self.added:
            parts.append(f"新记 {len(self.added)} 条")
        if self.updated:
            parts.append(f"更新 {len(self.updated)} 条")
        if self.pinged:
            parts.append(f"续命 {len(self.pinged)} 条")
        if self.boosted:
            parts.append(f"续火 {len(self.boosted)} 条")
        if self.promoted:
            parts.append(f"沉淀长期 {len(self.promoted)} 条")
        if self.dropped:
            parts.append(f"移除 {len(self.dropped)} 条")
        if self.evicted:
            parts.append(f"自动淘汰 {len(self.evicted)} 条最低优先级旧条目")
        if self.people_updated:
            parts.append(f"更新 {len(self.people_updated)} 位人物印象")
        return "、".join(parts)


class PlanStateManager:
    """快速衰减中期记忆池与可选定时提醒管理器（向后兼容旧 PlanStateManager 接口）。"""

    _DUE_REMINDER_EVICT_PROTECTION = 0.35
    _DUE_GRACE_SEC = 7200.0  # 定时提醒到点后保留 2 小时宽限期再参与自动过期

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
            return max(0.5, float(self._cfg.board_half_life_low_hours))
        if t == "high":
            return max(1.0, float(self._cfg.board_half_life_high_hours))
        return max(0.5, float(self._cfg.board_half_life_mid_hours))

    def _has_active_timer(self, item: PlanItem, now: float) -> bool:
        """未到点或刚到点宽限期内的定时提醒受保护，避免在触发前被误过期。"""
        if item.due_at is None:
            return False
        return item.due_at > now or (now - item.due_at) < self._DUE_GRACE_SEC

    def _compute_base_decayed_priority(self, item: PlanItem, ts: float) -> float:
        ref_ts = item.last_boosted_at if item.last_boosted_at > 0 else item.created_at
        dt_hours = max(0.0, (ts - ref_ts) / 3600.0)
        hl = self.half_life_hours(item.priority_tier)
        return max(0.0, min(1.0, float(item.base_priority) * (0.5 ** (dt_hours / hl))))

    def compute_effective_priority(self, item: PlanItem, now: float | None = None) -> float:
        """计算条目在当前时刻衰减后的有效优先级 [0, 1]（含连续闲置温和加速衰减）。"""
        ts = now if now is not None else time.time()
        eff = self._compute_base_decayed_priority(item, ts)
        review_wakes = max(0, int(getattr(self._cfg, "board_review_idle_wakes", 3) or 0))
        if (
            review_wakes > 0
            and item.idle_wakes >= review_wakes
            and not self._has_active_timer(item, ts)
        ):
            excess = item.idle_wakes - review_wakes + 1
            eff *= 0.85 ** excess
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
        if eff >= 0.65:
            return "高"
        if eff >= 0.35:
            return "中"
        return "淡"

    def is_needs_review(self, item: PlanItem, now: float | None = None) -> bool:
        """判断条目是否因连续几轮未用或已衰减较淡，进入「待评估必要性」状态。"""
        ts = now if now is not None else time.time()
        if item.status != "pending" or self._has_active_timer(item, ts):
            return False
        review_wakes = max(0, int(getattr(self._cfg, "board_review_idle_wakes", 3) or 0))
        if review_wakes > 0 and item.idle_wakes >= review_wakes:
            return True
        return self.compute_effective_priority(item, ts) < 0.30

    def is_expired(self, item: PlanItem, now: float | None = None) -> bool:
        """判断条目是否已跌破过期阈值或连续闲置超限，应自动移出中期记忆板。"""
        ts = now if now is not None else time.time()
        if item.status != "pending" or self._has_active_timer(item, ts):
            return False
        eff_thresh = max(0.0, float(getattr(self._cfg, "board_expire_eff_threshold", 0.18) or 0.0))
        if eff_thresh > 0.0 and self.compute_effective_priority(item, ts) < eff_thresh:
            return True
        max_idle = max(0, int(getattr(self._cfg, "board_max_idle_wakes", 6) or 0))
        if max_idle > 0 and item.idle_wakes >= max_idle:
            return True
        return False

    def expire_stale_items(
        self,
        now: float | None = None,
        *,
        skip_promotable: bool = True,
    ) -> list[PlanItem]:
        """0-Token 扫描并自动过期长期未用或已衰减过低的活跃中期条目。"""
        ts = now if now is not None else time.time()
        expired: list[PlanItem] = []
        for item in self.list_pending(limit=self.max_items + 40):
            if not self.is_expired(item, ts):
                continue
            if skip_promotable and self.is_promotable(item, ts):
                continue
            self._db.update_plan(item.id, status="expired")
            item.status = "expired"
            expired.append(item)
        return expired

    def is_promotable(self, item: PlanItem, now: float | None = None) -> bool:
        """判断条目是否满足自动晋升长期记忆门槛（默认要求真实复用/续火，避免干晾误晋升）。"""
        if item.promoted_to_ltm:
            return False
        ts = now if now is not None else time.time()
        age_hours = max(0.0, (ts - item.created_at) / 3600.0)
        boost_req = max(1, int(self._cfg.board_promote_boost_count))
        boost_age = max(0.0, float(self._cfg.board_promote_boost_min_age_hours))
        hits = max(int(item.use_count), int(item.boost_count))
        if hits >= boost_req and age_hours >= boost_age:
            return True

        # 可选兼容旧规则：仅当显式配置 board_promote_min_age_hours > 0 时启用纯久留保热晋升
        min_age = float(self._cfg.board_promote_min_age_hours or 0.0)
        if min_age > 0.0:
            eff = self.compute_effective_priority(item, ts)
            min_eff = max(0.05, float(self._cfg.board_promote_min_eff_priority))
            if age_hours >= min_age and eff >= min_eff:
                return True
        return False

    def collect_promotable_items(self, now: float | None = None) -> list[PlanItem]:
        """扫描当前活跃中期池中所有已满足晋升长期记忆门槛且尚未晋升过的条目。"""
        ts = now if now is not None else time.time()
        active = self.list_pending(limit=self.max_items + 20)
        return [p for p in active if self.is_promotable(p, ts)]

    def mark_promoted_to_ltm(
        self,
        plan_id: int,
        *,
        remove_from_board: bool | None = None,
        now: float | None = None,
    ) -> PlanItem | None:
        """标记条目已沉淀入长期记忆；默认立即移出中期板释放槽位（未到点定时提醒除外）。"""
        ts = now if now is not None else time.time()
        should_remove = (
            bool(getattr(self._cfg, "board_remove_on_promote", True))
            if remove_from_board is None
            else bool(remove_from_board)
        )
        existing = self._db.get_plan(plan_id)
        if existing is None:
            return None
        new_status = existing.status
        if (
            should_remove
            and existing.status == "pending"
            and not (existing.due_at is not None and existing.due_at > ts)
        ):
            new_status = "promoted"
        return self._db.update_plan(plan_id, promoted_to_ltm=True, status=new_status)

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
        use_count: int = 0,
        last_used_at: float = 0.0,
        idle_wakes: int = 0,
        last_idle_counted_at: float = 0.0,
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
            use_count=use_count,
            last_used_at=last_used_at,
            idle_wakes=idle_wakes,
            last_idle_counted_at=last_idle_counted_at,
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
                new_bc = existing.boost_count + 1
                new_uc = max(existing.use_count, existing.boost_count) + 1
                updated = self._db.update_plan(
                    existing.id,
                    content=clean,
                    due_at=resolved_due if resolved_due is not None else existing.due_at,
                    base_priority=max(existing.base_priority, bp),
                    priority_tier=tier if bp >= existing.base_priority else existing.priority_tier,
                    last_boosted_at=ts,
                    boost_count=new_bc,
                    person_ids=merged_pids,
                    use_count=new_uc,
                    last_used_at=ts,
                    idle_wakes=0,
                    last_idle_counted_at=ts,
                )
                usage = self.get_usage()
                return (
                    True,
                    f"已原地更新中期记忆 #{existing.id}（续×{new_bc}）：{clean} "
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
                new_bc = cur.boost_count + 1
                new_uc = max(cur.use_count, cur.boost_count) + 1
                updated = self._db.update_plan(
                    cur.id,
                    content=clean,
                    due_at=resolved_due if resolved_due is not None else cur.due_at,
                    base_priority=new_bp,
                    priority_tier=new_tier,
                    last_boosted_at=ts,
                    boost_count=new_bc,
                    person_ids=merged_pids,
                    use_count=new_uc,
                    last_used_at=ts,
                    idle_wakes=0,
                    last_idle_counted_at=ts,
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
            use_count=0,
            last_used_at=0.0,
            idle_wakes=0,
            last_idle_counted_at=ts,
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

    def edit_note(
        self,
        plan_id: int,
        *,
        content: str | None = None,
        priority: Any = None,
        people: Any = ...,
        person_ids: list[str] | None = None,
        chat_id: Any = ...,
        due_at: Any = ...,
        delay_minutes: float | None = None,
        clear_due: bool = False,
        reset_decay: bool = False,
        reset_idle: bool = False,
        status: str | None = None,
        now: float | None = None,
    ) -> PlanItem | None:
        """供 WebUI / CLI 开发者手动编辑单条中期记忆。"""
        ts = now if now is not None else time.time()
        existing = self._db.get_plan(int(plan_id))
        if existing is None:
            return None

        new_content: str | None = None
        if content is not None:
            cleaned = " ".join(str(content).strip().split())
            if not cleaned:
                raise ValueError("中期记忆内容不能为空")
            if len(cleaned) > self.max_item_chars:
                cleaned = cleaned[: max(10, self.max_item_chars - 1)].rstrip() + "…"
            new_content = cleaned

        new_tier: str | None = None
        new_bp: float | None = None
        if priority is not None and priority != "":
            new_tier, new_bp = normalize_priority(priority)

        new_pids: list[str] | None = None
        if person_ids is not None:
            new_pids = list(dict.fromkeys(str(u).strip() for u in person_ids if str(u).strip()))
        elif people is not ...:
            new_pids = self.resolve_person_ids(people)

        resolved_due: Any = ...
        if clear_due:
            resolved_due = None
        elif due_at is not ...:
            resolved_due = due_at
        elif delay_minutes is not None:
            resolved_due = (ts + float(delay_minutes) * 60.0) if float(delay_minutes) > 0 else None

        new_lb = ts if reset_decay else None
        new_idle = 0 if (reset_idle or reset_decay) else None
        new_lic = ts if (reset_idle or reset_decay) else None
        return self._db.update_plan(
            existing.id,
            content=new_content,
            due_at=resolved_due,
            chat_id=chat_id,
            base_priority=new_bp,
            priority_tier=new_tier,
            last_boosted_at=new_lb,
            person_ids=new_pids,
            status=status,
            idle_wakes=new_idle,
            last_idle_counted_at=new_lic,
        )

    def ping_note(
        self,
        plan_id: int,
        *,
        delta: float | None = None,
        now: float | None = None,
        passive: bool = False,
    ) -> PlanItem | None:
        """轻量续命（小幅回血 + 清零闲置轮数 + 累加使用次数，不升档、不重置成永生）。"""
        ts = now if now is not None else time.time()
        existing = self._db.get_plan(int(plan_id))
        if existing is None or existing.status != "pending":
            return None
        if passive:
            cooldown = max(0.0, float(getattr(self._cfg, "board_auto_ping_cooldown_sec", 7200.0) or 0.0))
            if cooldown > 0.0 and existing.last_used_at > 0.0 and (ts - existing.last_used_at) < cooldown:
                return None

        hl = self.half_life_hours(existing.priority_tier)
        bp = max(0.20, float(existing.base_priority))
        cur_eff = self._compute_base_decayed_priority(existing, ts)
        boost_amt = (
            float(delta)
            if delta is not None
            else max(0.05, float(getattr(self._cfg, "board_ping_boost", 0.18) or 0.18))
        )
        target_eff = min(bp, cur_eff + max(0.01, boost_amt))
        if target_eff >= bp - 1e-6:
            new_lb = ts
        else:
            equiv_hours = -hl * math.log2(max(1e-6, target_eff / bp))
            new_lb = ts - max(0.0, equiv_hours) * 3600.0

        new_uc = max(existing.use_count, existing.boost_count) + 1
        return self._db.update_plan(
            existing.id,
            last_boosted_at=new_lb,
            use_count=new_uc,
            last_used_at=ts,
            idle_wakes=0,
            last_idle_counted_at=ts,
        )

    def boost_note(
        self,
        plan_id: int,
        *,
        priority: Any = None,
        now: float | None = None,
    ) -> PlanItem | None:
        """显式续火已有条目：重置衰减计时、清零闲置轮数并累加 boost_count（无显式档位时温和升档）。"""
        ts = now if now is not None else time.time()
        existing = self._db.get_plan(int(plan_id))
        if existing is None or existing.status != "pending":
            return None
        new_bc = existing.boost_count + 1
        new_uc = max(existing.use_count, existing.boost_count) + 1
        if priority is not None and priority != "":
            new_tier, new_bp = normalize_priority(priority)
        else:
            if existing.priority_tier == "low":
                new_tier, new_bp = "mid", _TIER_BASE_PRIORITY["mid"]
            elif existing.priority_tier == "mid" and new_bc >= 2:
                new_tier, new_bp = "high", _TIER_BASE_PRIORITY["high"]
            else:
                new_tier, new_bp = (
                    existing.priority_tier,
                    max(existing.base_priority, _TIER_BASE_PRIORITY.get(existing.priority_tier, 0.72)),
                )
        return self._db.update_plan(
            existing.id,
            base_priority=new_bp,
            priority_tier=new_tier,
            last_boosted_at=ts,
            boost_count=new_bc,
            use_count=new_uc,
            last_used_at=ts,
            idle_wakes=0,
            last_idle_counted_at=ts,
        )

    def auto_ping_from_messages(
        self,
        sent_messages: Sequence[Message],
        *,
        engaged_user_ids: Iterable[str] = (),
        exclude_plan_ids: Iterable[int] = (),
        now: float | None = None,
    ) -> list[PlanItem]:
        """0-Token 被动轻续命：仅在本轮真实发过消息时，对内容明显提及的中期记忆小幅续命。"""
        if not bool(getattr(self._cfg, "board_auto_ping_enabled", True)) or not sent_messages:
            return []
        ts = now if now is not None else time.time()
        excluded = {int(pid) for pid in exclude_plan_ids if pid}
        engaged_set = {str(u).strip() for u in engaged_user_ids if str(u).strip()}

        all_sent_tokens: set[str] = set()
        tokens_by_chat: dict[str, set[str]] = {}
        for msg in sent_messages:
            toks = _meaningful_tokens(msg.content)
            if not toks:
                continue
            all_sent_tokens.update(toks)
            tokens_by_chat.setdefault(msg.chat_id, set()).update(toks)
        if not all_sent_tokens:
            return []

        passive_delta = min(0.15, max(0.05, float(getattr(self._cfg, "board_ping_boost", 0.18) or 0.18)))
        pinged: list[PlanItem] = []
        for item in self.list_pending(limit=self.max_items + 20):
            if item.id in excluded:
                continue
            plan_tokens = _meaningful_tokens(item.content)
            if not plan_tokens:
                continue
            # 优先与同会话发言匹配，也允许跨群提及同一话题时以更严格词重合命中
            chat_toks = tokens_by_chat.get(item.chat_id or "", set()) if item.chat_id else set()
            scope_toks = chat_toks if chat_toks else all_sent_tokens
            inter = plan_tokens & scope_toks
            if not inter:
                continue
            union = plan_tokens | scope_toks
            jacc = (len(inter) / len(union)) if union else 0.0
            person_overlap = bool(engaged_set and item.person_ids and (set(item.person_ids) & engaged_set))
            if len(inter) >= 2 or jacc >= 0.22 or (person_overlap and len(inter) >= 1):
                updated = self.ping_note(item.id, delta=passive_delta, now=ts, passive=True)
                if updated is not None:
                    pinged.append(updated)
        return pinged

    def record_wake_idle(
        self,
        shown_plan_ids: Iterable[int],
        *,
        touched_plan_ids: Iterable[int] = (),
        now: float | None = None,
    ) -> list[PlanItem]:
        """登记本轮醒来展示过却未用到的中期条目（带防抖，防活跃连聊短时误杀）。"""
        ts = now if now is not None else time.time()
        touched = {int(pid) for pid in touched_plan_ids if pid}
        debounce = max(0.0, float(getattr(self._cfg, "board_idle_debounce_sec", 1800.0) or 0.0))
        incremented: list[PlanItem] = []
        seen: set[int] = set()
        for raw_pid in shown_plan_ids:
            pid = int(raw_pid)
            if pid <= 0 or pid in seen or pid in touched:
                continue
            seen.add(pid)
            item = self._db.get_plan(pid)
            if item is None or item.status != "pending":
                continue
            if self._has_active_timer(item, ts):
                continue
            ref_ts = max(item.created_at, item.last_used_at, item.last_idle_counted_at)
            if debounce > 0.0 and (ts - ref_ts) < debounce:
                continue
            updated = self._db.update_plan(
                pid,
                idle_wakes=item.idle_wakes + 1,
                last_idle_counted_at=ts,
            )
            if updated is not None:
                incremented.append(updated)
        return incremented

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
          "ping": [12, 15],  # 轻续命（小幅回血+清零闲置轮数，不升档）
          "boost": [12],     # 显式续火（支持 {"id": 12, "priority": "high"}）
          "promote": [12],   # 立即沉淀进长期记忆并移出中期板（支持 {"id": 12, "category": "fact", "people": [...]}）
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

        # 2. 收集显式 promote（由上层异步写入长期记忆并移出中期板）
        raw_promote = notes_payload.get("promote")
        if isinstance(raw_promote, (int, str, dict)):
            raw_promote = [raw_promote]
        if isinstance(raw_promote, list):
            seen_prom: set[int] = set()
            for entry in raw_promote:
                if isinstance(entry, dict):
                    raw_id = entry.get("id") if entry.get("id") is not None else entry.get("note_id")
                    cat = str(entry.get("category") or "").strip().lower()
                    extra_pids = self.resolve_person_ids(
                        entry.get("people") if entry.get("people") is not None else entry.get("about")
                    )
                else:
                    raw_id = entry
                    cat = ""
                    extra_pids = []
                try:
                    pid = int(str(raw_id).lstrip("#").strip())
                except (TypeError, ValueError):
                    continue
                if pid in seen_prom:
                    continue
                existing = self._db.get_plan(pid)
                if existing is not None and existing.status == "pending":
                    seen_prom.add(pid)
                    res.requested_promotes.append(
                        NotePromoteRequest(item=existing, category=cat, extra_person_ids=extra_pids)
                    )

        # 3. 处理轻量 ping（小幅续命 + 清零闲置轮数，不升档）
        raw_ping = notes_payload.get("ping")
        if isinstance(raw_ping, (int, str, dict)):
            raw_ping = [raw_ping]
        pinged_ids: set[int] = set()
        if isinstance(raw_ping, list):
            for entry in raw_ping:
                raw_id = (
                    (entry.get("id") if entry.get("id") is not None else entry.get("note_id"))
                    if isinstance(entry, dict)
                    else entry
                )
                try:
                    pid = int(str(raw_id).lstrip("#").strip())
                except (TypeError, ValueError):
                    continue
                if pid in pinged_ids:
                    continue
                pinged = self.ping_note(pid, now=ts, passive=False)
                if pinged is not None:
                    pinged_ids.add(pid)
                    res.pinged.append(pinged)

        # 4. 处理 boost（在 add 之前续火，确保刚续火的条目不会被紧接着的 add 淘汰）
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

        # 5. 最后处理 add（支持多条写入、原位 replace、相似度去重与自动淘汰最低优先级）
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

    def delete_note(self, plan_id: int) -> bool:
        return self._db.delete_plan(plan_id)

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
        """序列化单条中期记忆（供 WebUI 监控台展示实时衰减优先级、使用/闲置状态与人物标签）。"""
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
            "use_count": item.use_count,
            "last_used_at": item.last_used_at,
            "idle_wakes": item.idle_wakes,
            "needs_review": self.is_needs_review(item, ts),
            "will_expire": self.is_expired(item, ts),
            "promoted_to_ltm": item.promoted_to_ltm,
            "promotable": self.is_promotable(item, ts) if item.status == "pending" else False,
            "person_ids": list(item.person_ids),
            "person_names": self.format_person_tags(item.person_ids),
        }

    def format_wake_section(
        self, plans: list[PlanItem] | None = None, now: float | None = None
    ) -> str:
        """格式化为 Wake Observation 中的快速衰减中期记忆池栏目（按有效优先级降序，含待评估提示）。"""
        current = now if now is not None else time.time()
        items = (
            list(plans)
            if plans is not None
            else self.list_pending_sorted(limit=self.max_items, now=current)
        )
        if not items:
            return (
                f"【中期记忆池（0/{self.max_items} 条 · 空）】\n"
                "目前空着。无论发言还是潜水，退场时若看到近期几轮活跃期还会接着聊的群话题或待跟进事，"
                "可在 close_session / send_message 的 notes.add 中顺手记下。"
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
        review_count = 0
        for p in items:
            eff = self.compute_effective_priority(p, current)
            heat = self.heat_label(eff)
            age_s = _format_short_age(p.created_at, current)
            meta_parts: list[str] = [age_s]
            hits = max(int(p.use_count), int(p.boost_count))
            if hits > 0:
                meta_parts.append(f"用×{hits}")
            if self.is_needs_review(p, current):
                review_count += 1
                if p.idle_wakes > 0:
                    meta_parts.append(f"{p.idle_wakes}轮未用·待评估")
                else:
                    meta_parts.append("较淡·待评估")
            if p.promoted_to_ltm:
                meta_parts.append("已入长期")
            people_names = self.format_person_tags(p.person_ids)
            people_prefix = (" ".join(f"@{n}" for n in people_names[:3]) + " ") if people_names else ""
            due_tag = ""
            if p.due_at:
                if p.due_at <= current:
                    due_tag = " [已到点]"
                else:
                    due_tag = f" [约{int((p.due_at - current) // 60) + 1}分钟后]"
            lines.append(
                f"- #{p.id} [{heat}·{eff:.2f} | {' | '.join(meta_parts)}] {people_prefix}{p.content}{due_tag}"
            )
        footer = ""
        if review_count > 0:
            footer = (
                "\n（标注「待评估」的条目久未用到或已转淡：值得长期记住请 notes.promote，"
                "还会用到请 notes.ping 轻续命，没必要请 notes.drop，否则很快自动忘掉）"
            )
        return (
            f"【中期记忆池（{usage['count']}/{usage['max_items']} 条 · {usage['chars']}/{usage['max_total_chars']} 字）】\n"
            + "\n".join(lines)
            + footer
        )

    def format_list_for_tool(self, limit: int = 20, now: float | None = None) -> str:
        """格式化为兼容工具 manage_notes(action='list') 的输出。"""
        current = now if now is not None else time.time()
        items = self.list_pending_sorted(limit=limit, now=current)
        usage = self.get_usage(items)
        header = (
            f"中期记忆池（{usage['count']}/{usage['max_items']} 条 · "
            f"{usage['chars']}/{usage['max_total_chars']} 字，快速衰减、用完即退）："
        )
        if not items:
            return f"{header}\n(目前空着，可在退出时通过 notes.add 记下近期在意的事)"
        lines: list[str] = [header]
        for p in items:
            eff = self.compute_effective_priority(p, current)
            heat = self.heat_label(eff)
            hits = max(int(p.use_count), int(p.boost_count))
            people_names = self.format_person_tags(p.person_ids)
            people_prefix = (" ".join(f"@{n}" for n in people_names[:3]) + " ") if people_names else ""
            due_hint = ""
            if p.due_at:
                if p.due_at <= current:
                    due_hint = "（已到点）"
                else:
                    due_hint = f"（约 {int((p.due_at - current) // 60) + 1} 分钟后）"
            idle_part = f" | 闲×{p.idle_wakes}" if p.idle_wakes > 0 else ""
            lines.append(
                f"- #{p.id} [{heat}·{eff:.2f} | 用×{hits}{idle_part}] {people_prefix}{p.content}{due_hint} "
                f"[{format_relative_time(p.created_at, current)}记下]"
            )
        return "\n".join(lines)


# 语义别名
MidTermBoardManager = PlanStateManager
