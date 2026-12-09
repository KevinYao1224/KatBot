"""主动挑起话题引擎（ProactiveTopicManager）。

核心设计：
1. 0-Token 非齐次泊松过程预判，挂在现有休息期心跳（无额外常驻轮询）；
2. 触发速率与 4 个真实状态正相关：
   - 综合精力 F_E（< tired_threshold 归零）；
   - 当前心情 F_M；
   - 各活跃群近 7 天点入频率 n_open 与回应 @ 频率 n_at 及群 ROI；
   - 距上次主动挑话题的久静软保底 F_dry（非硬指标，自然维持在约每天 1-2 次）；
   - 乘以精力节奏死区控制器的自适应乘子 proactive_pace_mult；
3. 防尬聊与防独白护栏：跳过刚聊过（<15m）的群，跳过上一句是 Bot 自己发且未满 8h 的冷场群。
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any

from ..config import EnergyConfig, RhythmConfig
from ..store.db import KatBotDB
from .psyche import (
    EnergyAdaptiveSnapshot,
    EnergySnapshot,
    MoodSnapshot,
    compute_awake_hours,
    local_day_key,
)
from .roi import ROIStateManager


@dataclass(slots=True)
class ProactiveCandidate:
    """单个候选群聊的主动冒泡权重拆解。"""

    chat_id: str
    chat_name: str
    weight: float
    opens_7d: int
    ats_7d: int
    roi: float
    idle_minutes: float


@dataclass(slots=True)
class ProactiveEvaluation:
    """主动挑起话题系统的实时评估快照（供调度器 0-Token 掷骰与 WebUI 监控台展示）。"""

    enabled: bool
    eligible: bool
    reason: str
    target_per_day: float
    effective_per_day: float
    energy_factor: float
    mood_factor: float
    dry_factor: float
    activity_factor: float
    pace_mult: float
    today_count: int
    last_trigger_at: float
    hours_since_last: float
    cooldown_remaining_sec: float
    candidates: list[ProactiveCandidate] = field(default_factory=list)


class ProactiveTopicManager:
    """主动冒泡与挑起话题状态管理器（持久化于 runtime_state['proactive_state']）。"""

    _STATE_KEY = "proactive_state"
    _WINDOW_7D = 7.0 * 86400.0

    def __init__(
        self,
        db: KatBotDB,
        energy_cfg: EnergyConfig,
        rhythm_cfg: RhythmConfig,
    ) -> None:
        self._db = db
        self._cfg = energy_cfg
        self._rhythm_cfg = rhythm_cfg

    def _load(self) -> dict[str, Any]:
        raw = self._db.get_state(self._STATE_KEY)
        if not isinstance(raw, dict):
            return {
                "last_trigger_at": 0.0,
                "trigger_ts": [],
                "group_opens": {},
                "group_ats": {},
            }
        return {
            "last_trigger_at": float(raw.get("last_trigger_at") or 0.0),
            "trigger_ts": [float(x) for x in (raw.get("trigger_ts") or [])],
            "group_opens": {
                str(k): [float(x) for x in (v or [])]
                for k, v in (raw.get("group_opens") or {}).items()
            },
            "group_ats": {
                str(k): [float(x) for x in (v or [])]
                for k, v in (raw.get("group_ats") or {}).items()
            },
        }

    def _save(self, st: dict[str, Any]) -> None:
        self._db.set_state(self._STATE_KEY, st)

    def _prune(self, st: dict[str, Any], ts: float) -> dict[str, Any]:
        cutoff = ts - self._WINDOW_7D
        st["trigger_ts"] = [t for t in st["trigger_ts"] if t >= cutoff][-100:]
        for field_name in ("group_opens", "group_ats"):
            cleaned: dict[str, list[float]] = {}
            for cid, arr in st[field_name].items():
                kept = [t for t in arr if t >= cutoff][-120:]
                if kept:
                    cleaned[cid] = kept
            st[field_name] = cleaned
        return st

    def record_chat_visit(self, chat_id: str, now: float | None = None) -> None:
        """记录 Bot 主动点进某个群聊（open_chat），作为群亲近度正相关因子。"""
        if not chat_id or not chat_id.startswith("group:"):
            return
        ts = now if now is not None else time.time()
        st = self._prune(self._load(), ts)
        arr = st["group_opens"].setdefault(chat_id, [])
        # 同 60 秒内重复 open_chat 只记一次
        if not arr or (ts - arr[-1]) >= 60.0:
            arr.append(ts)
            self._save(st)

    def record_chat_at_response(self, chat_id: str, now: float | None = None) -> None:
        """记录 Bot 在某个群聊响应了 @，作为群互动频次正相关因子。"""
        if not chat_id or not chat_id.startswith("group:"):
            return
        ts = now if now is not None else time.time()
        st = self._prune(self._load(), ts)
        st["group_ats"].setdefault(chat_id, []).append(ts)
        self._save(st)

    def record_trigger(self, chat_id: str, now: float | None = None) -> None:
        """登记一次主动挑起话题唤醒（更新冷却与今日计数）。"""
        ts = now if now is not None else time.time()
        st = self._prune(self._load(), ts)
        st["last_trigger_at"] = ts
        st["trigger_ts"].append(ts)
        self._save(st)

    def evaluate(
        self,
        *,
        energy_snap: EnergySnapshot,
        mood_snap: MoodSnapshot,
        energy_adaptive: EnergyAdaptiveSnapshot,
        roi_mgr: ROIStateManager,
        now: float | None = None,
    ) -> ProactiveEvaluation:
        """0-Token 计算当前主动挑起话题的实时速率与候选群权重列表。"""
        ts = now if now is not None else time.time()
        st = self._prune(self._load(), ts)
        today_key = local_day_key(ts)
        today_count = sum(1 for t in st["trigger_ts"] if local_day_key(t) == today_key)
        last_at = float(st["last_trigger_at"] or 0.0)
        hours_since_last = ((ts - last_at) / 3600.0) if last_at > 0 else 12.0
        min_cd_sec = max(0.0, float(self._cfg.proactive_min_cooldown_hours) * 3600.0)
        cd_rem = max(0.0, min_cd_sec - (ts - last_at)) if last_at > 0 else 0.0

        target_day = max(0.0, float(self._cfg.proactive_target_per_day))
        pace_mult = float(energy_adaptive.proactive_pace_mult)

        if not self._cfg.proactive_enabled or target_day <= 0.0:
            return ProactiveEvaluation(
                enabled=False,
                eligible=False,
                reason="disabled",
                target_per_day=target_day,
                effective_per_day=0.0,
                energy_factor=0.0,
                mood_factor=0.0,
                dry_factor=0.0,
                activity_factor=0.0,
                pace_mult=pace_mult,
                today_count=today_count,
                last_trigger_at=last_at,
                hours_since_last=round(hours_since_last, 2),
                cooldown_remaining_sec=round(cd_rem, 1),
            )

        # 1. 精力正相关因子（低于 tired_threshold 归零）
        tired_th = max(0.01, min(0.95, float(self._cfg.tired_threshold)))
        if energy_snap.energy <= tired_th or energy_snap.tier == "critical":
            e_fac = 0.0
        else:
            norm_e = max(0.0, min(1.0, (energy_snap.energy - tired_th) / max(0.05, 1.0 - tired_th)))
            e_fac = norm_e ** 1.2

        # 2. 心情正相关因子
        m_fac = 0.4 + 1.2 * max(0.0, min(1.0, mood_snap.score / 100.0))

        # 3. 软保底久静拉升因子（非硬指标：大半天未冒泡时平滑抬高意愿）
        awake_h = compute_awake_hours(self._rhythm_cfg)
        t_exp_hours = max(2.0, awake_h / max(0.1, target_day))
        dry_fac = max(0.5, min(2.4, 0.5 + 0.8 * (hours_since_last / t_exp_hours)))

        # 4. 筛选候选活跃群并按 (点入频次, 回应@频次, ROI) 正相关加权
        quiet_min_sec = max(0.0, float(self._cfg.proactive_quiet_min_minutes) * 60.0)
        mono_cd_sec = max(0.0, float(self._cfg.proactive_self_monologue_cooldown_hours) * 3600.0)
        candidates: list[ProactiveCandidate] = []
        active_chats = self._db.list_chats(include_left=False, limit=100)
        for ch in active_chats:
            if ch.chat_type != "group":
                continue
            latest_list = self._db.get_latest_messages(ch.chat_id, 1)
            if latest_list:
                last_msg = latest_list[-1]
                idle_sec = max(0.0, ts - last_msg.created_at)
                # 刚聊完（<15分钟）不抢普通对话；上一条是自己发的且未满独白冷却则跳过防尴尬
                if idle_sec < quiet_min_sec:
                    continue
                if last_msg.is_self and idle_sec < mono_cd_sec:
                    continue
                idle_min = idle_sec / 60.0
            else:
                idle_min = 60.0

            opens_7d = len(st["group_opens"].get(ch.chat_id, []))
            ats_7d = len(st["group_ats"].get(ch.chat_id, []))
            roi_ev = roi_mgr.evaluate(ch.chat_id, ts)
            roi_mult = max(0.5, min(1.5, roi_ev.roi / 0.5))
            weight = (1.0 + 0.5 * math.log1p(opens_7d) + 0.7 * math.log1p(ats_7d)) * roi_mult
            candidates.append(
                ProactiveCandidate(
                    chat_id=ch.chat_id,
                    chat_name=ch.name,
                    weight=round(weight, 4),
                    opens_7d=opens_7d,
                    ats_7d=ats_7d,
                    roi=roi_ev.roi,
                    idle_minutes=round(idle_min, 1),
                )
            )

        candidates.sort(key=lambda c: c.weight, reverse=True)
        if not candidates:
            act_fac = 0.0
        else:
            top_w = candidates[0].weight
            act_fac = max(0.6, min(1.8, top_w / 2.2))

        eff_per_day = target_day * e_fac * m_fac * dry_fac * act_fac * pace_mult

        if e_fac <= 0.0:
            eligible, reason = False, f"energy_low({energy_snap.energy_pct:.0f}%)"
        elif cd_rem > 0.0:
            eligible, reason = False, f"cooldown({int(cd_rem)}s)"
        elif not candidates:
            eligible, reason = False, "no_eligible_group"
        else:
            eligible, reason = True, "ready"

        return ProactiveEvaluation(
            enabled=True,
            eligible=eligible,
            reason=reason,
            target_per_day=round(target_day, 2),
            effective_per_day=round(eff_per_day, 3),
            energy_factor=round(e_fac, 3),
            mood_factor=round(m_fac, 3),
            dry_factor=round(dry_fac, 3),
            activity_factor=round(act_fac, 3),
            pace_mult=round(pace_mult, 3),
            today_count=today_count,
            last_trigger_at=last_at,
            hours_since_last=round(hours_since_last, 2),
            cooldown_remaining_sec=round(cd_rem, 1),
            candidates=candidates,
        )

    def maybe_roll_trigger(
        self,
        *,
        elapsed_sec: float,
        energy_snap: EnergySnapshot,
        mood_snap: MoodSnapshot,
        energy_adaptive: EnergyAdaptiveSnapshot,
        roi_mgr: ROIStateManager,
        now: float | None = None,
        rng_value: float | None = None,
    ) -> tuple[ProactiveCandidate | None, ProactiveEvaluation, float]:
        """按非齐次泊松公式掷骰决定本次心跳是否主动冒泡，命中则按权重加权抽取目标群。"""
        ts = now if now is not None else time.time()
        ev = self.evaluate(
            energy_snap=energy_snap,
            mood_snap=mood_snap,
            energy_adaptive=energy_adaptive,
            roi_mgr=roi_mgr,
            now=ts,
        )
        if not ev.eligible or ev.effective_per_day <= 0.0 or not ev.candidates:
            return None, ev, 0.0

        awake_sec = max(3600.0, compute_awake_hours(self._rhythm_cfg) * 3600.0)
        dt = max(1.0, min(3600.0, float(elapsed_sec)))
        prob = 1.0 - math.exp(-ev.effective_per_day * (dt / awake_sec))
        roll = rng_value if rng_value is not None else random.random()
        if roll >= prob:
            return None, ev, round(prob, 4)

        total_w = sum(c.weight for c in ev.candidates)
        pick = random.uniform(0.0, total_w)
        acc = 0.0
        chosen = ev.candidates[0]
        for cand in ev.candidates:
            acc += cand.weight
            if acc >= pick:
                chosen = cand
                break
        self.record_trigger(chosen.chat_id, ts)
        return chosen, ev, round(prob, 4)
