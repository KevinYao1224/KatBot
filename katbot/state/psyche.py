"""[状态域 6] 拟人身心状态管理器（PsycheStateManager：生物节律 + 拟人社交电量 + 在线成本自校准 + 5h/月弹性配额 + 心情条）。

v1.10.0 架构：
- 能源与在线成本自校准核心独立收敛至 `katbot.state.energy`（`TokenEnergyEngine` / `OnlineCostCalibrator` / `EnergySnapshot`），
  并在本模块完整 re-export 保持全仓向后兼容；
- 本模块聚焦生物节律状态机（`RhythmEngine`）、死区稳态心情条（`MoodTracker`）与顶层聚合门面（`PsycheStateManager`）。
"""

from __future__ import annotations

import datetime
import logging
import math
import random
import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from ..config import EnergyConfig, HomeostasisConfig, RhythmConfig, SessionConfig
from ..store.db import KatBotDB
from ..utils import format_relative_time
from .energy import (
    CalibrationSnapshot,
    EnergyAdaptiveSnapshot,
    EnergyPaceController,
    EnergySnapshot,
    OnlineCostCalibrator,
    TokenEnergyEngine,
    compute_awake_hours,
    compute_calibration_fingerprint,
    is_sleep_hour_at,
    local_day_key,
    local_month_bounds,
    resolve_validated_budgets,
)

if TYPE_CHECKING:
    from ..config import KatBotConfig

logger = logging.getLogger(__name__)

VIBE_MOOD_DELTAS: dict[str, float] = {
    "great": 14.0,
    "good": 7.0,
    "neutral": 0.0,
    "boring": -5.0,
    "annoying": -12.0,
}

__all__ = [
    "VIBE_MOOD_DELTAS",
    "CalibrationSnapshot",
    "EnergyAdaptiveSnapshot",
    "EnergyPaceController",
    "EnergySnapshot",
    "HomeostasisMonitor",
    "HomeostasisSnapshot",
    "MoodSnapshot",
    "MoodTracker",
    "OnlineCostCalibrator",
    "PsycheSnapshot",
    "PsycheStateManager",
    "RhythmEngine",
    "RhythmState",
    "TokenEnergyEngine",
    "compute_awake_hours",
    "compute_calibration_fingerprint",
    "is_sleep_hour_at",
    "local_day_key",
    "local_month_bounds",
    "resolve_validated_budgets",
]


class RhythmState(str, Enum):
    ACTIVE = "active"
    RESTING = "resting"
    SLEEPING = "sleeping"


class RhythmEngine:
    """无 Token 成本的本地生物节律状态机（ACTIVE / RESTING / SLEEPING）。"""

    def __init__(self, cfg: RhythmConfig) -> None:
        self._cfg = cfg
        self.state: RhythmState = RhythmState.RESTING
        self.active_since: float = 0.0
        self.last_interaction_at: float = 0.0
        self.last_maintenance_at: float = time.time()
        self._one_shot_override_sec: float | None = None
        # v1.8.0 拟人化 RESTING ⇄ ACTIVE 水群周期状态
        self.last_active_cycle_at: float = 0.0
        self.next_active_cycle_interval_sec: float = self._sample_active_cycle_interval()
        self.active_idle_heartbeats: int = 0

    def _sample_active_cycle_interval(self) -> float:
        lo = max(10.0, float(self._cfg.active_cycle_min_interval_min)) * 60.0
        hi = max(lo, float(self._cfg.active_cycle_max_interval_min)) * 60.0
        return random.uniform(lo, hi)

    def mark_active_cycle_started(self, now: float | None = None) -> None:
        ts = now if now is not None else time.time()
        self.last_active_cycle_at = ts
        self.next_active_cycle_interval_sec = self._sample_active_cycle_interval()
        self.active_idle_heartbeats = 0
        self.enter_active(ts)

    def on_active_heartbeat_check(self, *, has_unread: bool, now: float | None = None) -> bool:
        """活跃期心跳冷场检测：连续 N 次无未读则自然下线回 RESTING 蓄电，返回 True 表示已自动下线。"""
        if self.state != RhythmState.ACTIVE:
            self.active_idle_heartbeats = 0
            return False
        if has_unread:
            self.active_idle_heartbeats = 0
            return False
        self.active_idle_heartbeats += 1
        if self.active_idle_heartbeats >= max(1, int(self._cfg.active_idle_heartbeats_exit)):
            self.exit_active(now)
            return True
        return False

    def is_sleep_hour(self, now: float | None = None) -> bool:
        ts = now if now is not None else time.time()
        return is_sleep_hour_at(ts, self._cfg)

    def state_label(self) -> str:
        return {
            RhythmState.ACTIVE: "活跃期（正在专注聊天，单轮允许连续发言）",
            RhythmState.RESTING: "休息期（偶尔瞥一眼手机，回复消息也不会自动进活跃期）",
            RhythmState.SLEEPING: "深夜休眠（迷迷糊糊）",
        }[self.state]

    @property
    def has_one_shot_override(self) -> bool:
        return self._one_shot_override_sec is not None

    def enter_active(self, now: float | None = None) -> None:
        """由模型主动决定切入 ACTIVE 活跃态并刷新活跃计时。"""
        ts = now if now is not None else time.time()
        if self.state != RhythmState.ACTIVE:
            self.active_since = ts
        self.state = RhythmState.ACTIVE
        self.last_interaction_at = ts
        self._one_shot_override_sec = None

    def exit_active(self, now: float | None = None) -> None:
        ts = now if now is not None else time.time()
        self.state = RhythmState.SLEEPING if self.is_sleep_hour(ts) else RhythmState.RESTING
        self.active_since = 0.0
        self._one_shot_override_sec = None
        self.active_idle_heartbeats = 0

    def on_strong_wake(self, now: float | None = None) -> None:
        self.enter_active(now)

    @staticmethod
    def resolve_next_mode(
        next_mode: str = "", next_wake_hint: str = "", *, default: str = "rest"
    ) -> str:
        mode = (next_mode or "").strip().lower()
        if mode in ("rest", "sleep", "active", "active_soon"):
            return mode
        hint = (next_wake_hint or "").strip().lower()
        if hint in ("active_soon", "soon"):
            return "active_soon"
        if hint == "active":
            return "active"
        if hint == "sleep":
            return "sleep"
        return default if default in ("rest", "sleep", "active", "active_soon") else "rest"

    def on_session_finished(
        self,
        *,
        sent_any: bool = False,
        next_mode: str = "",
        next_wake_hint: str = "",
        allow_active: bool = True,
        active_end_at: float | None = None,
        now: float | None = None,
    ) -> None:
        """根据模型自主选择的 next_mode、波次截止时间与精力允许状态调整节律。"""
        _ = sent_any
        ts = now if now is not None else time.time()
        mode = self.resolve_next_mode(next_mode=next_mode, next_wake_hint=next_wake_hint)

        if mode in ("rest", "sleep") or not allow_active:
            self.exit_active(ts)
            return

        if self.state == RhythmState.ACTIVE:
            if active_end_at is not None and active_end_at > 0:
                if ts >= active_end_at:
                    self.exit_active(ts)
                    return
            elif self.active_since > 0 and (ts - self.active_since) >= self._cfg.active_max_duration_sec:
                self.exit_active(ts)
                return

        if self.state != RhythmState.ACTIVE:
            self.active_since = ts
        self.state = RhythmState.ACTIVE
        self.last_interaction_at = ts
        if mode == "active_soon":
            self._one_shot_override_sec = random.uniform(
                self._cfg.active_brief_rest_min_sec,
                self._cfg.active_brief_rest_max_sec,
            )
        else:
            self._one_shot_override_sec = None

    def maybe_decay(
        self,
        now: float | None = None,
        *,
        active_end_at: float | None = None,
    ) -> RhythmState:
        ts = now if now is not None else time.time()
        if self.state == RhythmState.ACTIVE:
            idle_expired = (ts - self.last_interaction_at) >= self._cfg.active_idle_decay_sec
            if active_end_at is not None and active_end_at > 0:
                max_active_expired = ts >= active_end_at
            else:
                max_active_expired = (
                    self.active_since > 0
                    and (ts - self.active_since) >= self._cfg.active_max_duration_sec
                )
            if idle_expired or max_active_expired:
                self.exit_active(ts)
        elif self.state == RhythmState.RESTING and self.is_sleep_hour(ts):
            self.state = RhythmState.SLEEPING
        elif self.state == RhythmState.SLEEPING and not self.is_sleep_hour(ts):
            self.state = RhythmState.RESTING
        return self.state

    def consume_tick_override(self) -> None:
        self._one_shot_override_sec = None

    def next_tick_delay(self, *, consume_override: bool = True) -> float:
        if self._one_shot_override_sec is not None:
            delay = self._one_shot_override_sec
            if consume_override:
                self.consume_tick_override()
            return max(1.0, delay)

        if self.state == RhythmState.ACTIVE:
            return random.uniform(self._cfg.active_tick_min_sec, self._cfg.active_tick_max_sec)
        if self.state == RhythmState.SLEEPING:
            return random.uniform(self._cfg.sleep_tick_min_sec, self._cfg.sleep_tick_max_sec)
        return random.uniform(self._cfg.rest_tick_min_sec, self._cfg.rest_tick_max_sec)

    def should_run_rest_maintenance(self, now: float | None = None) -> bool:
        ts = now if now is not None else time.time()
        if self.state == RhythmState.ACTIVE:
            return False
        if (ts - self.last_maintenance_at) >= self._cfg.rest_maintenance_interval_sec:
            self.last_maintenance_at = ts
            return True
        return False


@dataclass(slots=True)
class MoodSnapshot:
    """连续心情条实时快照（已应用时间回归 + 长期均值死区自适应稳态状态）。"""

    score: float  # [0.0, 100.0]
    label: str
    last_vibe: str
    updated_at: float
    long_ema: float = 50.0  # 长时间滑动平均心情（默认 48h 时间常数）
    deadband_zone: str = "normal"  # "normal" (死区零梯度) | "high" (长期亢奋) | "low" (长期低落)
    pos_gain: float = 1.0  # 正向心情动态增益乘子 [0.45, 1.65]
    neg_gain: float = 1.0  # 负向心情动态增益乘子 [0.45, 1.65]
    delta_bias: float = 0.0  # 心情更新微小偏移量 [-4.0, +4.0]


class MoodTracker:
    """带时间自然回归 + 长期均值死区负反馈（零梯度保留个性）的连续心情条。"""

    _STATE_KEY = "mood"

    def __init__(self, db: KatBotDB, cfg: EnergyConfig) -> None:
        self._db = db
        self._cfg = cfg

    @staticmethod
    def score_to_label(score: float) -> str:
        if score >= 85.0:
            return "兴高采烈"
        if score >= 65.0:
            return "开心"
        if score >= 40.0:
            return "平静"
        if score >= 20.0:
            return "有点无聊"
        return "没兴致"

    def _deadband_zone(self, long_ema: float) -> str:
        lo = min(self._cfg.mood_deadband_low, self._cfg.mood_deadband_high)
        hi = max(self._cfg.mood_deadband_low, self._cfg.mood_deadband_high)
        if long_ema > hi:
            return "high"
        if long_ema < lo:
            return "low"
        return "normal"

    def _compute_decayed(self, base_score: float, dt_hours: float) -> float:
        baseline = float(self._cfg.mood_baseline)
        half_life = max(0.5, float(self._cfg.mood_half_life_hours))
        decayed = baseline + (base_score - baseline) * math.exp(
            -max(0.0, dt_hours) * math.log(2.0) / half_life
        )
        return max(0.0, min(100.0, decayed))

    def _evolve_ema(self, prev_ema: float, prev_score: float, cur_score: float, dt_hours: float) -> float:
        _ = cur_score
        tau = max(2.0, float(self._cfg.mood_ema_hours))
        if dt_hours <= 0.0:
            return prev_ema
        alpha = 1.0 - math.exp(-dt_hours / tau)
        baseline = float(self._cfg.mood_baseline)
        half_life = max(0.5, float(self._cfg.mood_half_life_hours))
        k = math.log(2.0) / half_life
        k_dt = k * dt_hours
        if k_dt < 1e-6:
            avg_score = prev_score
        else:
            avg_score = baseline + (prev_score - baseline) * (1.0 - math.exp(-k_dt)) / k_dt
        return max(0.0, min(100.0, prev_ema * (1.0 - alpha) + avg_score * alpha))

    def _adapt_coefficients(
        self,
        *,
        long_ema: float,
        pos_gain: float,
        neg_gain: float,
        delta_bias: float,
        step_scale: float = 1.0,
    ) -> tuple[float, float, float]:
        """死区负反馈更新律：死区 [low, high] 内严格零梯度不反馈，越界才平滑调节增益与偏移。"""
        lo = min(self._cfg.mood_deadband_low, self._cfg.mood_deadband_high)
        hi = max(self._cfg.mood_deadband_low, self._cfg.mood_deadband_high)
        if lo <= long_ema <= hi:
            return pos_gain, neg_gain, delta_bias

        lr = max(0.0, float(self._cfg.mood_adapt_rate)) * max(0.1, min(3.0, step_scale))
        if lr <= 0.0:
            return pos_gain, neg_gain, delta_bias

        if long_ema > hi:
            err = min(1.0, (long_ema - hi) / max(1.0, 100.0 - hi))
            pos_gain = max(0.45, min(1.65, pos_gain - lr * err))
            neg_gain = max(0.45, min(1.65, neg_gain + lr * err))
            delta_bias = max(-4.0, min(4.0, delta_bias - lr * 6.0 * err))
        else:
            err = min(1.0, (lo - long_ema) / max(1.0, lo))
            pos_gain = max(0.45, min(1.65, pos_gain + lr * err))
            neg_gain = max(0.45, min(1.65, neg_gain - lr * err))
            delta_bias = max(-4.0, min(4.0, delta_bias + lr * 6.0 * err))
        return round(pos_gain, 4), round(neg_gain, 4), round(delta_bias, 3)

    def evaluate(self, now: float | None = None) -> MoodSnapshot:
        ts = now if now is not None else time.time()
        raw = self._db.get_state(self._STATE_KEY)
        baseline = float(self._cfg.mood_baseline)
        if not raw:
            return MoodSnapshot(
                score=round(baseline, 1),
                label=self.score_to_label(baseline),
                last_vibe="neutral",
                updated_at=ts,
                long_ema=round(baseline, 2),
                deadband_zone=self._deadband_zone(baseline),
                pos_gain=1.0,
                neg_gain=1.0,
                delta_bias=0.0,
            )
        base_score = float(raw.get("score", baseline))
        updated_at = float(raw.get("updated_at", ts))
        last_vibe = str(raw.get("last_vibe") or "neutral")
        prev_ema = float(raw.get("long_ema", baseline))
        pos_gain = float(raw.get("pos_gain", 1.0))
        neg_gain = float(raw.get("neg_gain", 1.0))
        delta_bias = float(raw.get("delta_bias", 0.0))

        age_hours = max(0.0, (ts - updated_at) / 3600.0)
        cur_score = self._compute_decayed(base_score, age_hours)
        cur_ema = self._evolve_ema(prev_ema, base_score, cur_score, age_hours)
        clamped = round(cur_score, 1)
        return MoodSnapshot(
            score=clamped,
            label=self.score_to_label(clamped),
            last_vibe=last_vibe,
            updated_at=updated_at,
            long_ema=round(cur_ema, 2),
            deadband_zone=self._deadband_zone(cur_ema),
            pos_gain=round(pos_gain, 4),
            neg_gain=round(neg_gain, 4),
            delta_bias=round(delta_bias, 3),
        )

    def sample_long_term(self, now: float | None = None) -> MoodSnapshot:
        """定期采样推进长期心情均值并按死区规则微调自适应系数（死区内零梯度）。"""
        ts = now if now is not None else time.time()
        cur = self.evaluate(ts)
        raw = self._db.get_state(self._STATE_KEY)
        if raw is not None:
            prev_ts = float(raw.get("updated_at", ts))
            dt_hours = max(0.0, (ts - prev_ts) / 3600.0)
            if dt_hours <= 1e-6:
                return cur
        else:
            dt_hours = 0.0
        step_scale = max(0.25, min(2.0, dt_hours / 1.0)) if dt_hours > 0 else 0.5
        pos_gain, neg_gain, delta_bias = self._adapt_coefficients(
            long_ema=cur.long_ema,
            pos_gain=cur.pos_gain,
            neg_gain=cur.neg_gain,
            delta_bias=cur.delta_bias,
            step_scale=step_scale,
        )
        self._db.set_state(
            self._STATE_KEY,
            {
                "score": cur.score,
                "last_vibe": cur.last_vibe,
                "updated_at": ts,
                "long_ema": cur.long_ema,
                "pos_gain": pos_gain,
                "neg_gain": neg_gain,
                "delta_bias": delta_bias,
            },
        )
        return MoodSnapshot(
            score=cur.score,
            label=cur.label,
            last_vibe=cur.last_vibe,
            updated_at=ts,
            long_ema=cur.long_ema,
            deadband_zone=self._deadband_zone(cur.long_ema),
            pos_gain=pos_gain,
            neg_gain=neg_gain,
            delta_bias=delta_bias,
        )

    def apply_delta(
        self,
        delta: float,
        *,
        vibe: str = "",
        now: float | None = None,
    ) -> MoodSnapshot:
        ts = now if now is not None else time.time()
        cur = self.evaluate(ts)
        raw_d = float(delta)

        if raw_d > 0:
            eff_d = raw_d * cur.pos_gain + cur.delta_bias
            if vibe == "fed":
                eff_d = max(1.0, raw_d * cur.pos_gain)
        elif raw_d < 0:
            eff_d = raw_d * cur.neg_gain + cur.delta_bias
        else:
            eff_d = cur.delta_bias if abs(cur.delta_bias) >= 0.2 else 0.0

        new_score = round(max(0.0, min(100.0, cur.score + eff_d)), 1)
        event_alpha = 1.0 / max(8.0, float(self._cfg.mood_ema_hours) * 0.5)
        new_ema = round(
            max(0.0, min(100.0, cur.long_ema * (1.0 - event_alpha) + new_score * event_alpha)),
            2,
        )
        pos_gain, neg_gain, delta_bias = self._adapt_coefficients(
            long_ema=new_ema,
            pos_gain=cur.pos_gain,
            neg_gain=cur.neg_gain,
            delta_bias=cur.delta_bias,
            step_scale=1.0,
        )
        new_vibe = vibe or cur.last_vibe
        self._db.set_state(
            self._STATE_KEY,
            {
                "score": new_score,
                "last_vibe": new_vibe,
                "updated_at": ts,
                "long_ema": new_ema,
                "pos_gain": pos_gain,
                "neg_gain": neg_gain,
                "delta_bias": delta_bias,
            },
        )
        return MoodSnapshot(
            score=new_score,
            label=self.score_to_label(new_score),
            last_vibe=new_vibe,
            updated_at=ts,
            long_ema=new_ema,
            deadband_zone=self._deadband_zone(new_ema),
            pos_gain=pos_gain,
            neg_gain=neg_gain,
            delta_bias=delta_bias,
        )

    def reset_adaptive(self, now: float | None = None) -> MoodSnapshot:
        """一键重置心情自适应系数回默认 1.0 / 0.0（保留当前瞬时心情）。"""
        ts = now if now is not None else time.time()
        cur = self.evaluate(ts)
        baseline = float(self._cfg.mood_baseline)
        self._db.set_state(
            self._STATE_KEY,
            {
                "score": cur.score,
                "last_vibe": cur.last_vibe,
                "updated_at": ts,
                "long_ema": round(baseline, 2),
                "pos_gain": 1.0,
                "neg_gain": 1.0,
                "delta_bias": 0.0,
            },
        )
        return self.evaluate(ts)


@dataclass(slots=True)
class PsycheSnapshot:
    """统一拟人身心状态快照（生物节律 + 社交电量/在线成本自校准/5h月配额 + 心情条）。"""

    rhythm_state: RhythmState
    rhythm_label: str
    energy: EnergySnapshot
    mood: MoodSnapshot
    energy_adaptive: EnergyAdaptiveSnapshot
    combined_label: str

    @property
    def homeostasis(self) -> EnergySnapshot:
        """向后兼容别名，指向 TokenEnergyEngine 产出的 EnergySnapshot。"""
        return self.energy


class PsycheStateManager:
    """统一拟人身心状态管理器：聚合生物节律、社交电量/在线校准引擎、心情条与开发者投喂。"""

    def __init__(
        self,
        db: KatBotDB,
        rhythm_cfg: RhythmConfig,
        energy_cfg: EnergyConfig,
        session_cfg: SessionConfig,
        *,
        homeostasis_cfg: HomeostasisConfig | None = None,
        full_cfg: KatBotConfig | None = None,
    ) -> None:
        _ = homeostasis_cfg  # 旧配置段保留兼容
        self._db = db
        self._rhythm_cfg = rhythm_cfg
        self._energy_cfg = energy_cfg
        self._full_cfg = full_cfg
        self.rhythm = RhythmEngine(rhythm_cfg)
        self.session_running = False
        self.energy_engine = TokenEnergyEngine(
            db, energy_cfg, session_cfg, rhythm_cfg, full_cfg=full_cfg
        )
        self.mood = MoodTracker(db, energy_cfg)
        self.energy_pace = EnergyPaceController(
            db, energy_cfg, energy_engine=self.energy_engine
        )

    @property
    def homeostasis(self) -> TokenEnergyEngine:
        """向后兼容别名。"""
        return self.energy_engine

    def evaluate(
        self,
        now: float | None = None,
        *,
        is_admin_wake: bool = False,
        is_active: bool | None = None,
    ) -> PsycheSnapshot:
        ts = now if now is not None else time.time()
        active_flag = (
            is_active if is_active is not None else (self.rhythm.state == RhythmState.ACTIVE)
        )
        m_snap = self.mood.evaluate(ts)
        e_snap = self.energy_engine.evaluate(
            ts,
            is_admin_wake=is_admin_wake,
            is_active=active_flag,
            mood_score=m_snap.score,
        )
        at_mult = 1.0 if e_snap.month_health >= 0.85 else max(0.60, min(1.0, e_snap.month_health / 0.85))
        pro_mult = 1.0 if e_snap.month_health >= 0.85 else max(0.45, min(1.0, e_snap.month_health / 0.85))
        ea_snap = EnergyAdaptiveSnapshot(
            energy_ema=round(e_snap.battery_pct / 100.0, 4),
            deadband_zone=e_snap.operating_regime,
            tick_pace_mult=round(e_snap.idle_tick_mult, 4),
            at_willingness_mult=round(at_mult, 4),
            proactive_pace_mult=round(pro_mult, 4),
            updated_at=ts,
        )
        r_label = self.rhythm.state_label()
        return PsycheSnapshot(
            rhythm_state=self.rhythm.state,
            rhythm_label=r_label,
            energy=e_snap,
            mood=m_snap,
            energy_adaptive=ea_snap,
            combined_label=(
                f"{r_label} | 精力：{e_snap.state_label} | "
                f"心情：{m_snap.score:.0f}/100（{m_snap.label}）"
            ),
        )

    def sample_adaptive_controllers(
        self, now: float | None = None
    ) -> tuple[MoodSnapshot, EnergyAdaptiveSnapshot]:
        """推进心情死区稳态，并按需将已收敛的单耗校准先验低频同步回运行期配置。"""
        ts = now if now is not None else time.time()
        m_snap = self.mood.sample_long_term(ts)
        e_snap = self.energy_engine.evaluate(ts, mood_score=m_snap.score)
        ea_snap = self.energy_pace.sample(
            e_snap, now=ts, is_sleeping=self.rhythm.is_sleep_hour(ts)
        )
        if self._full_cfg is not None:
            try:
                drifted = False
                if self.energy_engine._use_planner() and self.energy_engine.planner is not None:
                    v_json = self.energy_engine.planner.costs.export_compact_json()
                    if v_json and v_json != (self._full_cfg.calibration.variants_json or ""):
                        from .energy import compute_calibration_fingerprint

                        cur_m, cur_p, cur_t = compute_calibration_fingerprint(self._full_cfg)
                        cal = self._full_cfg.calibration
                        cal.variants_json = v_json
                        cal.source_model = cur_m
                        cal.prompt_pack = cur_p
                        cal.thinking_mode = cur_t
                        cal.calibrated_at = ts
                        drifted = True
                else:
                    drifted = self.energy_engine.calibrator.sync_to_config_if_drifted(
                        self._full_cfg, now=ts
                    )
                if drifted and self._full_cfg.runtime_config_path.is_file():
                    from ..config_packs import ConfigPackManager

                    ConfigPackManager(self._full_cfg, db=self._db).persist_runtime_overrides()
            except Exception:
                logger.debug("休息期同步单耗校准先验至 runtime_config.toml 跳过", exc_info=True)
        return m_snap, ea_snap

    def reset_adaptive_controllers(self, now: float | None = None) -> dict[str, Any]:
        """将心情死区自适应系数与在线成本自校准器一键重置。"""
        ts = now if now is not None else time.time()
        m_snap = self.mood.reset_adaptive(ts)
        ea_snap = self.energy_pace.reset_adaptive(ts)
        cal_snap = self.energy_engine.calibrator.snapshot(ts)
        return {
            "mood": {
                "score": m_snap.score,
                "long_ema": m_snap.long_ema,
                "pos_gain": m_snap.pos_gain,
                "neg_gain": m_snap.neg_gain,
                "delta_bias": m_snap.delta_bias,
            },
            "energy_adaptive": {
                "energy_ema": ea_snap.energy_ema,
                "tick_pace_mult": ea_snap.tick_pace_mult,
                "at_willingness_mult": ea_snap.at_willingness_mult,
                "proactive_pace_mult": ea_snap.proactive_pace_mult,
            },
            "calibration": cal_snap.to_dict(),
        }

    def record_llm_usage(
        self,
        *,
        role: str,
        model: str,
        prompt_tokens: int,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        meta: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> float:
        return self.energy_engine.record_usage(
            role=role,
            model=model,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            meta=meta,
            now=now,
        )

    def record_session_activity(
        self,
        *,
        sent_count: int = 0,
        steps: int = 1,
        active_duration_sec: float = 0.0,
        session_effective_tokens: float = 0.0,
        was_active: bool = False,
        mood_score: float | None = None,
        wake_reason: str = "",
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = now if now is not None else time.time()
        ms = mood_score if mood_score is not None else self.mood.evaluate(ts).score
        return self.energy_engine.record_session_activity(
            sent_count=sent_count,
            steps=steps,
            active_duration_sec=active_duration_sec,
            session_effective_tokens=session_effective_tokens,
            was_active=was_active,
            mood_score=ms,
            wake_reason=wake_reason,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            now=ts,
        )

    def apply_session_vibe(
        self, vibe: str, *, now: float | None = None
    ) -> tuple[float, MoodSnapshot]:
        """根据模型在 close_session 给出的 session_vibe 更新心情条，返回 (delta, 新心情快照)。"""
        key = (vibe or "neutral").strip().lower()
        delta = VIBE_MOOD_DELTAS.get(key, 0.0)
        snap = self.mood.apply_delta(delta, vibe=key if key in VIBE_MOOD_DELTAS else "neutral", now=now)
        return delta, snap

    def feed_tokens(
        self,
        amount: int,
        *,
        note: str = "",
        source: str = "cli",
        now: float | None = None,
    ) -> dict[str, Any]:
        """开发者投喂 Token：增加 5h/月度额度、立刻给社交电量回血并提升心情。"""
        ts = now if now is not None else time.time()
        amt = int(amount)
        if amt <= 0:
            raise ValueError("投喂的 Token 数量必须大于 0")
        mood_bonus = round(
            max(
                1.0,
                min(
                    float(self._energy_cfg.feed_mood_max_bonus),
                    (amt / 10_000.0) * float(self._energy_cfg.feed_mood_per_10k),
                ),
            ),
            1,
        )
        feed_rec = self._db.add_token_feed(
            day_key=local_day_key(ts),
            amount=amt,
            mood_bonus=mood_bonus,
            note=note,
            source=source,
            created_at=ts,
        )
        self.energy_engine.apply_feed(amt, now=ts)
        mood_snap = self.mood.apply_delta(mood_bonus, vibe="fed", now=ts)
        energy_snap = self.energy_engine.evaluate(ts, mood_score=mood_snap.score)
        return {
            "feed": feed_rec,
            "mood": {
                "score": mood_snap.score,
                "label": mood_snap.label,
            },
            "energy": {
                "energy_pct": energy_snap.energy_pct,
                "battery_pct": energy_snap.battery_pct,
                "window_5h_pct": energy_snap.window_5h_pct,
                "window_5h_budget": energy_snap.window_5h_budget,
                "remaining_5h": energy_snap.remaining_5h,
                "month_health": energy_snap.month_health,
                "hour_energy_pct": energy_snap.hour_energy_pct,
                "day_energy_pct": energy_snap.day_energy_pct,
                "week_energy_pct": energy_snap.week_energy_pct,
                "month_energy_pct": energy_snap.month_energy_pct,
                "daily_effective_budget": energy_snap.daily_effective_budget,
                "remaining_today": energy_snap.remaining_today,
                "monthly_effective_budget": energy_snap.monthly_effective_budget,
                "remaining_month": energy_snap.remaining_month,
                "fed_today": energy_snap.fed_today,
            },
        }

    def list_pending_feeds(self) -> list[dict[str, Any]]:
        return self._db.list_unconsumed_feeds(limit=20)

    def consume_pending_feeds(self, now: float | None = None) -> list[dict[str, Any]]:
        ts = now if now is not None else time.time()
        feeds = self._db.list_unconsumed_feeds(limit=20)
        if feeds:
            self._db.mark_feeds_consumed([int(f["id"]) for f in feeds], now=ts)
        return feeds

    @staticmethod
    def format_feeds_section(feeds: list[dict[str, Any]], now: float | None = None) -> str:
        """将未消费的开发者投喂事件渲染为模型醒来可见的特殊事件段落。"""
        if not feeds:
            return ""
        ts = now if now is not None else time.time()
        lines = ["【收到开发者的特殊投喂】"]
        for f in feeds:
            rel = format_relative_time(float(f["created_at"]), ts)
            note_part = f"（开发者留言：{f['note']}）" if f.get("note") else ""
            lines.append(
                f"- ({rel}) 开发者给你投喂了 +{int(f['amount']):,} 等效 Token{note_part}，"
                f"社交电量和额度都回升了，心情变好了 (+{float(f['mood_bonus']):.1f})！"
            )
        return "\n".join(lines)

    def maybe_decay(self, now: float | None = None) -> RhythmState:
        if self.session_running:
            return self.rhythm.state

        ts = now if now is not None else time.time()
        was_active = self.rhythm.state == RhythmState.ACTIVE
        planner = self.energy_engine.planner
        if planner is None:
            return self.rhythm.maybe_decay(ts)

        bout, already_ended = planner.active_bout_status(active_since=self.rhythm.active_since)
        if was_active and already_ended:
            self.rhythm.exit_active(ts)
            return self.rhythm.state

        new_state = self.rhythm.maybe_decay(
            ts, active_end_at=bout.planned_end_at if bout is not None else None,
        )
        if bout is not None and new_state != RhythmState.ACTIVE:
            planner.end_active_bout(ts, month_offset=self.energy_engine.get_console_month_offset(ts))
        return new_state

    def is_sleeping(self) -> bool:
        return self.rhythm.state == RhythmState.SLEEPING

    def should_ignore_at_during_sleep(self, now: float | None = None) -> bool:
        self.maybe_decay(now)
        return self._rhythm_cfg.ignore_at_during_sleep and self.rhythm.state == RhythmState.SLEEPING

    def compute_at_cooldown(self, now: float | None = None) -> float:
        base = self._rhythm_cfg.at_wake_cooldown_sec
        return base * self.energy_engine.evaluate(now).at_cooldown_multiplier

    def compute_next_tick_delay(
        self, now: float | None = None, *, consume_override: bool = True
    ) -> float:
        if self.rhythm.has_one_shot_override or self.rhythm.state != RhythmState.RESTING:
            return self.rhythm.next_tick_delay(consume_override=consume_override)
        ts = now if now is not None else time.time()
        planner = self.energy_engine.planner
        if (
            self._energy_cfg.enabled
            and getattr(self._energy_cfg, "planner_enabled", True)
            and planner is not None
        ):
            plan = planner.evaluate(ts, month_offset=self.energy_engine.get_console_month_offset(ts))
            delay = plan.rest_tick_sec * random.uniform(0.85, 1.15)
            # 若距离下一活跃排期窗口比当前休息心跳更近，准点唤醒进入 ACTIVE_ARMED 检查
            if plan.next_active_window_at > ts:
                to_win = plan.next_active_window_at - ts
                if to_win < delay:
                    delay = max(15.0, to_win + 2.0)
            return max(30.0, delay)

        delay = self.rhythm.next_tick_delay()
        e_snap = self.energy_engine.evaluate(ts)
        return delay * e_snap.tick_multiplier * e_snap.idle_tick_mult

    def should_run_rest_maintenance(self, now: float | None = None) -> bool:
        return self.rhythm.should_run_rest_maintenance(now)

    def enter_active(self, now: float | None = None, *, source: str = "redeemed") -> bool:
        ts = now if now is not None else time.time()
        e_snap = self.energy_engine.evaluate(ts)
        if not e_snap.allow_active:
            return False
        planner = self.energy_engine.planner
        if (
            self._energy_cfg.enabled
            and getattr(self._energy_cfg, "planner_enabled", True)
            and planner is not None
        ):
            bout = planner.start_active_bout(
                ts, source=source, month_offset=self.energy_engine.get_console_month_offset(ts),
            )
            if bout is None:
                return False
        self.rhythm.enter_active(ts)
        return True

    def on_strong_wake(self, now: float | None = None) -> None:
        self.rhythm.on_strong_wake(now)


# 向后兼容别名（旧名称指向新版 TokenEnergyEngine 与 EnergySnapshot）
HomeostasisMonitor = TokenEnergyEngine
HomeostasisSnapshot = EnergySnapshot
