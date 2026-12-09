"""[状态域 6] 拟人身心状态管理器（PsycheStateManager：生物节律 + Token 双池精力 + 心情条 + 防刷屏刹车）。

v1.3.0 升级重构：
1. **删除旧冗余代理指标**：移除 `active_ratio_30m`、`msgs_60m`、负数 `fatigue` 与 `quiet_boost_minutes`；
2. **Token 双池精力引擎（TokenEnergyEngine）**：
   - 真实记账每次 `main / skim / memory / embedding` 调用，按加权等效 Token（输入 1.0 / 缓存 0.2 / 输出 3.0）计费；
   - 小时滑动精力 `E_hour = 1 - used_60m / hourly_budget` + 当日精力 `E_day = 1 - used_today / (daily_budget + today_feeds)`；
   - 综合精力 `energy = min(E_hour, E_day) ∈ [0, 1]`，四级优雅降级：`abundant(>=70%)` / `normal(35-70%)` / `tired(15-35%)` / `critical(<15%)`；
   - 开发者私聊永远保有应急底线配额，支持通过 WebUI/CLI 随时「投喂 Token」提高本日额度并通知下次唤醒。
3. **极简短时防刷屏刹车（ChatterBrake）**：仅保留 15 分钟内发言条数密度限制，与 Token 精力正交。
4. **心情条（MoodTracker）**：连续心情值 `mood_score ∈ [0, 100]`，随时间向基线 `50` 自然回归，由 `session_vibe`、高价值记忆和开发者投喂驱动。
"""

from __future__ import annotations

import datetime
import logging
import math
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..config import EnergyConfig, HomeostasisConfig, RhythmConfig, SessionConfig
from ..store.db import KatBotDB
from ..utils import format_relative_time

logger = logging.getLogger(__name__)

VIBE_MOOD_DELTAS: dict[str, float] = {
    "great": 14.0,
    "good": 7.0,
    "neutral": 0.0,
    "boring": -5.0,
    "annoying": -12.0,
}


def local_day_key(ts: float | None = None) -> str:
    """按本地时区生成自然日键（YYYY-MM-DD），作为当日 Token 额度与投喂统计边界。"""
    t = ts if ts is not None else time.time()
    return datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%d")


def local_month_bounds(ts: float | None = None) -> tuple[str, float, float, int]:
    """返回本地时区的 (month_key 'YYYY-MM', month_start_ts, next_month_start_ts, days_in_month)。"""
    t = ts if ts is not None else time.time()
    dt = datetime.datetime.fromtimestamp(t)
    start_dt = dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if dt.month == 12:
        next_dt = start_dt.replace(year=dt.year + 1, month=1)
    else:
        next_dt = start_dt.replace(month=dt.month + 1)
    days = (next_dt.date() - start_dt.date()).days
    return dt.strftime("%Y-%m"), start_dt.timestamp(), next_dt.timestamp(), days


def compute_awake_hours(rhythm_cfg: RhythmConfig | None) -> float:
    """根据作息时段计算每日非睡眠小时数（如 1:00-8:00 睡眠 -> 17.0 小时）。"""
    if rhythm_cfg is None:
        return 17.0
    start = int(rhythm_cfg.sleep_start_hour) % 24
    end = int(rhythm_cfg.sleep_end_hour) % 24
    if start == end:
        return 24.0
    sleep_h = (end - start) if start < end else (24 - start + end)
    return float(max(1, 24 - sleep_h))


def resolve_validated_budgets(
    energy_cfg: EnergyConfig,
    rhythm_cfg: RhythmConfig | None = None,
) -> tuple[int, int, int, int, float, list[str]]:
    """校验并规范化四池预算（硬性月额度 + 预期周/日/小时容量）。

    强校验阶梯不等式：
    1. weekly * (30 / 7) > monthly（保证周预期容量足够平滑承接硬性月额度）；
    2. daily * 7 > weekly（保证日预期容量 * 7 天 > 周额度）；
    3. hourly * 非睡眠小时数 > daily（保证小时预期容量 * 每日清醒小时数 > 日额度）；
    4. hourly <= daily <= weekly <= monthly。

    若配置不满足上述不等式，保持月度硬性总额度不变，自动上调/钳制下级预期容量并记录告警。
    """
    awake_h = compute_awake_hours(rhythm_cfg)
    warnings: list[str] = []

    b_m = max(10_000, int(energy_cfg.monthly_effective_budget))
    b_w = max(5_000, int(energy_cfg.weekly_effective_budget))
    b_d = max(2_000, int(energy_cfg.daily_effective_budget))
    b_h = max(1_000, int(energy_cfg.hourly_effective_budget))

    # 1. 月硬性约束：下级容量不得超过上级容量
    if b_w > b_m:
        warnings.append(f"周预期额度({b_w:,}) > 月硬性额度({b_m:,})，已钳制为 {b_m:,}")
        b_w = b_m
    if b_w * 30.0 <= b_m * 7.0:
        min_w = min(b_m, max(b_w + 1, math.ceil((b_m * 7.0 / 30.0) * 1.15)))
        warnings.append(
            f"周额度×(30/7)={int(b_w * 30.0 / 7.0):,} <= 月硬性额度({b_m:,})，已自动上调周预期容量至 {min_w:,}"
        )
        b_w = min_w

    # 2. 日额度 * 7 > 周额度
    if b_d > b_w:
        warnings.append(f"日预期额度({b_d:,}) > 周预期额度({b_w:,})，已钳制为 {b_w:,}")
        b_d = b_w
    if b_d * 7.0 <= b_w:
        min_d = min(b_w, max(b_d + 1, math.ceil((b_w / 7.0) * 1.15)))
        warnings.append(
            f"日额度×7={b_d * 7:,} <= 周额度({b_w:,})，已自动上调日预期容量至 {min_d:,}"
        )
        b_d = min_d

    # 3. 小时额度 * 非睡眠小时数 > 日额度
    if b_h > b_d:
        warnings.append(f"小时预期额度({b_h:,}) > 日预期额度({b_d:,})，已钳制为 {b_d:,}")
        b_h = b_d
    if b_h * awake_h <= b_d:
        min_h = min(b_d, max(b_h + 1, math.ceil((b_d / awake_h) * 1.15)))
        warnings.append(
            f"小时额度×非睡眠{awake_h:.0f}h={int(b_h * awake_h):,} <= 日额度({b_d:,})，已自动上调小时预期容量至 {min_h:,}"
        )
        b_h = min_h

    return b_h, b_d, b_w, b_m, awake_h, warnings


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
        hour = datetime.datetime.fromtimestamp(ts).hour
        start = self._cfg.sleep_start_hour
        end = self._cfg.sleep_end_hour
        if start == end:
            return False
        if start < end:
            return start <= hour < end
        return hour >= start or hour < end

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
    def resolve_next_mode(next_mode: str = "", next_wake_hint: str = "") -> str:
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
        return "rest"

    def on_session_finished(
        self,
        *,
        sent_any: bool = False,
        next_mode: str = "",
        next_wake_hint: str = "",
        allow_active: bool = True,
        now: float | None = None,
    ) -> None:
        """根据模型自主选择的 next_mode 与精力允许状态调整节律（与 sent_any 彻底解耦）。"""
        _ = sent_any
        ts = now if now is not None else time.time()
        mode = self.resolve_next_mode(next_mode=next_mode, next_wake_hint=next_wake_hint)

        if mode in ("rest", "sleep") or not allow_active:
            self.exit_active(ts)
            return

        if (
            self.state == RhythmState.ACTIVE
            and self.active_since > 0
            and (ts - self.active_since) >= self._cfg.active_max_duration_sec
        ):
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

    def maybe_decay(self, now: float | None = None) -> RhythmState:
        ts = now if now is not None else time.time()
        if self.state == RhythmState.ACTIVE:
            idle_expired = (ts - self.last_interaction_at) >= self._cfg.active_idle_decay_sec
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

    def next_tick_delay(self) -> float:
        if self._one_shot_override_sec is not None:
            delay = self._one_shot_override_sec
            self._one_shot_override_sec = None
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
class EnergySnapshot:
    """Token 四池连续 ODE 阶梯精力引擎 + 极简防刷屏刹车的实时评估快照。"""

    tier: str  # "abundant" | "normal" | "tired" | "critical"
    energy: float  # [0.0, 1.0] = min(hour, day, week, month)
    energy_pct: float  # [0.0, 100.0]
    hour_energy: float  # [0.0, 1.0]
    hour_energy_pct: float
    day_energy: float  # [0.0, 1.0]
    day_energy_pct: float
    week_energy: float  # [0.0, 1.0]
    week_energy_pct: float
    month_energy: float  # [0.0, 1.0]
    month_energy_pct: float

    used_60m: float
    hourly_budget: int
    remaining_hour: float
    used_today: float
    daily_base_budget: int
    fed_today: int
    daily_effective_budget: int
    remaining_today: float
    weekly_budget: int
    remaining_week: float
    used_month: float
    monthly_base_budget: int
    fed_month: int
    monthly_effective_budget: int
    remaining_month: float

    # ODE 连续释放速率（平滑无突变）与参数
    rate_m_to_w_per_day: float
    rate_w_to_d_per_day: float
    rate_d_to_h_per_hour: float
    awake_hours: float
    month_remaining_days: float
    budget_warnings: list[str]

    msgs_15m: int  # 极简 15 分钟防刷屏刹车计数
    chatter_throttled: bool
    state_label: str

    # 四级优雅降级输出控制量
    min_unread_to_wake: int
    tick_multiplier: float
    at_cooldown_multiplier: float
    at_energy_multiplier: float  # 乘入个体 @ 概率门控 (1.0 / 0.6 / 0.0)
    allow_active: bool
    allow_skim_llm: bool
    consolidation_mode: str  # "normal" | "batched" | "deferred" | "paused"
    effective_max_messages: int
    effective_max_steps: int
    # v1.8.0 小时池滞回充电锁状态（5% 进充电 -> 70% 出关，日/月末自动按上级余量防锁死）
    recharging: bool = False
    recharge_enter_pct: float = 5.0
    recharge_exit_pct: float = 70.0
    recharge_effective_exit_pct: float = 70.0

    @property
    def fatigue(self) -> float:
        """向后兼容派生属性：fatigue = 1 - energy ∈ [0, 1]。"""
        return round(max(0.0, min(1.0, 1.0 - self.energy)), 3)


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
        # 指数回归轨迹 s(t) = baseline + (prev - baseline) * exp(-k*t) 在 [0, dt] 上的精确解析均值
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

        # 用当前自适应系数将原始 delta 映射为实际心情增减
        if raw_d > 0:
            eff_d = raw_d * cur.pos_gain + cur.delta_bias
            if vibe == "fed":
                eff_d = max(1.0, raw_d * cur.pos_gain)
        elif raw_d < 0:
            eff_d = raw_d * cur.neg_gain + cur.delta_bias
        else:
            eff_d = cur.delta_bias if abs(cur.delta_bias) >= 0.2 else 0.0

        new_score = round(max(0.0, min(100.0, cur.score + eff_d)), 1)
        # 离散事件发生时也给长期 EMA 一个轻量步进（防止短时间内高频事件漏计）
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
class EnergyAdaptiveSnapshot:
    """精力消耗节奏死区自适应控制器快照（死区内零梯度，与配置文件基础值相乘共同生效）。"""

    energy_ema: float  # [0.0, 1.0] 清醒期长时间加权平均精力
    deadband_zone: str  # "normal" | "fast_burn" | "slow_burn"
    tick_pace_mult: float  # 乘入 RESTING 心跳间隔 [0.65, 1.80]
    at_willingness_mult: float  # 乘入个体 @/普通私聊概率门控 [0.55, 1.45]
    proactive_pace_mult: float  # 乘入主动挑起话题速率 [0.40, 1.80]
    updated_at: float


class EnergyPaceController:
    """精力消耗节奏死区负反馈控制器（持久化于 runtime_state['energy_adaptive']）。

    配置文件提供基础参数，本控制器在 BotState 中维护动态状态乘子：
    - 当长期精力均值落在舒适死区 [energy_deadband_low, energy_deadband_high] 内：
      梯度严格为 0，完全不干涉，保留 Bot 独特个性；
    - 当长期均值低于下限（耗尽过快）：缓增心跳间隔乘子，缓降 @/主动冒泡意愿乘子；
    - 当长期均值高于上限（长期闲置用不完）：温和加快巡检与互动意愿，盘活闲置预算。
    """

    _STATE_KEY = "energy_adaptive"

    def __init__(self, db: KatBotDB, cfg: EnergyConfig) -> None:
        self._db = db
        self._cfg = cfg

    def _deadband_zone(self, energy_ema: float) -> str:
        lo = min(self._cfg.energy_deadband_low, self._cfg.energy_deadband_high)
        hi = max(self._cfg.energy_deadband_low, self._cfg.energy_deadband_high)
        if energy_ema < lo:
            return "fast_burn"
        if energy_ema > hi:
            return "slow_burn"
        return "normal"

    def evaluate(self, now: float | None = None) -> EnergyAdaptiveSnapshot:
        ts = now if now is not None else time.time()
        raw = self._db.get_state(self._STATE_KEY)
        if not raw:
            default_ema = round(
                0.5 * (self._cfg.energy_deadband_low + self._cfg.energy_deadband_high), 4
            )
            return EnergyAdaptiveSnapshot(
                energy_ema=default_ema,
                deadband_zone="normal",
                tick_pace_mult=1.0,
                at_willingness_mult=1.0,
                proactive_pace_mult=1.0,
                updated_at=ts,
            )
        ema = max(0.0, min(1.0, float(raw.get("energy_ema", 0.55))))
        return EnergyAdaptiveSnapshot(
            energy_ema=round(ema, 4),
            deadband_zone=self._deadband_zone(ema),
            tick_pace_mult=round(max(0.65, min(1.80, float(raw.get("tick_pace_mult", 1.0)))), 4),
            at_willingness_mult=round(
                max(0.55, min(1.45, float(raw.get("at_willingness_mult", 1.0)))), 4
            ),
            proactive_pace_mult=round(
                max(0.40, min(1.80, float(raw.get("proactive_pace_mult", 1.0)))), 4
            ),
            updated_at=float(raw.get("updated_at", ts)),
        )

    def sample(
        self,
        energy_snap: EnergySnapshot,
        *,
        now: float | None = None,
        is_sleeping: bool = False,
    ) -> EnergyAdaptiveSnapshot:
        """在清醒期采样当前精力水位并执行死区自适应调节（睡眠期跳过以免失真）。"""
        ts = now if now is not None else time.time()
        cur = self.evaluate(ts)
        if is_sleeping:
            return cur

        obs = min(
            0.4 * energy_snap.hour_energy + 0.6 * energy_snap.day_energy,
            energy_snap.week_energy,
            energy_snap.month_energy,
        )
        obs = max(0.0, min(1.0, obs))

        tau = max(2.0, float(self._cfg.energy_ema_hours))
        dt_hours = max(0.0, (ts - cur.updated_at) / 3600.0)
        # 结合时间步进与轻量事件权重：极短间隔下避免固定高 alpha 放大噪声，正常间隔保持敏捷感知
        time_alpha = 1.0 - math.exp(-dt_hours / tau) if dt_hours > 0 else 0.0
        if dt_hours < 0.25:
            alpha = max(time_alpha, min(0.03, dt_hours / max(1.0, tau * 0.5) + 0.005))
        else:
            alpha = max(time_alpha, 1.0 / max(10.0, tau * 0.6))
        new_ema = max(0.0, min(1.0, cur.energy_ema * (1.0 - alpha) + obs * alpha))

        tick_m = cur.tick_pace_mult
        at_m = cur.at_willingness_mult
        pro_m = cur.proactive_pace_mult

        lo = min(self._cfg.energy_deadband_low, self._cfg.energy_deadband_high)
        hi = max(self._cfg.energy_deadband_low, self._cfg.energy_deadband_high)
        step_scale = max(0.05, min(2.0, dt_hours / 1.0))
        lr = max(0.0, float(self._cfg.energy_adapt_rate)) * step_scale

        if new_ema < lo and lr > 0.0:
            err = min(1.0, (lo - new_ema) / max(0.05, lo))
            tick_m = max(0.65, min(1.80, tick_m + lr * err))
            at_m = max(0.55, min(1.45, at_m - lr * 0.75 * err))
            pro_m = max(0.40, min(1.80, pro_m - lr * 1.10 * err))
        elif new_ema > hi and lr > 0.0:
            err = min(1.0, (new_ema - hi) / max(0.05, 1.0 - hi))
            tick_m = max(0.65, min(1.80, tick_m - lr * 0.70 * err))
            at_m = max(0.55, min(1.45, at_m + lr * 0.60 * err))
            pro_m = max(0.40, min(1.80, pro_m + lr * 1.00 * err))
        # 死区 [lo, hi] 内严格零梯度：tick_m, at_m, pro_m 保持完全不变

        self._db.set_state(
            self._STATE_KEY,
            {
                "energy_ema": round(new_ema, 4),
                "tick_pace_mult": round(tick_m, 4),
                "at_willingness_mult": round(at_m, 4),
                "proactive_pace_mult": round(pro_m, 4),
                "updated_at": ts,
            },
        )
        return EnergyAdaptiveSnapshot(
            energy_ema=round(new_ema, 4),
            deadband_zone=self._deadband_zone(new_ema),
            tick_pace_mult=round(tick_m, 4),
            at_willingness_mult=round(at_m, 4),
            proactive_pace_mult=round(pro_m, 4),
            updated_at=ts,
        )

    def reset_adaptive(self, now: float | None = None) -> EnergyAdaptiveSnapshot:
        """一键重置精力节奏自适应乘子回 1.0。"""
        ts = now if now is not None else time.time()
        default_ema = round(
            0.5 * (self._cfg.energy_deadband_low + self._cfg.energy_deadband_high), 4
        )
        self._db.set_state(
            self._STATE_KEY,
            {
                "energy_ema": default_ema,
                "tick_pace_mult": 1.0,
                "at_willingness_mult": 1.0,
                "proactive_pace_mult": 1.0,
                "updated_at": ts,
            },
        )
        return self.evaluate(ts)


@dataclass(slots=True)
class _ReservoirState:
    """持久化在 SQLite runtime_state['energy_reservoirs'] 中的四池连续余额状态。"""

    month_key: str
    month_rem: float
    week_rem: float
    day_rem: float
    hour_rem: float
    updated_at: float
    monthly_budget: int = 0


class TokenEnergyEngine:
    """Token 四池连续 ODE 阶梯精力引擎 + 极简 15 分钟防刷屏刹车（月硬性 → 周 → 日 → 小时）。"""

    _CHATTER_KEY = "chatter_brake"
    _RESERVOIR_KEY = "energy_reservoirs"

    def __init__(
        self,
        db: KatBotDB,
        cfg: EnergyConfig,
        session_cfg: SessionConfig,
        rhythm_cfg: RhythmConfig | None = None,
    ) -> None:
        self._db = db
        self._cfg = cfg
        self._session_cfg = session_cfg
        self._rhythm_cfg = rhythm_cfg
        self._sent_ts: list[float] = []
        self._load_chatter()
        _, _, _, _, _, warnings = resolve_validated_budgets(self._cfg, self._rhythm_cfg)
        for w in warnings:
            logger.warning("Token 四池预算校验告警: %s", w)

    def _load_chatter(self) -> None:
        raw = self._db.get_state(self._CHATTER_KEY)
        if not raw:
            legacy = self._db.get_state("homeostasis")
            if legacy and isinstance(legacy.get("sent_ts"), list):
                self._sent_ts = [float(x) for x in legacy["sent_ts"]]
            return
        self._sent_ts = [float(x) for x in (raw.get("sent_ts") or [])]

    def _save_chatter(self) -> None:
        self._db.set_state(self._CHATTER_KEY, {"sent_ts": self._sent_ts[-120:]})

    def _validated_budgets(self) -> tuple[int, int, int, int, float, list[str]]:
        return resolve_validated_budgets(self._cfg, self._rhythm_cfg)

    def _hydrate_reservoir(self, ts: float) -> _ReservoirState:
        """从现有 token_usage / token_feeds 历史平滑冷启动四池初始状态。"""
        b_h, b_d, b_w, b_m, _, _ = self._validated_budgets()
        m_key, m_start, _, _ = local_month_bounds(ts)
        day_key = local_day_key(ts)

        used_month = self._db.sum_effective_tokens_since(m_start)
        used_7d = self._db.sum_effective_tokens_since(ts - 7.0 * 86400.0)
        used_today = float(self._db.get_day_token_summary(day_key)["effective_tokens"])
        used_60m = self._db.sum_effective_tokens_since(ts - 3600.0)

        fed_month = self._db.sum_month_token_feeds(m_key)
        fed_today = self._db.sum_day_token_feeds(day_key)

        month_rem = max(0.0, float(b_m + fed_month) - used_month)
        week_rem = min(month_rem, max(0.0, float(b_w + fed_today) - used_7d))
        day_rem = min(week_rem, max(0.0, float(b_d + fed_today) - used_today))
        hour_rem = min(day_rem, max(0.0, float(b_h) - used_60m))

        return _ReservoirState(
            month_key=m_key,
            month_rem=month_rem,
            week_rem=week_rem,
            day_rem=day_rem,
            hour_rem=hour_rem,
            updated_at=ts,
            monthly_budget=b_m,
        )

    def _load_reservoir(self, ts: float, *, persist_cold_start: bool = True) -> tuple[_ReservoirState, bool]:
        """读取持久化四池状态；首次冷启动且库里已有历史消耗时以最近消耗时刻锚定并落盘，避免 ODE 回充被重置卡死。"""
        raw = self._db.get_state(self._RESERVOIR_KEY)
        if not raw or "month_rem" not in raw:
            last_usage_ts = self._db.get_last_token_usage_ts()
            if last_usage_ts is not None and last_usage_ts <= ts:
                st = self._hydrate_reservoir(last_usage_ts)
                if persist_cold_start:
                    self._save_reservoir(st)
                # 无论是否落盘，冷启动水合已汇总当前 token_feeds，返回 existed=False 避免 apply_feed 重复叠加
                return st, False
            return self._hydrate_reservoir(ts), False
        raw_upd = float(raw.get("updated_at", ts))
        if raw_upd <= 0.0 or raw_upd > ts + 3600.0:
            st = self._hydrate_reservoir(ts)
            if persist_cold_start:
                self._save_reservoir(st)
            return st, False
        return (
            _ReservoirState(
                month_key=str(raw.get("month_key") or local_month_bounds(ts)[0]),
                month_rem=max(0.0, float(raw.get("month_rem", 0.0))),
                week_rem=max(0.0, float(raw.get("week_rem", 0.0))),
                day_rem=max(0.0, float(raw.get("day_rem", 0.0))),
                hour_rem=max(0.0, float(raw.get("hour_rem", 0.0))),
                updated_at=raw_upd,
                monthly_budget=max(0, int(raw.get("monthly_budget") or 0)),
            ),
            True,
        )

    def _save_reservoir(self, st: _ReservoirState) -> None:
        self._db.set_state(
            self._RESERVOIR_KEY,
            {
                "month_key": st.month_key,
                "month_rem": round(st.month_rem, 2),
                "week_rem": round(st.week_rem, 2),
                "day_rem": round(st.day_rem, 2),
                "hour_rem": round(st.hour_rem, 2),
                "updated_at": st.updated_at,
                "monthly_budget": int(st.monthly_budget),
            },
        )

    def _compute_instant_rates(
        self,
        *,
        ts: float,
        month_rem: float,
        week_rem: float,
        day_rem: float,
        hour_rem: float,
        b_h: int,
        b_d_eff: int,
        b_w_eff: int,
        awake_h: float,
    ) -> tuple[float, float, float, float]:
        """计算当前瞬时级联释放流速：(月→周/天, 周→日/天, 日→时/时, 本月剩余天数)。"""
        _, _, m_end, _ = local_month_bounds(ts)
        rem_days = max(1.0, (m_end - ts) / 86400.0)

        cap_w = min(float(b_w_eff), month_rem)
        if week_rem < cap_w - 1e-6:
            gap_w = max(0.0, (b_w_eff - week_rem) / max(1.0, float(b_w_eff)))
            rate_mw_day = min(float(b_w_eff), (month_rem / rem_days) * (0.5 + 1.5 * gap_w))
        else:
            rate_mw_day = 0.0

        cap_d = min(float(b_d_eff), week_rem)
        if day_rem < cap_d - 1e-6:
            gap_d = max(0.0, (b_d_eff - day_rem) / max(1.0, float(b_d_eff)))
            rate_wd_day = min(float(b_d_eff) * 2.0, (week_rem / 7.0) * (0.5 + 1.5 * gap_d))
        else:
            rate_wd_day = 0.0

        cap_h = min(float(b_h), day_rem)
        if hour_rem < cap_h - 1e-6:
            gap_h = max(0.0, (b_h - hour_rem) / max(1.0, float(b_h)))
            rate_dh_hour = min(float(b_h) * 2.0, (day_rem / max(1.0, awake_h)) * (0.5 + 1.5 * gap_h))
        else:
            rate_dh_hour = 0.0

        return rate_mw_day, rate_wd_day, rate_dh_hour, rem_days

    def _evolve_reservoir(
        self,
        st: _ReservoirState,
        target_ts: float,
        *,
        b_h: int,
        b_d_eff: int,
        b_w_eff: int,
        b_m: int,
        awake_h: float,
    ) -> tuple[_ReservoirState, float, float, float, float]:
        """用连续阶梯微分方程将四池状态从 st.updated_at 平滑积分推进到 target_ts（无周期边界突变）。"""
        cur_t = st.updated_at
        m_key = st.month_key
        m_rem = max(0.0, st.month_rem)
        target_m_key, target_m_start, _, _ = local_month_bounds(target_ts)

        # 热修改 monthly_effective_budget 时，在同一自然月内平移 month_rem 余额
        if st.monthly_budget > 0 and st.monthly_budget != b_m and m_key == target_m_key:
            fed_cur_m = self._db.sum_month_token_feeds(m_key)
            m_rem = max(0.0, min(float(b_m + fed_cur_m), m_rem + float(b_m - st.monthly_budget)))

        w_rem = min(m_rem, max(0.0, st.week_rem))
        d_rem = min(w_rem, max(0.0, st.day_rem))
        h_rem = min(d_rem, max(0.0, st.hour_rem))

        if target_ts > cur_t:
            # 跨月快进：若 target_ts 落在更晚的自然月，解析直跳目标月初，避免多月/多年逐分钟循环卡死
            if target_m_key > m_key:
                total_gap = target_ts - cur_t
                gap_to_m_start = max(0.0, target_m_start - cur_t)
                if total_gap >= 7.0 * 86400.0 or gap_to_m_start > 86400.0:
                    m_key = target_m_key
                    fed_new_m = self._db.sum_month_token_feeds(m_key)
                    m_rem = float(b_m + fed_new_m)
                    if total_gap >= 7.0 * 86400.0:
                        w_rem = min(float(b_w_eff), m_rem)
                        d_rem = min(float(b_d_eff), w_rem)
                        h_rem = min(float(b_h), d_rem)
                    cur_t = max(cur_t, target_m_start)

            total_dt = max(0.0, target_ts - cur_t)
            while cur_t < target_ts:
                rem = target_ts - cur_t
                if (
                    m_key == target_m_key
                    and w_rem >= min(float(b_w_eff), m_rem) - 1e-6
                    and d_rem >= min(float(b_d_eff), w_rem) - 1e-6
                    and h_rem >= min(float(b_h), d_rem) - 1e-6
                ):
                    cur_t = target_ts
                    break

                if rem > 7.0 * 86400.0:
                    step_size = 21600.0
                elif rem > 86400.0:
                    step_size = 3600.0
                elif rem > 21600.0:
                    step_size = 1800.0
                elif total_dt <= 7200.0:
                    step_size = 60.0
                else:
                    step_size = 300.0

                dt = min(step_size, rem)
                next_t = cur_t + dt
                next_m_key, _, _, _ = local_month_bounds(next_t)
                if next_m_key != m_key:
                    # 跨月：仅重置硬性月度总额度，周/日/小时保持完全连续，由 ODE 平滑回充
                    m_key = next_m_key
                    fed_new_m = self._db.sum_month_token_feeds(m_key)
                    m_rem = float(b_m + fed_new_m)

                r_mw, r_wd, r_dh, _ = self._compute_instant_rates(
                    ts=cur_t,
                    month_rem=m_rem,
                    week_rem=w_rem,
                    day_rem=d_rem,
                    hour_rem=h_rem,
                    b_h=b_h,
                    b_d_eff=b_d_eff,
                    b_w_eff=b_w_eff,
                    awake_h=awake_h,
                )
                cap_w = min(float(b_w_eff), m_rem)
                w_rem = min(cap_w, w_rem + (r_mw / 86400.0) * dt)

                cap_d = min(float(b_d_eff), w_rem)
                d_rem = min(cap_d, d_rem + (r_wd / 86400.0) * dt)

                cap_h = min(float(b_h), d_rem)
                h_rem = min(cap_h, h_rem + (r_dh / 3600.0) * dt)

                cur_t = next_t

        evolved = _ReservoirState(
            month_key=m_key,
            month_rem=m_rem,
            week_rem=min(float(b_w_eff), min(m_rem, w_rem)),
            day_rem=min(float(b_d_eff), min(w_rem, d_rem)),
            hour_rem=min(float(b_h), min(d_rem, h_rem)),
            updated_at=max(st.updated_at, target_ts),
            monthly_budget=b_m,
        )
        r_mw, r_wd, r_dh, rem_days = self._compute_instant_rates(
            ts=evolved.updated_at,
            month_rem=evolved.month_rem,
            week_rem=evolved.week_rem,
            day_rem=evolved.day_rem,
            hour_rem=evolved.hour_rem,
            b_h=b_h,
            b_d_eff=b_d_eff,
            b_w_eff=b_w_eff,
            awake_h=awake_h,
        )
        return evolved, r_mw, r_wd, r_dh, rem_days

    def compute_effective_tokens(
        self,
        *,
        prompt_tokens: int,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> float:
        uncached = max(0, int(prompt_tokens) - int(cached_tokens))
        cached = max(0, int(cached_tokens))
        comp = max(0, int(completion_tokens))
        return (
            uncached * self._cfg.prompt_weight
            + cached * self._cfg.cached_weight
            + comp * self._cfg.completion_weight
        )

    _RECHARGE_KEY = "energy_recharging"

    def is_recharging(self) -> bool:
        raw = self._db.get_state(self._RECHARGE_KEY)
        return bool(raw.get("active", False)) if isinstance(raw, dict) else False

    def set_recharging(self, active: bool, now: float | None = None) -> None:
        ts = now if now is not None else time.time()
        self._db.set_state(self._RECHARGE_KEY, {"active": bool(active), "updated_at": ts})

    def _compute_effective_exit_pct(
        self,
        *,
        b_h: int,
        rem_day: float,
        rem_week: float,
        rem_month: float,
    ) -> tuple[float, float, float]:
        enter_pct = max(0.0, min(40.0, float(self._cfg.recharge_enter_pct)))
        exit_pct = max(enter_pct + 5.0, min(95.0, float(self._cfg.recharge_exit_pct)))
        upper_rem = min(rem_day, rem_week, rem_month)
        upper_cap_pct = (max(0.0, upper_rem) / max(1.0, float(b_h))) * 90.0
        if upper_cap_pct >= enter_pct + 2.0:
            eff_exit = min(exit_pct, upper_cap_pct)
        else:
            eff_exit = max(0.0, min(exit_pct, upper_cap_pct))
        return enter_pct, exit_pct, round(eff_exit, 1)

    def record_usage(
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
        """记录一次 LLM / Embedding 调用的真实 Token 消耗，并同步扣减四池连续余额。"""
        ts = now if now is not None else time.time()
        eff = self.compute_effective_tokens(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )
        if eff <= 0:
            return 0.0

        b_h, b_d, b_w, b_m, awake_h, _ = self._validated_budgets()
        st, _ = self._load_reservoir(ts)
        fed_today = self._db.sum_day_token_feeds(local_day_key(ts))
        evolved, _, _, _, _ = self._evolve_reservoir(
            st,
            ts,
            b_h=b_h,
            b_d_eff=b_d + fed_today,
            b_w_eff=b_w + fed_today,
            b_m=b_m,
            awake_h=awake_h,
        )

        m = meta or {}
        self._db.record_token_usage(
            ts=ts,
            day_key=local_day_key(ts),
            role=role,
            model=model,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            effective_tokens=eff,
            session_id=str(m.get("session_id") or ""),
            wake_reason=str(m.get("wake_reason") or ""),
            step_index=int(m.get("step_index") or 0),
            thinking_enabled=bool(m.get("thinking_enabled", False)),
            thinking_requested=bool(m.get("thinking_requested", False)),
            compact_chars=int(m.get("compact_chars") or 0),
        )

        evolved.month_rem = max(0.0, evolved.month_rem - eff)
        evolved.week_rem = min(evolved.month_rem, max(0.0, evolved.week_rem - eff))
        evolved.day_rem = min(evolved.week_rem, max(0.0, evolved.day_rem - eff))
        evolved.hour_rem = min(evolved.day_rem, max(0.0, evolved.hour_rem - eff))
        self._save_reservoir(evolved)
        # 检查是否跌破小时池进锁线
        hour_pct = (evolved.hour_rem / max(1.0, float(b_h))) * 100.0
        if hour_pct <= float(self._cfg.recharge_enter_pct) and not self.is_recharging():
            self.set_recharging(True, now=ts)
        return eff

    def apply_feed(self, amount: int, now: float | None = None) -> None:
        """开发者投喂 Token：立即叠加到月硬性总额与各子池当前余额（跨进程 SQLite WAL 热生效）。"""
        ts = now if now is not None else time.time()
        amt = float(max(0, int(amount)))
        if amt <= 0:
            return
        b_h, b_d, b_w, b_m, awake_h, _ = self._validated_budgets()
        st, existed = self._load_reservoir(ts)
        fed_today = self._db.sum_day_token_feeds(local_day_key(ts))
        if not existed:
            # 刚冷启动时 _hydrate_reservoir（或跨月演进）已汇总刚刚写入的 token_feeds，直接演进到 ts 保存即可，避免重复叠加
            evolved, _, _, _, _ = self._evolve_reservoir(
                st,
                ts,
                b_h=b_h,
                b_d_eff=b_d + fed_today,
                b_w_eff=b_w + fed_today,
                b_m=b_m,
                awake_h=awake_h,
            )
            self._save_reservoir(evolved)
            return
        evolved, _, _, _, _ = self._evolve_reservoir(
            st,
            ts,
            b_h=b_h,
            b_d_eff=b_d + fed_today,
            b_w_eff=b_w + fed_today,
            b_m=b_m,
            awake_h=awake_h,
        )
        evolved.month_rem += amt
        evolved.week_rem = min(evolved.month_rem, min(float(b_w + fed_today), evolved.week_rem + amt))
        evolved.day_rem = min(evolved.week_rem, min(float(b_d + fed_today), evolved.day_rem + amt))
        evolved.hour_rem = min(evolved.day_rem, min(float(b_h), evolved.hour_rem + amt))
        self._save_reservoir(evolved)

    def record_sent_messages(self, sent_timestamps: list[float], now: float | None = None) -> None:
        """仅登记近 15 分钟发言时间戳（极简防刷屏刹车）。"""
        ts = now if now is not None else time.time()
        cutoff = ts - 900.0
        self._sent_ts = [t for t in self._sent_ts if t >= cutoff]
        if sent_timestamps:
            self._sent_ts.extend(sent_timestamps)
        self._save_chatter()

    # 保留兼容签名，供旧测试/调用平滑过渡
    def record_session(
        self,
        *,
        started_at: float,
        ended_at: float,
        sent_timestamps: list[float],
    ) -> None:
        _ = started_at
        self.record_sent_messages(sent_timestamps, now=ended_at or time.time())

    def evaluate(
        self,
        now: float | None = None,
        *,
        is_admin_wake: bool = False,
        is_active: bool = False,
    ) -> EnergySnapshot:
        """实时计算四池连续 ODE Token 精力、四级降级策略与极简 15 分钟防刷屏配额。"""
        ts = now if now is not None else time.time()
        day = local_day_key(ts)
        m_key, m_start, _, _ = local_month_bounds(ts)

        b_h, b_d, b_w, b_m, awake_h, warnings = self._validated_budgets()

        used_60m = self._db.sum_effective_tokens_since(ts - 3600.0)
        day_sum = self._db.get_day_token_summary(day)
        used_today = float(day_sum["effective_tokens"])
        used_month = self._db.sum_effective_tokens_since(m_start)
        fed_today = self._db.sum_day_token_feeds(day)
        fed_month = self._db.sum_month_token_feeds(m_key)

        daily_eff_budget = b_d + max(0, fed_today)
        weekly_eff_budget = b_w + max(0, fed_today)
        monthly_eff_budget = b_m + max(0, fed_month)

        st, _ = self._load_reservoir(ts)
        evolved, r_mw, r_wd, r_dh, rem_days = self._evolve_reservoir(
            st,
            ts,
            b_h=b_h,
            b_d_eff=daily_eff_budget,
            b_w_eff=weekly_eff_budget,
            b_m=b_m,
            awake_h=awake_h,
        )

        rem_hour = max(0.0, evolved.hour_rem)
        rem_day = max(0.0, evolved.day_rem)
        rem_week = max(0.0, evolved.week_rem)
        rem_month = max(0.0, evolved.month_rem)

        cutoff_15m = ts - 900.0
        self._sent_ts = [t for t in self._sent_ts if t >= cutoff_15m]
        msgs_15m = len(self._sent_ts)

        base_max_msgs = (
            self._session_cfg.active_max_messages_sent
            if is_active
            else self._session_cfg.max_messages_sent
        )
        base_max_steps = (
            self._session_cfg.active_max_steps
            if is_active
            else self._session_cfg.max_steps
        )

        if not self._cfg.enabled:
            return EnergySnapshot(
                tier="abundant",
                energy=1.0,
                energy_pct=100.0,
                hour_energy=1.0,
                hour_energy_pct=100.0,
                day_energy=1.0,
                day_energy_pct=100.0,
                week_energy=1.0,
                week_energy_pct=100.0,
                month_energy=1.0,
                month_energy_pct=100.0,
                used_60m=round(used_60m, 1),
                hourly_budget=b_h,
                remaining_hour=round(float(b_h), 1),
                used_today=round(used_today, 1),
                daily_base_budget=b_d,
                fed_today=fed_today,
                daily_effective_budget=daily_eff_budget,
                remaining_today=round(float(daily_eff_budget), 1),
                weekly_budget=b_w,
                remaining_week=round(float(b_w), 1),
                used_month=round(used_month, 1),
                monthly_base_budget=b_m,
                fed_month=fed_month,
                monthly_effective_budget=monthly_eff_budget,
                remaining_month=round(float(monthly_eff_budget), 1),
                rate_m_to_w_per_day=0.0,
                rate_w_to_d_per_day=0.0,
                rate_d_to_h_per_hour=0.0,
                awake_hours=awake_h,
                month_remaining_days=round(rem_days, 2),
                budget_warnings=list(warnings),
                msgs_15m=msgs_15m,
                chatter_throttled=False,
                state_label="精力充沛 (100%)",
                min_unread_to_wake=1,
                tick_multiplier=1.0,
                at_cooldown_multiplier=1.0,
                at_energy_multiplier=1.0,
                allow_active=True,
                allow_skim_llm=True,
                consolidation_mode="normal",
                effective_max_messages=base_max_msgs,
                effective_max_steps=base_max_steps,
            )

        hour_energy = max(0.0, min(1.0, rem_hour / max(1.0, float(b_h))))
        day_energy = max(0.0, min(1.0, rem_day / max(1.0, float(daily_eff_budget))))
        week_energy = max(0.0, min(1.0, rem_week / max(1.0, float(weekly_eff_budget))))
        month_energy = max(0.0, min(1.0, rem_month / max(1.0, float(monthly_eff_budget))))
        energy = min(hour_energy, day_energy, week_energy, month_energy)

        # v1.8.0 小时池抗锯齿滞回充电锁（5% 进充电 -> 70% 出关；日/月末按上级余量防锁死）
        hour_pct = hour_energy * 100.0
        enter_pct, exit_pct, eff_exit_pct = self._compute_effective_exit_pct(
            b_h=b_h, rem_day=rem_day, rem_week=rem_week, rem_month=rem_month
        )
        recharging = self.is_recharging()
        if not recharging and hour_pct <= enter_pct:
            recharging = True
            self.set_recharging(True, now=ts)
        elif recharging and rem_hour > 0 and hour_pct >= eff_exit_pct:
            recharging = False
            self.set_recharging(False, now=ts)

        # 四级精力优雅降级
        if energy >= self._cfg.abundant_threshold:
            tier = "abundant"
            min_unread = 1
            tick_mult = 1.0
            at_cd_mult = 1.0
            at_e_mult = 1.0
            allow_active = True
            allow_skim = True
            cons_mode = "normal"
            eff_msgs = base_max_msgs
            eff_steps = base_max_steps
            tier_desc = "充沛"
        elif energy >= self._cfg.normal_threshold:
            tier = "normal"
            min_unread = 1 if is_active else 2
            tick_mult = 1.3
            at_cd_mult = 1.25
            at_e_mult = 1.0
            allow_active = True
            allow_skim = True
            cons_mode = "batched"
            eff_msgs = base_max_msgs
            eff_steps = base_max_steps
            tier_desc = "平稳"
        elif energy >= self._cfg.tired_threshold:
            tier = "tired"
            min_unread = 1 if is_active else 6
            tick_mult = 2.0
            at_cd_mult = 2.0
            at_e_mult = 0.6
            allow_active = True
            allow_skim = True
            cons_mode = "deferred"
            eff_msgs = max(3, round(base_max_msgs * 0.5)) if is_active else max(1, base_max_msgs - 1)
            eff_steps = max(10, base_max_steps - 6) if is_active else max(5, base_max_steps - 2)
            tier_desc = "有些疲惫，省着点聊"
        else:
            tier = "critical"
            min_unread = 9999  # 冻结普通心跳（仅开发者私聊/群@应急通道豁免）
            tick_mult = 2.5
            at_cd_mult = 2.5
            at_e_mult = 0.0  # 冻结普通群聊 @ / 私聊
            allow_active = False
            allow_skim = False  # 仅读 skim_cache 不调子模型
            cons_mode = "paused"
            eff_msgs = 2 if is_admin_wake else 0
            eff_steps = 5 if is_admin_wake else 4
            tier_desc = "电量告急（进入省电休眠，仅响应开发者私聊或群内@）"

        # 处于休整充电锁期间：无论小时池在 5%~70% 之间如何回升，未达出关线前不半死不活冒头
        if recharging and tier != "critical":
            min_unread = 9999
            tick_mult = 2.2
            at_cd_mult = 2.2
            at_e_mult = 0.0
            allow_active = False
            allow_skim = False
            cons_mode = "deferred"
            eff_msgs = 2 if is_admin_wake else 0
            eff_steps = 5 if is_admin_wake else 4
            tier_desc = f"休整充电中（时{round(hour_pct):.0f}%→{round(eff_exit_pct):.0f}%出关，仅响应开发者私聊或群内@）"

        # 极简 15 分钟防刷屏刹车（与 Token 精力正交，只收紧发言数，不干涉心跳与未读门槛）
        chatter_throttled = False
        if msgs_15m >= self._cfg.chatter_hard_msgs_15m:
            chatter_throttled = True
            cap = 3 if is_active else 1
            eff_msgs = min(eff_msgs, max(1 if is_admin_wake else 0, cap))
        elif msgs_15m >= self._cfg.chatter_soft_msgs_15m:
            chatter_throttled = True
            eff_msgs = max(1 if is_admin_wake else 0, eff_msgs - 1)

        chatter_hint = f"，近15分钟已说{msgs_15m}句请略克制" if chatter_throttled else ""
        label = (
            f"{round(energy * 100):.0f}%（{tier_desc} · "
            f"时{round(hour_energy * 100):.0f}% / 日{round(day_energy * 100):.0f}% / "
            f"周{round(week_energy * 100):.0f}% / 月{round(month_energy * 100):.0f}%{chatter_hint}）"
        )

        return EnergySnapshot(
            tier=tier,
            energy=round(energy, 4),
            energy_pct=round(energy * 100.0, 1),
            hour_energy=round(hour_energy, 4),
            hour_energy_pct=round(hour_energy * 100.0, 1),
            day_energy=round(day_energy, 4),
            day_energy_pct=round(day_energy * 100.0, 1),
            week_energy=round(week_energy, 4),
            week_energy_pct=round(week_energy * 100.0, 1),
            month_energy=round(month_energy, 4),
            month_energy_pct=round(month_energy * 100.0, 1),
            used_60m=round(used_60m, 1),
            hourly_budget=b_h,
            remaining_hour=round(rem_hour, 1),
            used_today=round(used_today, 1),
            daily_base_budget=b_d,
            fed_today=fed_today,
            daily_effective_budget=daily_eff_budget,
            remaining_today=round(rem_day, 1),
            weekly_budget=b_w,
            remaining_week=round(rem_week, 1),
            used_month=round(used_month, 1),
            monthly_base_budget=b_m,
            fed_month=fed_month,
            monthly_effective_budget=monthly_eff_budget,
            remaining_month=round(rem_month, 1),
            rate_m_to_w_per_day=round(r_mw, 1),
            rate_w_to_d_per_day=round(r_wd, 1),
            rate_d_to_h_per_hour=round(r_dh, 1),
            awake_hours=awake_h,
            month_remaining_days=round(rem_days, 2),
            budget_warnings=list(warnings),
            msgs_15m=msgs_15m,
            chatter_throttled=chatter_throttled,
            state_label=label,
            min_unread_to_wake=min_unread,
            tick_multiplier=tick_mult,
            at_cooldown_multiplier=at_cd_mult,
            at_energy_multiplier=at_e_mult,
            allow_active=allow_active,
            allow_skim_llm=allow_skim,
            consolidation_mode=cons_mode,
            effective_max_messages=eff_msgs,
            effective_max_steps=eff_steps,
            recharging=recharging,
            recharge_enter_pct=enter_pct,
            recharge_exit_pct=exit_pct,
            recharge_effective_exit_pct=eff_exit_pct,
        )


@dataclass(slots=True)
class PsycheSnapshot:
    """统一拟人身心状态快照（生物节律 + Token 四池精力 + 心情条 + 双死区自适应状态）。"""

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
    """统一拟人身心状态管理器：聚合生物节律、Token 四池精力、心情条、双死区自适应与开发者投喂。"""

    def __init__(
        self,
        db: KatBotDB,
        rhythm_cfg: RhythmConfig,
        energy_cfg: EnergyConfig,
        session_cfg: SessionConfig,
        *,
        homeostasis_cfg: HomeostasisConfig | None = None,
    ) -> None:
        _ = homeostasis_cfg  # 旧配置段保留兼容
        self._db = db
        self._rhythm_cfg = rhythm_cfg
        self._energy_cfg = energy_cfg
        self.rhythm = RhythmEngine(rhythm_cfg)
        self.energy_engine = TokenEnergyEngine(db, energy_cfg, session_cfg, rhythm_cfg)
        self.mood = MoodTracker(db, energy_cfg)
        self.energy_pace = EnergyPaceController(db, energy_cfg)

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
        e_snap = self.energy_engine.evaluate(
            ts, is_admin_wake=is_admin_wake, is_active=active_flag
        )
        m_snap = self.mood.evaluate(ts)
        ea_snap = self.energy_pace.evaluate(ts)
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

    def sample_adaptive_controllers(self, now: float | None = None) -> tuple[MoodSnapshot, EnergyAdaptiveSnapshot]:
        """推进心情与精力节奏两个死区自适应控制器（死区内严格零梯度）。"""
        ts = now if now is not None else time.time()
        m_snap = self.mood.sample_long_term(ts)
        e_snap = self.energy_engine.evaluate(ts)
        ea_snap = self.energy_pace.sample(e_snap, now=ts, is_sleeping=self.rhythm.is_sleep_hour(ts))
        return m_snap, ea_snap

    def reset_adaptive_controllers(self, now: float | None = None) -> dict[str, Any]:
        """将心情与精力双死区自适应状态系数一键重置回初始值 1.0 / 0.0。"""
        ts = now if now is not None else time.time()
        m_snap = self.mood.reset_adaptive(ts)
        ea_snap = self.energy_pace.reset_adaptive(ts)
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
        """开发者投喂 Token：提高当日剩余额度、小幅提升心情，并写入待 Bot 下次醒来感知的特殊事件。"""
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
        energy_snap = self.energy_engine.evaluate(ts)
        return {
            "feed": feed_rec,
            "mood": {
                "score": mood_snap.score,
                "label": mood_snap.label,
            },
            "energy": {
                "energy_pct": energy_snap.energy_pct,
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
                f"今日精力上限提升了，心情变好了 (+{float(f['mood_bonus']):.1f})！"
            )
        return "\n".join(lines)

    def maybe_decay(self, now: float | None = None) -> RhythmState:
        return self.rhythm.maybe_decay(now)

    def is_sleeping(self) -> bool:
        return self.rhythm.state == RhythmState.SLEEPING

    def should_ignore_at_during_sleep(self, now: float | None = None) -> bool:
        self.rhythm.maybe_decay(now)
        return self._rhythm_cfg.ignore_at_during_sleep and self.rhythm.state == RhythmState.SLEEPING

    def compute_at_cooldown(self, now: float | None = None) -> float:
        base = self._rhythm_cfg.at_wake_cooldown_sec
        return base * self.energy_engine.evaluate(now).at_cooldown_multiplier

    def compute_next_tick_delay(self, now: float | None = None) -> float:
        if self.rhythm.has_one_shot_override:
            return self.rhythm.next_tick_delay()
        delay = self.rhythm.next_tick_delay()
        if self.rhythm.state == RhythmState.ACTIVE:
            return delay
        e_mult = self.energy_engine.evaluate(now).tick_multiplier
        pace_mult = self.energy_pace.evaluate(now).tick_pace_mult
        return delay * e_mult * pace_mult

    def should_run_rest_maintenance(self, now: float | None = None) -> bool:
        return self.rhythm.should_run_rest_maintenance(now)

    def enter_active(self, now: float | None = None) -> bool:
        if not self.energy_engine.evaluate(now).allow_active:
            return False
        self.rhythm.enter_active(now)
        return True

    def on_strong_wake(self, now: float | None = None) -> None:
        self.rhythm.on_strong_wake(now)


# 向后兼容别名（旧名称指向新版 TokenEnergyEngine 与 EnergySnapshot）
HomeostasisMonitor = TokenEnergyEngine
HomeostasisSnapshot = EnergySnapshot
