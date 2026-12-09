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
import math
import random
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..config import EnergyConfig, HomeostasisConfig, RhythmConfig, SessionConfig
from ..store.db import KatBotDB
from ..utils import format_relative_time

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
    """Token 双池精力引擎 + 极简防刷屏刹车的实时评估快照。"""

    tier: str  # "abundant" | "normal" | "tired" | "critical"
    energy: float  # [0.0, 1.0] = min(hour_energy, day_energy)
    energy_pct: float  # [0.0, 100.0]
    hour_energy: float  # [0.0, 1.0]
    hour_energy_pct: float
    day_energy: float  # [0.0, 1.0]
    day_energy_pct: float

    used_60m: float
    hourly_budget: int
    used_today: float
    daily_base_budget: int
    fed_today: int
    daily_effective_budget: int
    remaining_today: float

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

    @property
    def fatigue(self) -> float:
        """向后兼容派生属性：fatigue = 1 - energy ∈ [0, 1]。"""
        return round(max(0.0, min(1.0, 1.0 - self.energy)), 3)


@dataclass(slots=True)
class MoodSnapshot:
    """连续心情条实时快照（已应用向中性基线的时间回归）。"""

    score: float  # [0.0, 100.0]
    label: str
    last_vibe: str
    updated_at: float


class MoodTracker:
    """带时间自然回归的连续心情条（持久化到 runtime_state['mood']）。"""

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
            )
        base_score = float(raw.get("score", baseline))
        updated_at = float(raw.get("updated_at", ts))
        last_vibe = str(raw.get("last_vibe") or "neutral")

        age_hours = max(0.0, (ts - updated_at) / 3600.0)
        half_life = max(0.5, float(self._cfg.mood_half_life_hours))
        decayed = baseline + (base_score - baseline) * math.exp(-age_hours * math.log(2.0) / half_life)
        clamped = round(max(0.0, min(100.0, decayed)), 1)
        return MoodSnapshot(
            score=clamped,
            label=self.score_to_label(clamped),
            last_vibe=last_vibe,
            updated_at=updated_at,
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
        new_score = round(max(0.0, min(100.0, cur.score + float(delta))), 1)
        new_vibe = vibe or cur.last_vibe
        self._db.set_state(
            self._STATE_KEY,
            {
                "score": new_score,
                "last_vibe": new_vibe,
                "updated_at": ts,
            },
        )
        return MoodSnapshot(
            score=new_score,
            label=self.score_to_label(new_score),
            last_vibe=new_vibe,
            updated_at=ts,
        )


class TokenEnergyEngine:
    """Token 双池精力引擎 + 极简 15 分钟防刷屏刹车（取代旧版 HomeostasisMonitor）。"""

    _CHATTER_KEY = "chatter_brake"

    def __init__(
        self,
        db: KatBotDB,
        cfg: EnergyConfig,
        session_cfg: SessionConfig,
    ) -> None:
        self._db = db
        self._cfg = cfg
        self._session_cfg = session_cfg
        self._sent_ts: list[float] = []
        self._load_chatter()

    def _load_chatter(self) -> None:
        raw = self._db.get_state(self._CHATTER_KEY)
        if not raw:
            # 兼容迁移：若旧库还有 homeostasis 的 sent_ts，顺手读取一次
            legacy = self._db.get_state("homeostasis")
            if legacy and isinstance(legacy.get("sent_ts"), list):
                self._sent_ts = [float(x) for x in legacy["sent_ts"]]
            return
        self._sent_ts = [float(x) for x in (raw.get("sent_ts") or [])]

    def _save_chatter(self) -> None:
        self._db.set_state(self._CHATTER_KEY, {"sent_ts": self._sent_ts[-120:]})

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

    def record_usage(
        self,
        *,
        role: str,
        model: str,
        prompt_tokens: int,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        now: float | None = None,
    ) -> float:
        """记录一次 LLM / Embedding 调用的真实 Token 消耗并返回等效消耗值。"""
        ts = now if now is not None else time.time()
        eff = self.compute_effective_tokens(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )
        if eff <= 0:
            return 0.0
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
        )
        return eff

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
        """实时计算双池 Token 精力、四级降级策略与极简 15 分钟防刷屏配额。"""
        ts = now if now is not None else time.time()
        day = local_day_key(ts)

        used_60m = self._db.sum_effective_tokens_since(ts - 3600.0)
        day_sum = self._db.get_day_token_summary(day)
        used_today = float(day_sum["effective_tokens"])
        fed_today = self._db.sum_day_token_feeds(day)

        hourly_budget = max(1000, int(self._cfg.hourly_effective_budget))
        daily_base = max(5000, int(self._cfg.daily_effective_budget))
        daily_eff_budget = daily_base + max(0, fed_today)
        remaining_today = max(0.0, daily_eff_budget - used_today)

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
                used_60m=round(used_60m, 1),
                hourly_budget=hourly_budget,
                used_today=round(used_today, 1),
                daily_base_budget=daily_base,
                fed_today=fed_today,
                daily_effective_budget=daily_eff_budget,
                remaining_today=round(remaining_today, 1),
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

        hour_energy = max(0.0, min(1.0, 1.0 - used_60m / hourly_budget))
        day_energy = max(0.0, min(1.0, 1.0 - used_today / daily_eff_budget))
        energy = min(hour_energy, day_energy)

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
            min_unread = 9999  # 冻结普通心跳（仅开发者/特殊私聊/计划豁免）
            tick_mult = 2.5
            at_cd_mult = 2.5
            at_e_mult = 0.0  # 冻结普通群友 @
            allow_active = False
            allow_skim = False  # 仅读 skim_cache 不调子模型
            cons_mode = "paused"
            eff_msgs = 2 if is_admin_wake else 0
            eff_steps = 5 if is_admin_wake else 4
            tier_desc = "电量告急（进入省电休眠，仅响应开发者/特别对象）"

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
            f"本小时剩{round(hour_energy * 100):.0f}% / 今日剩{round(day_energy * 100):.0f}%{chatter_hint}）"
        )

        return EnergySnapshot(
            tier=tier,
            energy=round(energy, 4),
            energy_pct=round(energy * 100.0, 1),
            hour_energy=round(hour_energy, 4),
            hour_energy_pct=round(hour_energy * 100.0, 1),
            day_energy=round(day_energy, 4),
            day_energy_pct=round(day_energy * 100.0, 1),
            used_60m=round(used_60m, 1),
            hourly_budget=hourly_budget,
            used_today=round(used_today, 1),
            daily_base_budget=daily_base,
            fed_today=fed_today,
            daily_effective_budget=daily_eff_budget,
            remaining_today=round(remaining_today, 1),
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
        )


@dataclass(slots=True)
class PsycheSnapshot:
    """统一拟人身心状态快照（生物节律 + Token 双池精力 + 心情条）。"""

    rhythm_state: RhythmState
    rhythm_label: str
    energy: EnergySnapshot
    mood: MoodSnapshot
    combined_label: str

    @property
    def homeostasis(self) -> EnergySnapshot:
        """向后兼容别名，指向 TokenEnergyEngine 产出的 EnergySnapshot。"""
        return self.energy


class PsycheStateManager:
    """统一拟人身心状态管理器：聚合生物节律、Token 双池精力、心情条与开发者投喂。"""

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
        self.energy_engine = TokenEnergyEngine(db, energy_cfg, session_cfg)
        self.mood = MoodTracker(db, energy_cfg)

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
        r_label = self.rhythm.state_label()
        return PsycheSnapshot(
            rhythm_state=self.rhythm.state,
            rhythm_label=r_label,
            energy=e_snap,
            mood=m_snap,
            combined_label=(
                f"{r_label} | 精力：{e_snap.state_label} | "
                f"心情：{m_snap.score:.0f}/100（{m_snap.label}）"
            ),
        )

    def record_llm_usage(
        self,
        *,
        role: str,
        model: str,
        prompt_tokens: int,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        now: float | None = None,
    ) -> float:
        return self.energy_engine.record_usage(
            role=role,
            model=model,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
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
                "day_energy_pct": energy_snap.day_energy_pct,
                "daily_effective_budget": energy_snap.daily_effective_budget,
                "remaining_today": energy_snap.remaining_today,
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
        return delay * self.energy_engine.evaluate(now).tick_multiplier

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
