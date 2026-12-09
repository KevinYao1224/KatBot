"""[状态域 6] 拟人身心状态管理器（PsycheStateManager：生物节律 + 社交电量负反馈稳态）。

将原本分散在 `runtime/rhythm.py` 与 `runtime/homeostasis.py` 的两套拟人身心机制统一聚合：
1. `RhythmEngine`：ACTIVE / RESTING / SLEEPING 生物节律状态机；
2. `HomeostasisMonitor`：滑动窗口自我统计与社交电量负反馈稳态控制器（持久化到 `runtime_state['homeostasis']`）；
3. `PsycheStateManager`：统一对外产出 `PsycheSnapshot` 与调度/配额控制量。
"""

from __future__ import annotations

import datetime
import random
import time
from dataclasses import dataclass
from enum import Enum

from ..config import HomeostasisConfig, RhythmConfig, SessionConfig
from ..store.db import KatBotDB


class RhythmState(str, Enum):
    ACTIVE = "active"
    RESTING = "resting"
    SLEEPING = "sleeping"


class RhythmEngine:
    """无 Token 成本的本地生物节律状态机。"""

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

    def on_strong_wake(self, now: float | None = None) -> None:
        """显式强拉入活跃期（仅供外部或手动调用；常规唤醒默认由模型自主决定是否进 ACTIVE）。"""
        self.enter_active(now)

    @staticmethod
    def resolve_next_mode(next_mode: str = "", next_wake_hint: str = "") -> str:
        """统一归一化退出模式：支持新参数 next_mode 与旧参数 next_wake_hint。"""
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
        now: float | None = None,
    ) -> None:
        """根据模型自主选择的 next_mode 调整节律状态（彻底与是否回复消息 sent_any 解耦）。

        - `rest` / `sleep`：退出或不进入 ACTIVE，直接回到休息期（深夜则睡眠期），即使本轮发过消息也绝不进 ACTIVE；
        - `active`：进入或保持 ACTIVE，按活跃期约 30s 心跳继续巡检（受 active_max_duration_sec 上限保护）；
        - `active_soon`：进入或保持 ACTIVE，休息十几秒（12-18s）后再来发言一轮。
        """
        _ = sent_any  # 显式保留兼容签名，但回复消息与是否进入 ACTIVE 彻底解耦
        ts = now if now is not None else time.time()
        mode = self.resolve_next_mode(next_mode=next_mode, next_wake_hint=next_wake_hint)

        if mode in ("rest", "sleep"):
            self.state = RhythmState.SLEEPING if self.is_sleep_hour(ts) else RhythmState.RESTING
            self.active_since = 0.0
            self._one_shot_override_sec = None
            return

        # mode in ("active", "active_soon")
        if (
            self.state == RhythmState.ACTIVE
            and self.active_since > 0
            and (ts - self.active_since) >= self._cfg.active_max_duration_sec
        ):
            self.state = RhythmState.SLEEPING if self.is_sleep_hour(ts) else RhythmState.RESTING
            self.active_since = 0.0
            self._one_shot_override_sec = None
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
        """检查活跃能量是否因空闲或超过单轮活跃时长上限而衰减回休息/睡眠状态。"""
        ts = now if now is not None else time.time()
        if self.state == RhythmState.ACTIVE:
            idle_expired = (ts - self.last_interaction_at) >= self._cfg.active_idle_decay_sec
            max_active_expired = (
                self.active_since > 0
                and (ts - self.active_since) >= self._cfg.active_max_duration_sec
            )
            if idle_expired or max_active_expired:
                self.state = RhythmState.SLEEPING if self.is_sleep_hour(ts) else RhythmState.RESTING
                self.active_since = 0.0
        elif self.state == RhythmState.RESTING and self.is_sleep_hour(ts):
            self.state = RhythmState.SLEEPING
        elif self.state == RhythmState.SLEEPING and not self.is_sleep_hour(ts):
            self.state = RhythmState.RESTING
        return self.state

    def next_tick_delay(self) -> float:
        """计算距离下一次 L0 轻量心跳的随机抖动等待秒数。"""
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
class HomeostasisSnapshot:
    """某一时刻的自我统计快照与动态调节结果。"""

    msgs_15m: int
    msgs_60m: int
    active_ratio_30m: float
    quiet_minutes: float
    fatigue: float
    state_label: str

    min_unread_to_wake: int
    tick_multiplier: float
    at_cooldown_multiplier: float
    effective_max_messages: int
    effective_max_steps: int


class HomeostasisMonitor:
    """带持久化的轻量自我统计与社交电量负反馈控制器。"""

    _STATE_KEY = "homeostasis"
    _RETENTION_SEC = 7200.0

    def __init__(
        self,
        db: KatBotDB,
        cfg: HomeostasisConfig,
        session_cfg: SessionConfig,
    ) -> None:
        self._db = db
        self._cfg = cfg
        self._session_cfg = session_cfg
        self._sent_ts: list[float] = []
        self._sessions: list[dict[str, float]] = []
        self._last_sent_at: float = 0.0
        self._load()

    def _load(self) -> None:
        raw = self._db.get_state(self._STATE_KEY)
        if not raw:
            return
        self._sent_ts = [float(x) for x in (raw.get("sent_ts") or [])]
        self._sessions = [
            {
                "start": float(s.get("start", 0.0)),
                "end": float(s.get("end", 0.0)),
                "sent": float(s.get("sent", 0.0)),
            }
            for s in (raw.get("sessions") or [])
            if isinstance(s, dict)
        ]
        self._last_sent_at = float(raw.get("last_sent_at") or 0.0)
        self._prune(time.time())

    def _save(self) -> None:
        self._db.set_state(
            self._STATE_KEY,
            {
                "sent_ts": self._sent_ts[-200:],
                "sessions": self._sessions[-120:],
                "last_sent_at": self._last_sent_at,
            },
        )

    def _prune(self, now: float) -> None:
        cutoff = now - self._RETENTION_SEC
        self._sent_ts = [t for t in self._sent_ts if t >= cutoff]
        self._sessions = [s for s in self._sessions if s["end"] >= cutoff]

    def get_recent_sessions(self, now: float | None = None) -> list[dict[str, float]]:
        """返回近 2 小时滑动窗口内的 Session 运行记录（只读副本，供 WebUI 观测）。"""
        self._prune(now if now is not None else time.time())
        return [dict(s) for s in self._sessions]

    def record_session(
        self,
        *,
        started_at: float,
        ended_at: float,
        sent_timestamps: list[float],
    ) -> None:
        """在每次 Agent Session 结束后登记本次运行耗时与实际发言时间戳。"""
        now = ended_at or time.time()
        self._prune(now)
        self._sessions.append(
            {
                "start": started_at,
                "end": max(started_at, ended_at),
                "sent": float(len(sent_timestamps)),
            }
        )
        if sent_timestamps:
            self._sent_ts.extend(sent_timestamps)
            self._last_sent_at = max(self._last_sent_at, max(sent_timestamps))
        self._save()

    def _compute_active_ratio(self, now: float, window_sec: float = 1800.0) -> float:
        win_start = now - window_sec
        active_sec = 0.0
        for s in self._sessions:
            overlap_start = max(win_start, s["start"])
            overlap_end = min(now, s["end"])
            if overlap_end > overlap_start:
                active_sec += overlap_end - overlap_start
        return min(1.0, active_sec / window_sec)

    def evaluate(
        self,
        now: float | None = None,
        *,
        is_admin_wake: bool = False,
        is_active: bool = False,
    ) -> HomeostasisSnapshot:
        """实时计算自我统计指标与负反馈调节后的触发门槛/配额（区分非活跃轻聊与 ACTIVE 连续发言）。"""
        ts = now if now is not None else time.time()
        self._prune(ts)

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

        msgs_15m = sum(1 for t in self._sent_ts if (ts - t) <= 900.0)
        msgs_60m = sum(1 for t in self._sent_ts if (ts - t) <= 3600.0)
        active_ratio_30m = self._compute_active_ratio(ts, 1800.0)
        quiet_minutes = (ts - self._last_sent_at) / 60.0 if self._last_sent_at > 0 else 999.0

        if not self._cfg.enabled:
            return HomeostasisSnapshot(
                msgs_15m=msgs_15m,
                msgs_60m=msgs_60m,
                active_ratio_30m=active_ratio_30m,
                quiet_minutes=quiet_minutes,
                fatigue=0.0,
                state_label="正常",
                min_unread_to_wake=1,
                tick_multiplier=1.0,
                at_cooldown_multiplier=1.0,
                effective_max_messages=base_max_msgs,
                effective_max_steps=base_max_steps,
            )

        soft_15m = max(1, self._cfg.soft_msgs_15m)
        hard_15m = max(soft_15m + 1, self._cfg.hard_msgs_15m)
        soft_60m = max(soft_15m + 2, self._cfg.soft_msgs_60m)

        msg_pressure_15m = max(0.0, (msgs_15m - soft_15m + 1) / (hard_15m - soft_15m + 1))
        msg_pressure_60m = max(0.0, (msgs_60m - soft_60m) / max(4.0, float(soft_60m)))
        ratio_pressure = max(
            0.0,
            (active_ratio_30m - self._cfg.target_active_ratio_30m)
            / max(0.05, self._cfg.max_active_ratio_30m - self._cfg.target_active_ratio_30m),
        )
        overload = min(1.0, max(msg_pressure_15m, 0.7 * msg_pressure_60m + 0.5 * ratio_pressure))

        if overload > 0.05:
            fatigue = overload
        elif (
            quiet_minutes >= self._cfg.quiet_boost_minutes
            and active_ratio_30m <= self._cfg.target_active_ratio_30m * 0.5
        ):
            boost_span = max(15.0, self._cfg.quiet_boost_minutes)
            fatigue = -min(
                0.4,
                0.2 + 0.2 * min(1.0, (quiet_minutes - self._cfg.quiet_boost_minutes) / boost_span),
            )
        else:
            fatigue = 0.0

        if fatigue >= 0.75:
            min_unread = 1 if is_active else self._cfg.high_fatigue_min_unread
            tick_mult = self._cfg.max_tick_multiplier
            at_mult = self._cfg.max_tick_multiplier
            if is_active:
                eff_msgs = max(3, round(base_max_msgs * 0.45))
                eff_steps = max(10, base_max_steps - 6)
            else:
                eff_msgs = 1 if is_admin_wake else max(0, min(1, base_max_msgs - 1))
                eff_steps = max(4, base_max_steps - 2)
            label = f"社交电量偏低（近15分钟已说{msgs_15m}句，活跃占比{active_ratio_30m:.0%}，建议多潜水少接话）"
        elif fatigue >= 0.25:
            min_unread = 1 if is_active else self._cfg.mid_fatigue_min_unread
            tick_mult = 1.0 + (self._cfg.max_tick_multiplier - 1.0) * fatigue
            at_mult = 1.0 + (self._cfg.max_tick_multiplier - 1.0) * fatigue
            if is_active:
                eff_msgs = max(4, round(base_max_msgs * 0.7))
                eff_steps = max(14, base_max_steps - 4)
            else:
                eff_msgs = max(1, base_max_msgs - 1)
                eff_steps = max(5, base_max_steps - 1)
            label = f"刚聊了一阵子（近15分钟已说{msgs_15m}句，活跃占比{active_ratio_30m:.0%}，稍微克制点）"
        elif fatigue <= -0.15:
            min_unread = 1
            tick_mult = 0.9
            at_mult = 1.0
            eff_msgs = base_max_msgs + self._cfg.quiet_quota_bonus
            eff_steps = base_max_steps + self._cfg.quiet_steps_bonus
            quiet_desc = (
                f"已安静约{int(quiet_minutes)}分钟" if self._last_sent_at > 0 else "刚上线精力充足"
            )
            label = f"精力充沛（{quiet_desc}，遇到有趣话题可以稍微多搭一两句）"
        else:
            min_unread = 1
            tick_mult = 1.0
            at_mult = 1.0
            eff_msgs = base_max_msgs
            eff_steps = base_max_steps
            label = f"正常（近15分钟发言{msgs_15m}句，近期活跃占比{active_ratio_30m:.0%}）"

        return HomeostasisSnapshot(
            msgs_15m=msgs_15m,
            msgs_60m=msgs_60m,
            active_ratio_30m=active_ratio_30m,
            quiet_minutes=quiet_minutes,
            fatigue=round(fatigue, 3),
            state_label=label,
            min_unread_to_wake=min_unread,
            tick_multiplier=round(tick_mult, 2),
            at_cooldown_multiplier=round(at_mult, 2),
            effective_max_messages=eff_msgs,
            effective_max_steps=eff_steps,
        )


@dataclass(slots=True)
class PsycheSnapshot:
    """统一拟人身心状态快照（节律 + 社交电量）。"""

    rhythm_state: RhythmState
    rhythm_label: str
    homeostasis: HomeostasisSnapshot
    combined_label: str


class PsycheStateManager:
    """统一拟人身心状态管理器：聚合生物节律（Rhythm）与社交电量（Homeostasis）。"""

    def __init__(
        self,
        db: KatBotDB,
        rhythm_cfg: RhythmConfig,
        homeostasis_cfg: HomeostasisConfig,
        session_cfg: SessionConfig,
    ) -> None:
        self._rhythm_cfg = rhythm_cfg
        self.rhythm = RhythmEngine(rhythm_cfg)
        self.homeostasis = HomeostasisMonitor(db, homeostasis_cfg, session_cfg)

    def evaluate(
        self,
        now: float | None = None,
        *,
        is_admin_wake: bool = False,
        is_active: bool | None = None,
    ) -> PsycheSnapshot:
        active_flag = (
            is_active if is_active is not None else (self.rhythm.state == RhythmState.ACTIVE)
        )
        h_snap = self.homeostasis.evaluate(
            now, is_admin_wake=is_admin_wake, is_active=active_flag
        )
        r_label = self.rhythm.state_label()
        return PsycheSnapshot(
            rhythm_state=self.rhythm.state,
            rhythm_label=r_label,
            homeostasis=h_snap,
            combined_label=f"{r_label} | 社交电量：{h_snap.state_label}",
        )

    def maybe_decay(self, now: float | None = None) -> RhythmState:
        return self.rhythm.maybe_decay(now)

    def is_sleeping(self) -> bool:
        return self.rhythm.state == RhythmState.SLEEPING

    def should_ignore_at_during_sleep(self, now: float | None = None) -> bool:
        self.rhythm.maybe_decay(now)
        return self._rhythm_cfg.ignore_at_during_sleep and self.rhythm.state == RhythmState.SLEEPING

    def compute_at_cooldown(self, now: float | None = None) -> float:
        base = self._rhythm_cfg.at_wake_cooldown_sec
        return base * self.homeostasis.evaluate(now).at_cooldown_multiplier

    def compute_next_tick_delay(self, now: float | None = None) -> float:
        # 若模型主动选择了“歇十几秒再来一轮”（active_soon），保留精准短间隔不被疲劳倍率拉伸
        if self.rhythm.has_one_shot_override:
            return self.rhythm.next_tick_delay()
        delay = self.rhythm.next_tick_delay()
        # ACTIVE 状态下保持约 30s 稳定心跳；RESTING / SLEEPING 叠加社交电量负反馈倍率
        if self.rhythm.state == RhythmState.ACTIVE:
            return delay
        return delay * self.homeostasis.evaluate(now).tick_multiplier

    def should_run_rest_maintenance(self, now: float | None = None) -> bool:
        return self.rhythm.should_run_rest_maintenance(now)

    def enter_active(self, now: float | None = None) -> None:
        self.rhythm.enter_active(now)

    def on_strong_wake(self, now: float | None = None) -> None:
        self.rhythm.on_strong_wake(now)

    def record_session_and_update_rhythm(
        self,
        *,
        started_at: float,
        ended_at: float,
        sent_timestamps: list[float],
        next_wake_hint: str = "normal",
    ) -> None:
        self.homeostasis.record_session(
            started_at=started_at,
            ended_at=ended_at,
            sent_timestamps=sent_timestamps,
        )
        self.rhythm.on_session_finished(
            sent_any=len(sent_timestamps) > 0,
            next_wake_hint=next_wake_hint,
            now=ended_at,
        )
