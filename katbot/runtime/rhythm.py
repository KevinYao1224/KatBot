"""节律状态机（ACTIVE / RESTING / SLEEPING）。

模拟真人的周期性刷手机行为：
- ACTIVE（活跃期）：5-10 秒随机抖动检查未读，适合刚聊完天紧跟群聊节奏；
- RESTING（休息期）：低频随机巡检，减少空转与打扰；
- SLEEPING（深夜睡眠期）：极低频巡检，通常仅响应管理员或强唤醒。
"""

from __future__ import annotations

import datetime
import random
import time
from enum import Enum

from ..config import RhythmConfig


class RhythmState(str, Enum):
    ACTIVE = "active"
    RESTING = "resting"
    SLEEPING = "sleeping"


class RhythmEngine:
    """无 Token 成本的本地节律状态机。"""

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
        # 跨午夜区间，例如 23:00 ~ 07:00
        return hour >= start or hour < end

    def state_label(self) -> str:
        return {
            RhythmState.ACTIVE: "活跃期（正在刷手机）",
            RhythmState.RESTING: "休息期（偶尔看一眼手机）",
            RhythmState.SLEEPING: "深夜休眠（迷迷糊糊）",
        }[self.state]

    def on_strong_wake(self, now: float | None = None) -> None:
        """被 @ / 管理员消息 / 特殊私聊唤醒，立刻拉入活跃期并刷新活跃计时起点。"""
        ts = now if now is not None else time.time()
        self.state = RhythmState.ACTIVE
        self.active_since = ts
        self.last_interaction_at = ts
        self._one_shot_override_sec = None

    def on_session_finished(
        self,
        *,
        sent_any: bool,
        next_wake_hint: str = "normal",
        now: float | None = None,
    ) -> None:
        """根据本次 Session 的发言情况、累计活跃时长与模型主观意图调整节律状态。"""
        ts = now if now is not None else time.time()
        hint = (next_wake_hint or "normal").lower()

        if hint == "sleep":
            self.state = RhythmState.SLEEPING if self.is_sleep_hour(ts) else RhythmState.RESTING
            self.active_since = 0.0
            self._one_shot_override_sec = None
            return

        if sent_any or hint == "soon":
            # 若本轮活跃期已达到累计上限，自动退回休息期，防止陷入连环话痨循环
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
            if hint == "soon":
                self._one_shot_override_sec = random.uniform(
                    self._cfg.active_tick_min_sec,
                    self._cfg.active_tick_max_sec,
                )
            return

        # 潜水没说话时，按空闲时长自然滑落
        self.maybe_decay(ts)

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
