"""自我统计与社交电量负反馈稳态控制器（HomeostasisMonitor）。

核心思想（类人社交电量 / 负反馈稳态）：
1. **滑动窗口自我统计（0 Token、持久化到 SQLite runtime_state）**：
   - 统计近期 15 分钟 / 60 分钟的发言条数；
   - 统计近期 30 分钟内的活跃时间占比（Session 总运行耗时 / 1800s）；
   - 统计距离上一次实际发言的静默时长。
2. **动态负反馈调节（Homeostatic Feedback）**：
   - **短期过热（发话偏多 / 活跃占比过高）** → 社交疲劳度上升 → 硬性抬高触发门槛：
     * 提高普通心跳所需的最小未读条数（`min_unread_to_wake`: 1 -> 3 -> 6）；
     * 拉长心跳巡检间隔（`tick_multiplier`: 1.0x -> 2.5x）；
     * 拉长非管理员 `@Bot` 冷却时间（`at_cooldown_multiplier`: 1.0x -> 2.5x）；
     * 收紧单次 Session 发言条数配额（最低压到 1 条，极端过热压到 0 条强制潜水，管理员唤醒保底 1 条）。
   - **自然恢复**：旧记录滑出时间窗口后，疲劳度平滑归零，自动恢复正常节奏。
   - **久未发言正补偿**：长时间（如 45 分钟以上）未发言且活跃占比很低时，略微上浮单次发言配额（+1）与步数上限（+2），
     让久违冒泡的那一次能自然多聊一两句，之后再由负反馈拉回稳态。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ..config import HomeostasisConfig, SessionConfig
from ..store.db import KatBotDB


@dataclass(slots=True)
class HomeostasisSnapshot:
    """某一时刻的自我统计快照与动态调节结果。"""

    msgs_15m: int
    msgs_60m: int
    active_ratio_30m: float  # [0.0, 1.0] 近 30 分钟内处于 Session 运行的时间占比
    quiet_minutes: float  # 距离上次实际发消息过去了多少分钟
    fatigue: float  # [-0.4, 1.0]：负值=精力充沛，0=正常，正值=聊累需要冷却
    state_label: str  # 人类可读体感（注入 Wake 上下文）

    # 负反馈输出控制量
    min_unread_to_wake: int
    tick_multiplier: float
    at_cooldown_multiplier: float
    effective_max_messages: int
    effective_max_steps: int


class HomeostasisMonitor:
    """带持久化的轻量自我统计与负反馈控制器。"""

    _STATE_KEY = "homeostasis"
    _RETENTION_SEC = 7200.0  # 仅保留最近 2 小时滚动记录，防止状态膨胀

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
    ) -> HomeostasisSnapshot:
        """实时计算自我统计指标与负反馈调节后的触发门槛/配额。"""
        ts = now if now is not None else time.time()
        self._prune(ts)

        base_max_msgs = self._session_cfg.max_messages_sent
        base_max_steps = self._session_cfg.max_steps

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

        # 1. 计算短期过热负荷（来自发言密度 + 活跃时间占比）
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

        # 2. 计算久未发言恢复/充沛补偿（仅在无过热负荷时生效）
        if overload > 0.05:
            fatigue = overload
        elif (
            quiet_minutes >= self._cfg.quiet_boost_minutes
            and active_ratio_30m <= self._cfg.target_active_ratio_30m * 0.5
        ):
            # 静默越久越充沛，上限 -0.4
            boost_span = max(15.0, self._cfg.quiet_boost_minutes)
            fatigue = -min(0.4, 0.2 + 0.2 * min(1.0, (quiet_minutes - self._cfg.quiet_boost_minutes) / boost_span))
        else:
            fatigue = 0.0

        # 3. 将 fatigue 映射为具体硬门槛与配额控制量
        if fatigue >= 0.75:
            # 高疲劳冷却态：大幅抬高门槛，仅允许极少发言或纯潜水，管理员保底 1 条
            min_unread = self._cfg.high_fatigue_min_unread
            tick_mult = self._cfg.max_tick_multiplier
            at_mult = self._cfg.max_tick_multiplier
            eff_msgs = 1 if is_admin_wake else max(0, min(1, base_max_msgs - 1))
            eff_steps = max(4, base_max_steps - 2)
            label = f"社交电量偏低（近15分钟已说{msgs_15m}句，活跃占比{active_ratio_30m:.0%}，建议多潜水少接话）"
        elif fatigue >= 0.25:
            # 轻中度疲劳：温和抬高未读门槛、拉长巡检与冷却、发言配额收紧为 1 条
            min_unread = self._cfg.mid_fatigue_min_unread
            tick_mult = 1.0 + (self._cfg.max_tick_multiplier - 1.0) * fatigue
            at_mult = 1.0 + (self._cfg.max_tick_multiplier - 1.0) * fatigue
            eff_msgs = max(1, base_max_msgs - 1)
            eff_steps = max(5, base_max_steps - 1)
            label = f"刚聊了一阵子（近15分钟已说{msgs_15m}句，活跃占比{active_ratio_30m:.0%}，稍微克制点）"
        elif fatigue <= -0.15:
            # 长时间没冒泡：略微增加单次配额与步数，允许这次稍微多聊一两句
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
