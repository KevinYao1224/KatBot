"""v1.10.0 拟人社交电量 + 在线成本自校准 + 5h/月弹性配额引擎（katbot.state.energy）。

设计核心（解耦财务配额与拟人精力，引入 PFM 脉冲频率调制闭环）：
1. **Layer 1 财务配额层（进度归一化月预算 + 5h 弹性保险丝）**：
   - `B_day* = rem_month / max(1, rem_days)` 与 `month_health = B_day* / planned_daily`，
     匀速消费到月底依然保持 `month_health == 1.0`，根治“月末必萎靡/停机”；
   - 5h 滑动窗口（支持手动设定或自动推导为 `B_day* × window_5h_ratio`）仅作突发脉冲保险丝
     （余量 ≤ 10% 进财务冷却，滑回 ≥ 40% 解锁），平时绿灯不干涉拟人节律。
2. **Layer 2 拟人社交电量层（Rhythm-Coupled Social Battery + PFM 占空比自适应）**：
   - `social_battery ∈ [0, 100]` 按节律状态线性回血（绝无“越近满血回得越慢”的平衡点陷阱）：
     - `SLEEPING` 深度回血，保证睡醒满血；
     - `RESTING` 按预算可持续波次均匀回血；
   - 按真实社交耗神度（发言条数 + 活跃分钟数 + 轻微 Token 认知负荷）放电，纯潜水巡检几乎不掉电。
3. **在线成本自校准器（OnlineCostCalibrator，0 LLM / 纯统计比率 EMA）**：
   - 实时测算 `tokens_per_pt`（每消耗 1 点社交电量实际消耗的全部等效 Token）与
     `tokens_per_peek`（每次 RESTING 空转巡检消耗的等效 Token），内置冷启动先验、Winsorize
     异常截断与模型/提示词/思考模式环境指纹；
   - 自动前馈推算白天回血速率与 `RESTING` 巡检倍率，换模型、改架构、缓存命中波动都能零静差收敛；
   - 收敛先验可随配置包 `[calibration]` 脱敏导出并在同指纹新实例上免磨合冷启动。

付费请求在发出前按本地自然月已入账的等效 Token 裁定，不受拟人开关或管理员身份影响。
上限为配置月额度（至少 10,000）加本月投喂；调试月偏置只能收紧，不能追加额度。
按供应商返回的用量及收账时的本地月份计入，不是金额上限。已提交给 HTTP 客户端的请求
（含连接池排队）无法在此撤回；未返回用量也无法预扣，供应商账单可能超出本地账本。
本地账本触顶后不再向 HTTP 客户端提交新请求。
未命中输入、缓存输入和输出分别按配置权重入账；推理 Token 已含在输出，不重复累加。
"""

from __future__ import annotations

import datetime
import logging
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..config import CalibrationConfig, EnergyConfig, RhythmConfig, SessionConfig
from ..llm.base import BaseLLMClient, LLMBudgetExhausted
from ..llm.thinking import summarize_thinking_fingerprint
from ..store.db import KatBotDB
from .planner import RhythmPlanner, RhythmPlanSnapshot

if TYPE_CHECKING:
    from ..config import KatBotConfig
    from ..prompts.manager import PromptManager
    from ..tools.registry import ToolBroker

logger = logging.getLogger(__name__)

_WAVE_POINTS = 70.0  # 1 个标准满血水群波次的等效社交耗电量（如 100% -> 30%）
_DEFAULT_TOKENS_PER_PT = 1000.0  # 默认冷启动先验：约 70k 等效 Token / 满血波
_DEFAULT_TOKENS_PER_PEEK = 6000.0  # 默认冷启动先验：约 6k 等效 Token / 休息期空转巡检
_DEFAULT_PRIOR_WAVES = 1.5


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


def is_sleep_hour_at(ts: float, rhythm_cfg: RhythmConfig | None) -> bool:
    """判断给定时间戳是否处于配置的睡眠时段。"""
    if rhythm_cfg is None:
        return False
    hour = datetime.datetime.fromtimestamp(ts).hour
    start = int(rhythm_cfg.sleep_start_hour) % 24
    end = int(rhythm_cfg.sleep_end_hour) % 24
    if start == end:
        return False
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def compute_calibration_fingerprint(cfg: KatBotConfig | None) -> tuple[str, str, str]:
    """提取当前运行环境的成本指纹：(main_model, prompt_pack, thinking_mode)。"""
    if cfg is None:
        return "", "", ""
    try:
        main_r = cfg.llm.route("main")
        model = (main_r.model or "").strip()
        t_mode = summarize_thinking_fingerprint(cfg)
    except Exception:
        model = ""
        t_mode = ""
    pack = (getattr(cfg.prompts, "pack", "") or "Basic").strip()
    return model, pack, t_mode


def resolve_validated_budgets(
    energy_cfg: EnergyConfig,
    rhythm_cfg: RhythmConfig | None = None,
) -> tuple[int, int, int, int, float, list[str]]:
    """校验并规范化 v1.10.0 财务配额（月度硬总额度 + 5h 弹性保险丝窗口）。

    保持返回 6 元组签名 `(eff_5h, planned_daily, est_weekly, b_m, awake_h, warnings)` 以兼容现有调用方。
    """
    awake_h = compute_awake_hours(rhythm_cfg)
    warnings: list[str] = []

    raw_m = int(energy_cfg.monthly_effective_budget)
    b_m = max(10_000, raw_m)
    if raw_m < 10_000:
        warnings.append(f"月度硬总额度({raw_m:,}) 过低，已提升至最小安全下限 10,000")

    planned_daily = max(1_000, int(round(b_m / 30.0)))
    est_weekly = min(b_m, max(planned_daily, int(round(b_m * 7.0 / 30.0))))

    raw_5h = int(getattr(energy_cfg, "window_5h_budget", 0) or 0)
    ratio_5h = max(0.15, min(2.0, float(getattr(energy_cfg, "window_5h_ratio", 0.55) or 0.55)))
    if raw_5h > 0:
        b_5h = raw_5h
        if b_5h > b_m:
            warnings.append(f"5h 窗口基准额度({b_5h:,}) > 月度硬总额度({b_m:,})，已钳制为 {b_m:,}")
            b_5h = b_m
        elif b_5h < 5_000:
            warnings.append(f"5h 窗口基准额度({b_5h:,}) 过低，已提升至 5,000")
            b_5h = 5_000
    else:
        b_5h = min(b_m, max(10_000, int(round(planned_daily * ratio_5h))))

    return b_5h, planned_daily, est_weekly, b_m, awake_h, warnings


@dataclass(slots=True)
class CalibrationSnapshot:
    """在线成本自校准器实时快照（零隐私，可直接写入配置包 [calibration] 供冷启动免磨合）。"""

    tokens_per_pt: float  # 每消耗 1 点社交电量对应的实测等效 Token
    tokens_per_peek: float  # 每次 RESTING 空转巡检对应的实测等效 Token
    est_tokens_per_wave: float  # 估算 1 个标准满血波次（70 点）消耗的等效 Token
    sample_waves: float  # 累计折合观测波次（先验置信度）
    peek_samples: float  # 累计空转巡检样本数
    source_model: str  # 标定指纹：主模型名
    prompt_pack: str  # 标定指纹：提示词包名
    thinking_mode: str  # 标定指纹："off" | "dynamic" | "always"
    seed_source: str  # "default" | "pack_exact" | "pack_partial" | "local" | "model_switched"
    fingerprint_match: str  # "exact" | "partial" | "none"
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens_per_pt": round(self.tokens_per_pt, 2),
            "tokens_per_peek": round(self.tokens_per_peek, 1),
            "est_tokens_per_wave": round(self.est_tokens_per_wave, 0),
            "sample_waves": round(self.sample_waves, 2),
            "peek_samples": round(self.peek_samples, 1),
            "source_model": self.source_model,
            "prompt_pack": self.prompt_pack,
            "thinking_mode": self.thinking_mode,
            "seed_source": self.seed_source,
            "fingerprint_match": self.fingerprint_match,
            "updated_at": self.updated_at,
        }


@dataclass(slots=True)
class EnergySnapshot:
    """v1.10.0 拟人社交电量 + 在线成本自校准 + 5h/月弹性配额实时评估快照。"""

    tier: str  # "abundant" | "normal" | "tired" | "critical"
    energy: float  # [0.0, 1.0] 当前综合可用精力（财务绿灯时等于 battery_pct/100）
    energy_pct: float  # [0.0, 100.0]

    # Layer 2：拟人社交电量与 PFM 自适应派生速率
    battery_pct: float
    sleep_rate_per_hour: float
    rest_rate_per_hour: float
    sustainable_waves_per_day: float
    operating_regime: str  # "budget_abundant" | "budget_constrained"
    idle_tick_mult: float

    # Layer 1：5h 弹性保险丝窗口 + 进度归一化月度预算
    used_5h: float
    window_5h_budget: int
    remaining_5h: float
    window_5h_pct: float
    window_5h_cooldown: bool
    window_5h_enter_pct: float
    window_5h_exit_pct: float

    used_month: float
    monthly_base_budget: int
    fed_month: int
    monthly_effective_budget: int
    remaining_month: float
    month_remaining_days: float
    month_health: float  # 进度归一化月度健康度（匀速消费=1.0，绝不月末萎靡）
    daily_target_budget: float  # 本月剩余日均可用额度 B_day* = rem_month / rem_days
    month_exhausted: bool

    calibration: CalibrationSnapshot

    # 向后兼容视图字段（供旧 WebUI/CLI/测试及下游模块平滑读取）
    hour_energy: float  # = battery_pct / 100.0
    hour_energy_pct: float  # = battery_pct
    day_energy: float  # = window_5h_pct / 100.0
    day_energy_pct: float  # = window_5h_pct
    week_energy: float  # = min(1.0, month_health)
    week_energy_pct: float  # = min(100.0, month_health * 100.0)
    month_energy: float  # = rem_month / monthly_effective_budget
    month_energy_pct: float

    used_60m: float
    hourly_budget: int  # = window_5h_budget
    remaining_hour: float  # = remaining_5h
    used_today: float
    daily_base_budget: int  # = planned_daily
    fed_today: int
    daily_effective_budget: int  # = round(daily_target_budget)
    remaining_today: float  # = max(0, daily_target_budget - used_today)
    weekly_budget: int
    remaining_week: float

    rate_m_to_w_per_day: float
    rate_w_to_d_per_day: float
    rate_d_to_h_per_hour: float
    awake_hours: float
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

    # 休整充能锁状态（涵盖社交电量小憩与 5h 保险丝冷却）
    recharging: bool = False
    recharge_reason: str = ""  # "" | "battery_nap" | "window_5h_fuse" | "month_exhausted"
    recharge_enter_pct: float = 15.0
    recharge_exit_pct: float = 70.0
    recharge_effective_exit_pct: float = 70.0
    plan: RhythmPlanSnapshot | None = None

    @property
    def fatigue(self) -> float:
        """向后兼容派生属性：fatigue = 1 - energy ∈ [0, 1]。"""
        return round(max(0.0, min(1.0, 1.0 - self.energy)), 3)


@dataclass(slots=True)
class EnergyAdaptiveSnapshot:
    """精力自适应节奏派生快照（v1.10.0 直接由在线成本自校准与月度健康度派生，无黑盒振荡）。"""

    energy_ema: float  # [0.0, 1.0] 当前社交电量水位
    deadband_zone: str  # "budget_abundant" | "budget_constrained"
    tick_pace_mult: float  # 乘入 RESTING 心跳间隔 [1.0, 4.0]
    at_willingness_mult: float  # 乘入个体 @/普通私聊概率门控 [0.65, 1.25]
    proactive_pace_mult: float  # 乘入主动挑起话题速率 [0.50, 1.30]
    updated_at: float


class OnlineCostCalibrator:
    """在线成本自校准器（持久化于 runtime_state['energy_calibration']）。

    核心特性：
    - 比率型双 EMA（EW-RLS）：`tokens_per_pt = ema_tok / ema_pts`，抗除零、自动打包全部后台消耗；
    - Winsorize 异常截断：防止单次异常超长调用污染后续两天的回血速率；
    - 环境指纹校验：结合 `[calibration]` 先验实现同模型 0 磨合冷启动、换模型自动速适应。
    """

    _STATE_KEY = "energy_calibration"

    def __init__(
        self,
        db: KatBotDB,
        full_cfg: KatBotConfig | None = None,
    ) -> None:
        self._db = db
        self._full_cfg = full_cfg

    def set_full_config(self, full_cfg: KatBotConfig | None) -> None:
        self._full_cfg = full_cfg

    def _current_fingerprint(self) -> tuple[str, str, str]:
        return compute_calibration_fingerprint(self._full_cfg)

    def _prior_config(self) -> CalibrationConfig | None:
        if self._full_cfg is None:
            return None
        cal = getattr(self._full_cfg, "calibration", None)
        if cal is not None and float(getattr(cal, "tokens_per_pt", 0.0) or 0.0) > 0.0:
            return cal
        return None

    @staticmethod
    def _match_fingerprint(
        prior_model: str,
        prior_pack: str,
        prior_tmode: str,
        cur_model: str,
        cur_pack: str,
        cur_tmode: str,
    ) -> str:
        """比较标定指纹与当前环境指纹，返回 'exact' | 'partial' | 'none'。"""
        pm = (prior_model or "").strip().lower()
        cm = (cur_model or "").strip().lower()
        pt = (prior_tmode or "").strip().lower()
        ct = (cur_tmode or "").strip().lower()
        pp = (prior_pack or "").strip().lower()
        cp = (cur_pack or "").strip().lower()

        if not pm and not cm:
            return "exact"
        if pm and cm and pm == cm:
            if not pt or not ct or pt == ct:
                return "exact"
            return "partial"
        if pp and cp and pp == cp:
            return "partial"
        return "none"

    def _build_seed_state(self, ts: float, *, force_default: bool = False) -> dict[str, Any]:
        cur_m, cur_p, cur_t = self._current_fingerprint()
        prior = None if force_default else self._prior_config()

        if prior is not None and prior.tokens_per_pt > 0.0:
            match = self._match_fingerprint(
                prior.source_model,
                prior.prompt_pack,
                prior.thinking_mode,
                cur_m,
                cur_p,
                cur_t,
            )
            tpp = max(50.0, min(100_000.0, float(prior.tokens_per_pt)))
            tpeek = (
                max(200.0, min(200_000.0, float(prior.tokens_per_peek)))
                if prior.tokens_per_peek > 0.0
                else _DEFAULT_TOKENS_PER_PEEK
            )
            if match == "exact":
                prior_waves = max(1.5, min(6.0, 0.35 * max(2.0, float(prior.sample_waves or 4.0))))
                seed_src = "pack_exact"
                peek_n = min(12.0, prior_waves * 2.0)
            else:
                # 换模型或思考模式改变：仅作极弱参考先验，触发快速自校准
                prior_waves = 1.0
                seed_src = "pack_partial"
                peek_n = 1.5
            ema_pts = prior_waves * _WAVE_POINTS
            return {
                "ema_tok": round(ema_pts * tpp, 2),
                "ema_pts": round(ema_pts, 3),
                "sample_waves": round(prior_waves, 3),
                "local_waves": 0.0,
                "peek_ema_tok": round(tpeek, 2),
                "peek_samples": round(peek_n, 2),
                "pending_tokens": 0.0,
                "source_model": cur_m or prior.source_model,
                "prompt_pack": cur_p or prior.prompt_pack,
                "thinking_mode": cur_t or prior.thinking_mode,
                "seed_source": seed_src,
                "updated_at": ts,
            }

        ema_pts = _DEFAULT_PRIOR_WAVES * _WAVE_POINTS
        return {
            "ema_tok": round(ema_pts * _DEFAULT_TOKENS_PER_PT, 2),
            "ema_pts": round(ema_pts, 3),
            "sample_waves": _DEFAULT_PRIOR_WAVES,
            "local_waves": 0.0,
            "peek_ema_tok": _DEFAULT_TOKENS_PER_PEEK,
            "peek_samples": 1.5,
            "pending_tokens": 0.0,
            "source_model": cur_m,
            "prompt_pack": cur_p,
            "thinking_mode": cur_t,
            "seed_source": "default",
            "updated_at": ts,
        }

    def _load(self, ts: float, *, persist_if_missing: bool = False) -> dict[str, Any]:
        raw = self._db.get_state(self._STATE_KEY)
        if not isinstance(raw, dict) or "ema_tok" not in raw or "ema_pts" not in raw:
            seeded = self._build_seed_state(ts)
            if persist_if_missing:
                self._db.set_state(self._STATE_KEY, seeded)
            return seeded

        st = {
            "ema_tok": max(1.0, float(raw.get("ema_tok", _DEFAULT_PRIOR_WAVES * _WAVE_POINTS * _DEFAULT_TOKENS_PER_PT))),
            "ema_pts": max(1.0, float(raw.get("ema_pts", _DEFAULT_PRIOR_WAVES * _WAVE_POINTS))),
            "sample_waves": max(0.0, float(raw.get("sample_waves", 0.0))),
            "local_waves": max(0.0, float(raw.get("local_waves", 0.0))),
            "peek_ema_tok": max(200.0, float(raw.get("peek_ema_tok", _DEFAULT_TOKENS_PER_PEEK))),
            "peek_samples": max(0.0, float(raw.get("peek_samples", 1.0))),
            "pending_tokens": max(0.0, float(raw.get("pending_tokens", 0.0))),
            "source_model": str(raw.get("source_model") or "").strip(),
            "prompt_pack": str(raw.get("prompt_pack") or "").strip(),
            "thinking_mode": str(raw.get("thinking_mode") or "").strip(),
            "seed_source": str(raw.get("seed_source") or "local").strip(),
            "updated_at": float(raw.get("updated_at", ts)),
        }

        # 检测运行期主模型或思考模式变化（如手动改了 config.toml）
        cur_m, cur_p, cur_t = self._current_fingerprint()
        if cur_m and st["source_model"] and (
            st["source_model"].lower() != cur_m.lower()
            or (cur_t and st["thinking_mode"] and st["thinking_mode"].lower() != cur_t.lower())
        ):
            st = self._adapt_to_fingerprint_change(st, cur_m, cur_p, cur_t, ts)
            if persist_if_missing:
                self._db.set_state(self._STATE_KEY, st)
        return st

    def _adapt_to_fingerprint_change(
        self,
        st: dict[str, Any],
        cur_m: str,
        cur_p: str,
        cur_t: str,
        ts: float,
    ) -> dict[str, Any]:
        """模型或思考模式切换时：若配置包正好携带新模型精准先验则直接切入，否则软衰减旧样本加速重学。"""
        prior = self._prior_config()
        if prior is not None and prior.tokens_per_pt > 0.0:
            match = self._match_fingerprint(
                prior.source_model,
                prior.prompt_pack,
                prior.thinking_mode,
                cur_m,
                cur_p,
                cur_t,
            )
            if match == "exact":
                seeded = self._build_seed_state(ts)
                seeded["pending_tokens"] = st.get("pending_tokens", 0.0)
                return seeded

        old_tpp = st["ema_tok"] / max(1.0, st["ema_pts"])
        decayed_waves = max(0.5, min(1.0, st["sample_waves"] * 0.2))
        decayed_pts = decayed_waves * _WAVE_POINTS
        return {
            "ema_tok": round(decayed_pts * old_tpp, 2),
            "ema_pts": round(decayed_pts, 3),
            "sample_waves": round(decayed_waves, 3),
            "local_waves": 0.0,
            "peek_ema_tok": round(st["peek_ema_tok"], 2),
            "peek_samples": round(max(1.0, min(2.0, st["peek_samples"] * 0.2)), 2),
            "pending_tokens": st.get("pending_tokens", 0.0),
            "source_model": cur_m,
            "prompt_pack": cur_p,
            "thinking_mode": cur_t,
            "seed_source": "model_switched",
            "updated_at": ts,
        }

    def on_config_changed(self, full_cfg: KatBotConfig, now: float | None = None) -> CalibrationSnapshot:
        """热应用配置包/配置变更时的三档先验融合规则。"""
        ts = now if now is not None else time.time()
        self._full_cfg = full_cfg
        raw = self._db.get_state(self._STATE_KEY)
        cur_m, cur_p, cur_t = self._current_fingerprint()

        if not isinstance(raw, dict) or "ema_tok" not in raw:
            seeded = self._build_seed_state(ts)
            self._db.set_state(self._STATE_KEY, seeded)
            return self.snapshot(ts)

        local_waves = float(raw.get("local_waves") or 0.0)
        stored_m = str(raw.get("source_model") or "").strip()
        stored_t = str(raw.get("thinking_mode") or "").strip()
        fp_changed = bool(
            cur_m
            and stored_m
            and (
                stored_m.lower() != cur_m.lower()
                or (cur_t and stored_t and stored_t.lower() != cur_t.lower())
            )
        )

        prior = self._prior_config()
        if local_waves < 3.0 and prior is not None and prior.tokens_per_pt > 0.0:
            # 本机尚未跑熟（<3 波）：直接采纳新配置包先验实现零磨合
            seeded = self._build_seed_state(ts)
            seeded["pending_tokens"] = float(raw.get("pending_tokens") or 0.0)
            self._db.set_state(self._STATE_KEY, seeded)
        elif fp_changed:
            # 本机已跑熟，但切换了模型或思考模式：走指纹切换融合规则
            st = self._load(ts, persist_if_missing=False)
            adapted = self._adapt_to_fingerprint_change(st, cur_m, cur_p, cur_t, ts)
            self._db.set_state(self._STATE_KEY, adapted)
        # 否则（本机已跑熟且未换模型）：保留本机实测 EMA，不被外部先验倒退覆盖
        return self.snapshot(ts)

    def add_pending_tokens(self, effective_tokens: float, now: float | None = None) -> None:
        """每次 LLM/Embedding 计费时累计待归因 Token，确保后台记忆巩固与速览不漏账。"""
        eff = max(0.0, float(effective_tokens))
        if eff <= 0.0:
            return
        ts = now if now is not None else time.time()
        st = self._load(ts, persist_if_missing=True)
        st["pending_tokens"] = round(st["pending_tokens"] + eff, 2)
        self._db.set_state(self._STATE_KEY, st)

    def record_session(
        self,
        *,
        session_tokens: float,
        battery_drained: float,
        is_idle_peek: bool,
        now: float | None = None,
    ) -> CalibrationSnapshot:
        """单次 Session 结束时在线更新单耗 EMA（自动区分休息期空转巡检与真实社交波次）。"""
        ts = now if now is not None else time.time()
        st = self._load(ts, persist_if_missing=True)
        cur_m, cur_p, cur_t = self._current_fingerprint()
        sess_tok = max(0.0, float(session_tokens))
        drained = max(0.0, float(battery_drained))

        if is_idle_peek:
            if sess_tok > 0.0:
                cur_peek = max(200.0, st["peek_ema_tok"])
                lo_mult = 0.20 if st["peek_samples"] < 4.0 else 0.30
                hi_mult = 4.0 if st["peek_samples"] < 4.0 else 3.0
                clipped_peek = max(cur_peek * lo_mult, min(cur_peek * hi_mult, sess_tok))
                alpha = 0.28 if st["peek_samples"] < 8.0 else 0.12
                st["peek_ema_tok"] = round(cur_peek * (1.0 - alpha) + clipped_peek * alpha, 2)
                st["peek_samples"] = round(min(1000.0, st["peek_samples"] + 1.0), 2)
                # 从 pending_tokens 中扣除已单独归入空转巡检的 Token，避免重复计入 tokens_per_pt
                st["pending_tokens"] = round(max(0.0, st["pending_tokens"] - sess_tok), 2)
                st["updated_at"] = ts
                if cur_m:
                    st["source_model"] = cur_m
                if cur_p:
                    st["prompt_pack"] = cur_p
                if cur_t:
                    st["thinking_mode"] = cur_t
                self._db.set_state(self._STATE_KEY, st)
            return self.snapshot(ts)

        if drained >= 1.0:
            accounted_tok = max(sess_tok, st["pending_tokens"])
            st["pending_tokens"] = 0.0
            if accounted_tok > 0.0:
                cur_tpp = st["ema_tok"] / max(1.0, st["ema_pts"])
                obs_tpp = accounted_tok / drained
                # Winsorize 异常截断：冷启动宽幅快速跟踪，成熟期防极端单次突发污染
                is_fast = st["local_waves"] < 6.0
                lo_m = 0.20 if is_fast else 0.25
                hi_m = 3.5 if is_fast else 3.0
                clipped_tpp = max(50.0, min(100_000.0, max(cur_tpp * lo_m, min(cur_tpp * hi_m, obs_tpp))))
                clipped_tok = clipped_tpp * drained

                wave_w = min(1.5, drained / _WAVE_POINTS)
                horizon_waves = 5.0 if is_fast else 18.0
                decay = math.exp(-wave_w / horizon_waves)

                st["ema_tok"] = round(max(50.0, st["ema_tok"] * decay + clipped_tok), 2)
                st["ema_pts"] = round(max(1.0, st["ema_pts"] * decay + drained), 3)
                st["sample_waves"] = round(min(1000.0, st["sample_waves"] + wave_w), 3)
                st["local_waves"] = round(min(1000.0, st["local_waves"] + wave_w), 3)
                if st["local_waves"] >= 2.0:
                    st["seed_source"] = "local"
                if cur_m:
                    st["source_model"] = cur_m
                if cur_p:
                    st["prompt_pack"] = cur_p
                if cur_t:
                    st["thinking_mode"] = cur_t
                st["updated_at"] = ts
                self._db.set_state(self._STATE_KEY, st)

        return self.snapshot(ts)

    def reset(self, now: float | None = None, *, ignore_pack_prior: bool = True) -> CalibrationSnapshot:
        """一键重置在线成本自校准器（默认回到内置默认先验重新学习）。"""
        ts = now if now is not None else time.time()
        seeded = self._build_seed_state(ts, force_default=ignore_pack_prior)
        self._db.set_state(self._STATE_KEY, seeded)
        return self.snapshot(ts)

    def snapshot(self, now: float | None = None) -> CalibrationSnapshot:
        ts = now if now is not None else time.time()
        st = self._load(ts, persist_if_missing=False)
        tpp = max(50.0, min(100_000.0, st["ema_tok"] / max(1.0, st["ema_pts"])))
        tpeek = max(200.0, min(200_000.0, st["peek_ema_tok"]))
        cur_m, cur_p, cur_t = self._current_fingerprint()
        fp_match = self._match_fingerprint(
            st["source_model"],
            st["prompt_pack"],
            st["thinking_mode"],
            cur_m,
            cur_p,
            cur_t,
        )
        return CalibrationSnapshot(
            tokens_per_pt=round(tpp, 2),
            tokens_per_peek=round(tpeek, 1),
            est_tokens_per_wave=round(tpp * _WAVE_POINTS, 0),
            sample_waves=round(st["sample_waves"], 2),
            peek_samples=round(st["peek_samples"], 1),
            source_model=st["source_model"] or cur_m,
            prompt_pack=st["prompt_pack"] or cur_p,
            thinking_mode=st["thinking_mode"] or cur_t,
            seed_source=st["seed_source"],
            fingerprint_match=fp_match,
            updated_at=st["updated_at"],
        )

    def sync_to_config_if_drifted(self, full_cfg: KatBotConfig | None = None, now: float | None = None) -> bool:
        """将已收敛的实测先验同步回内存 cfg.calibration（变化 >=10% 时返回 True 供持久化）。"""
        cfg = full_cfg or self._full_cfg
        if cfg is None:
            return False
        ts = now if now is not None else time.time()
        snap = self.snapshot(ts)
        if snap.sample_waves < 2.0:
            return False
        cal = cfg.calibration
        prev_tpp = float(cal.tokens_per_pt or 0.0)
        prev_peek = float(cal.tokens_per_peek or 0.0)
        tpp_drifted = prev_tpp <= 0.0 or abs(snap.tokens_per_pt - prev_tpp) / max(1.0, prev_tpp) >= 0.10
        peek_drifted = prev_peek <= 0.0 or abs(snap.tokens_per_peek - prev_peek) / max(1.0, prev_peek) >= 0.12
        fp_drifted = (cal.source_model != snap.source_model) or (cal.thinking_mode != snap.thinking_mode)
        if not (tpp_drifted or peek_drifted or fp_drifted):
            return False
        cal.tokens_per_pt = snap.tokens_per_pt
        cal.tokens_per_peek = snap.tokens_per_peek
        cal.source_model = snap.source_model
        cal.prompt_pack = snap.prompt_pack
        cal.thinking_mode = snap.thinking_mode
        cal.sample_waves = snap.sample_waves
        cal.calibrated_at = ts
        return True


@dataclass(slots=True)
class _SocialBatteryState:
    """持久化在 SQLite runtime_state['social_battery'] 中的拟人社交电量与财务冷却状态。"""

    battery: float  # [0.0, 100.0]
    recharging: bool  # 社交电量小憩充能锁
    window_cooldown: bool  # 5h 保险丝财务冷却锁
    month_key: str
    month_offset: float  # 调试台手动调节月余量时的偏移量（跨月自动清零）
    window_5h_offset: float  # 调试台手动调节 5h 余量时的偏移量
    updated_at: float


class TokenEnergyEngine:
    """v1.10.0 拟人社交电量 + 在线成本自校准 + 5h/月弹性配额引擎 + 15 分钟防刷屏刹车。"""

    _CHATTER_KEY = "chatter_brake"
    _BATTERY_KEY = "social_battery"
    _RECHARGE_KEY = "energy_recharging"

    def __init__(
        self,
        db: KatBotDB,
        cfg: EnergyConfig,
        session_cfg: SessionConfig,
        rhythm_cfg: RhythmConfig | None = None,
        *,
        full_cfg: KatBotConfig | None = None,
    ) -> None:
        self._db = db
        self._cfg = cfg
        self._session_cfg = session_cfg
        self._rhythm_cfg = rhythm_cfg
        self._full_cfg = full_cfg
        self.calibrator = OnlineCostCalibrator(db, full_cfg=full_cfg)
        self.planner: RhythmPlanner | None = (
            RhythmPlanner(db, full_cfg=full_cfg) if full_cfg is not None else None
        )
        self._sent_ts: list[float] = []
        self._load_chatter()
        _, _, _, _, _, warnings = resolve_validated_budgets(self._cfg, self._rhythm_cfg)
        for w in warnings:
            logger.warning("Token 预算校验告警: %s", w)

    def _use_planner(self) -> bool:
        """是否由新版第一性原理滚动节律规划器单轨接管（避免同时维护已退场的旧社交电量双轨）。"""
        return bool(getattr(self._cfg, "planner_enabled", True)) and self.planner is not None

    def set_full_config(self, full_cfg: KatBotConfig | None) -> None:
        self._full_cfg = full_cfg
        self.calibrator.set_full_config(full_cfg)
        if full_cfg is not None:
            if self.planner is None:
                self.planner = RhythmPlanner(self._db, full_cfg=full_cfg)
            else:
                self.planner.set_full_config(full_cfg)

    def bind_planner_runtime(
        self,
        *,
        prompts: PromptManager | None = None,
        broker: ToolBroker | None = None,
    ) -> None:
        """绑定 PromptManager 与 ToolBroker，使规划器能实时测量当前提示词与工具 Schema 的真实静态 Token。"""
        if self._full_cfg is not None and self.planner is None:
            self.planner = RhythmPlanner(self._db, full_cfg=self._full_cfg)
        if self.planner is not None and self._full_cfg is not None:
            self.planner.set_full_config(self._full_cfg, prompts=prompts, broker=broker)

    def on_config_changed(self, full_cfg: KatBotConfig, now: float | None = None) -> CalibrationSnapshot:
        """配置包/运行期配置热变更后同步刷新在线成本自校准器并立即重算今日节律排期。"""
        self._full_cfg = full_cfg
        self._cfg = full_cfg.energy
        self._session_cfg = full_cfg.session
        self._rhythm_cfg = full_cfg.rhythm
        if self.planner is None:
            self.planner = RhythmPlanner(self._db, full_cfg=full_cfg)
        else:
            self.planner.set_full_config(full_cfg)
        ts = now if now is not None else time.time()
        self.planner.replan(ts, month_offset=self.get_console_month_offset(ts))
        if self._use_planner():
            return self.calibrator.snapshot(ts)
        return self.calibrator.on_config_changed(full_cfg, now=ts)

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

    def _load_battery(self, ts: float) -> _SocialBatteryState:
        m_key, _, _, _ = local_month_bounds(ts)
        raw = self._db.get_state(self._BATTERY_KEY)
        if not isinstance(raw, dict) or "battery" not in raw:
            # 首次升级/冷启动：满血 100% 起步（绝不继承旧 ODE 的半残水位）
            return _SocialBatteryState(
                battery=100.0,
                recharging=False,
                window_cooldown=False,
                month_key=m_key,
                month_offset=0.0,
                window_5h_offset=0.0,
                updated_at=ts,
            )
        stored_m = str(raw.get("month_key") or m_key)
        raw_upd = float(raw.get("updated_at", ts))
        if raw_upd <= 0.0 or raw_upd > ts + 3600.0:
            raw_upd = ts
        m_off = min(0.0, float(raw.get("month_offset", 0.0))) if stored_m == m_key else 0.0
        w_off = float(raw.get("window_5h_offset", 0.0)) if stored_m == m_key else 0.0
        return _SocialBatteryState(
            battery=max(0.0, min(100.0, float(raw.get("battery", 100.0)))),
            recharging=bool(raw.get("recharging", False)),
            window_cooldown=bool(raw.get("window_cooldown", False)),
            month_key=m_key,
            month_offset=m_off,
            window_5h_offset=w_off,
            updated_at=raw_upd,
        )

    def _save_battery(self, st: _SocialBatteryState) -> None:
        self._db.set_state(
            self._BATTERY_KEY,
            {
                "battery": round(max(0.0, min(100.0, st.battery)), 2),
                "recharging": bool(st.recharging),
                "window_cooldown": bool(st.window_cooldown),
                "month_key": st.month_key,
                "month_offset": round(st.month_offset, 2),
                "window_5h_offset": round(st.window_5h_offset, 2),
                "updated_at": st.updated_at,
            },
        )
        # 兼容保留 energy_recharging 键供外部旧脚本检查
        self._db.set_state(
            self._RECHARGE_KEY,
            {"active": bool(st.recharging or st.window_cooldown), "updated_at": st.updated_at},
        )

    def is_recharging(self) -> bool:
        if self._use_planner():
            return self.is_month_budget_exhausted()
        raw = self._db.get_state(self._BATTERY_KEY)
        if isinstance(raw, dict) and "recharging" in raw:
            return bool(raw.get("recharging", False) or raw.get("window_cooldown", False))
        legacy = self._db.get_state(self._RECHARGE_KEY)
        return bool(legacy.get("active", False)) if isinstance(legacy, dict) else False

    def set_recharging(self, active: bool, now: float | None = None) -> None:
        ts = now if now is not None else time.time()
        st = self._load_battery(ts)
        st.recharging = bool(active)
        if not active:
            st.window_cooldown = False
        st.updated_at = ts
        self._save_battery(st)

    def resolve_effective_weights(
        self, *, role: str = "main", model: str = ""
    ) -> tuple[float, float, float, str]:
        """返回以主模型未命中输入=1.0 为基准的生效权重 (w_in, w_cache, w_out, source)。"""
        if self._full_cfg is not None:
            return self._full_cfg.llm.resolve_token_weights(self._cfg, role=role, model=model)
        return (
            float(self._cfg.prompt_weight),
            float(self._cfg.cached_weight),
            float(self._cfg.completion_weight),
            "manual",
        )

    def compute_effective_tokens(
        self,
        *,
        prompt_tokens: int,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        role: str = "main",
        model: str = "",
    ) -> float:
        p = max(0, int(prompt_tokens))
        cached = max(0, min(p, int(cached_tokens)))
        uncached = max(0, p - cached)
        comp = max(0, int(completion_tokens))
        w_in, w_cache, w_out, _ = self.resolve_effective_weights(role=role, model=model)
        return uncached * w_in + cached * w_cache + comp * w_out

    def _monthly_ledger(
        self,
        month_key: str,
        month_start: float,
        month_end: float,
        base_budget: int,
        month_offset: float,
    ) -> tuple[float, int, float]:
        used = self._db.sum_effective_tokens_since(month_start, until_ts=month_end)
        fed = self._db.sum_month_token_feeds(month_key)
        remaining = max(0.0, base_budget + max(0, fed) - used + month_offset)
        return used, fed, remaining

    def is_month_budget_exhausted(self, now: float | None = None) -> bool:
        """仅检查账本，不推进社交电量、节律或 5h 冷却。"""
        ts = now if now is not None else time.time()
        key, start, end, _days = local_month_bounds(ts)
        base = max(10_000, int(self._cfg.monthly_effective_budget))
        _, _, remaining = self._monthly_ledger(key, start, end, base, self._load_battery(ts).month_offset)
        return remaining <= 0.0

    def _require_month_budget(self) -> None:
        if self.is_month_budget_exhausted():
            raise LLMBudgetExhausted("本月等效 Token 预算已耗尽")

    def bind_client(self, client: BaseLLMClient) -> None:
        """接入真实请求的发出前检查与返回后记账。"""
        client.set_request_guard(self._require_month_budget)
        client.set_on_usage(self._record_provider_usage)

    def _record_provider_usage(
        self,
        role: str,
        model: str,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int,
        *,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.record_usage(
            role=role,
            model=model,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            meta=meta,
        )

    def _compute_layer1_budget(
        self,
        ts: float,
        *,
        month_offset: float = 0.0,
        window_5h_offset: float = 0.0,
    ) -> dict[str, Any]:
        """计算 Layer 1 财务配额状态：进度归一化月健康度 + 5h 弹性保险丝窗口。"""
        b_5h_cfg, planned_daily, est_weekly, b_m, awake_h, warnings = resolve_validated_budgets(
            self._cfg, self._rhythm_cfg
        )
        m_key, m_start, m_end, days_in_month = local_month_bounds(ts)
        day_key = local_day_key(ts)
        rem_days = max(1.0, (m_end - ts) / 86400.0)

        used_month, fed_month, rem_month = self._monthly_ledger(m_key, m_start, m_end, b_m, month_offset)
        used_5h = self._db.sum_effective_tokens_since(ts - 5.0 * 3600.0)
        used_60m = self._db.sum_effective_tokens_since(ts - 3600.0)
        used_today = float(self._db.get_day_token_summary(day_key)["effective_tokens"])

        fed_today = self._db.sum_day_token_feeds(day_key)
        fed_5h = self._db.sum_token_feeds_since(ts - 5.0 * 3600.0)

        monthly_eff = b_m + max(0, fed_month)

        actual_planned_daily = float(b_m) / max(1.0, float(days_in_month))
        daily_target = rem_month / rem_days
        month_health = daily_target / max(1.0, actual_planned_daily)

        month_exhausted = rem_month <= 0.0

        # 5h 弹性保险丝窗口：手动设置时随月度健康度弹性缩放，设为 0 时直接由 B_day* 自动推导
        raw_5h = int(getattr(self._cfg, "window_5h_budget", 0) or 0)
        ratio_5h = max(0.15, min(2.0, float(getattr(self._cfg, "window_5h_ratio", 0.55) or 0.55)))
        if raw_5h > 0:
            scale = max(0.35, min(1.35, month_health))
            base_5h = float(b_5h_cfg) * scale
        else:
            base_5h = max(min(float(b_m), 10_000.0), daily_target * ratio_5h)

        eff_5h_budget = max(1_000.0, min(float(monthly_eff), base_5h + max(0, fed_5h)))
        rem_5h = min(rem_month, max(0.0, eff_5h_budget - used_5h + window_5h_offset))
        window_5h_pct = max(0.0, min(100.0, (rem_5h / max(1.0, eff_5h_budget)) * 100.0))

        enter_5h = max(0.0, min(40.0, float(getattr(self._cfg, "window_5h_enter_pct", 10.0))))
        exit_5h = max(enter_5h + 5.0, min(90.0, float(getattr(self._cfg, "window_5h_exit_pct", 40.0))))
        # 若月末总额已小于 5h 窗口，防锁死自动对齐出关线
        upper_5h_cap_pct = (rem_month / max(1.0, eff_5h_budget)) * 90.0
        eff_exit_5h = min(exit_5h, upper_5h_cap_pct) if upper_5h_cap_pct >= enter_5h + 2.0 else exit_5h

        return {
            "m_key": m_key,
            "days_in_month": days_in_month,
            "rem_days": rem_days,
            "awake_hours": awake_h,
            "warnings": warnings,
            "used_month": used_month,
            "used_5h": used_5h,
            "used_60m": used_60m,
            "used_today": used_today,
            "fed_month": fed_month,
            "fed_today": fed_today,
            "fed_5h": fed_5h,
            "monthly_base": b_m,
            "monthly_eff": monthly_eff,
            "rem_month": rem_month,
            "planned_daily": planned_daily,
            "est_weekly": est_weekly,
            "daily_target": daily_target,
            "month_health": month_health,
            "month_exhausted": month_exhausted,
            "window_5h_budget": int(round(eff_5h_budget)),
            "rem_5h": rem_5h,
            "window_5h_pct": window_5h_pct,
            "window_5h_enter_pct": enter_5h,
            "window_5h_exit_pct": exit_5h,
            "window_5h_eff_exit_pct": round(eff_exit_5h, 1),
        }

    def _compute_pfm_rates(
        self,
        *,
        daily_target: float,
        awake_hours: float,
        cal: CalibrationSnapshot,
        mood_score: float = 50.0,
    ) -> dict[str, Any]:
        """PFM 前馈推导：由 B_day* 与实测单耗自动推算睡眠/休息回血速率与空转巡检倍率。"""
        awake_h = max(1.0, float(awake_hours))
        sleep_h = max(0.0, 24.0 - awake_h)
        expected_rest_h = max(1.0, 0.85 * awake_h)

        # 1. 空转巡检预算配额 -> 自动推导 idle_tick_mult（堵死 RESTING 心跳空转漏电）
        idle_share = max(0.05, min(0.50, float(getattr(self._cfg, "idle_budget_share", 0.22) or 0.22)))
        idle_daily_budget = daily_target * idle_share
        avg_rest_tick = 420.0
        if self._rhythm_cfg is not None:
            avg_rest_tick = max(
                30.0,
                0.5 * (float(self._rhythm_cfg.rest_tick_min_sec) + float(self._rhythm_cfg.rest_tick_max_sec)),
            )
        # 默认休息心跳约 35% 的时刻有足够未读触发 LLM 瞥一眼
        base_peeks_per_day = max(4.0, (awake_h * 3600.0 / avg_rest_tick) * 0.35)
        allowed_peeks_per_day = idle_daily_budget / max(500.0, cal.tokens_per_peek)
        if allowed_peeks_per_day < base_peeks_per_day:
            idle_tick_mult = max(1.0, min(4.0, base_peeks_per_day / max(1.0, allowed_peeks_per_day)))
        else:
            idle_tick_mult = 1.0
        est_idle_burn = min(idle_daily_budget, (base_peeks_per_day / idle_tick_mult) * cal.tokens_per_peek)

        # 2. 剩余社交预算 ÷ 实测单点成本 -> 每日可持续社交电量与运行区
        social_daily_budget = max(0.0, daily_target - est_idle_burn)
        budget_daily_pts = social_daily_budget / max(50.0, cal.tokens_per_pt)
        comfort_waves = max(1.0, min(12.0, float(getattr(self._cfg, "comfort_waves_per_day", 4.5) or 4.5)))
        comfort_daily_pts = comfort_waves * _WAVE_POINTS

        if budget_daily_pts >= comfort_daily_pts:
            regime = "budget_abundant"
            daily_pts_cap = comfort_daily_pts
        else:
            regime = "budget_constrained"
            daily_pts_cap = budget_daily_pts

        sustainable_waves = daily_pts_cap / _WAVE_POINTS

        # 3. 精准分配睡眠深度回血与白天 RESTING 线性回血
        #    若未配置睡眠时段（sleep_h==0），全部额度均分配给 RESTING；否则只要预算 >= 1 波/天，睡眠期必保证一觉满血 100% 起床！
        if sleep_h <= 0.0:
            sleep_base = 0.0
            sleep_alloc = 0.0
        elif daily_pts_cap >= 80.0:
            sleep_base = max(100.0 / sleep_h, 15.0)
            sleep_alloc = 80.0
        else:
            sleep_base = max(0.0, daily_pts_cap / sleep_h)
            sleep_alloc = daily_pts_cap

        day_rest_pts = max(0.0, daily_pts_cap - sleep_alloc)
        rest_base = day_rest_pts / expected_rest_h
        if daily_pts_cap > 10.0:
            rest_base = max(1.0, min(35.0, rest_base))
        else:
            rest_base = max(0.0, min(35.0, rest_base))

        # 心情温和微调（±15%）
        mood_mult = max(0.85, min(1.15, 1.0 + (float(mood_score) - 50.0) / 333.0))
        return {
            "sleep_rate_per_hour": round(sleep_base * mood_mult, 2),
            "rest_rate_per_hour": round(rest_base * mood_mult, 2),
            "sustainable_waves_per_day": round(sustainable_waves, 2),
            "operating_regime": regime,
            "idle_tick_mult": round(idle_tick_mult, 3),
        }

    def _evolve_battery(
        self,
        st: _SocialBatteryState,
        target_ts: float,
        *,
        sleep_rate: float,
        rest_rate: float,
        is_active: bool = False,
    ) -> _SocialBatteryState:
        """将社交电量从 st.updated_at 沿真实睡眠/休息时段精确线性回血推进到 target_ts。"""
        cur_t = st.updated_at
        bat = max(0.0, min(100.0, st.battery))
        if target_ts <= cur_t or is_active or bat >= 100.0 - 1e-6:
            return _SocialBatteryState(
                battery=bat,
                recharging=st.recharging,
                window_cooldown=st.window_cooldown,
                month_key=st.month_key,
                month_offset=st.month_offset,
                window_5h_offset=st.window_5h_offset,
                updated_at=max(cur_t, target_ts),
            )

        total_dt = target_ts - cur_t
        # 超过 48 小时解析快进（O(1)，防止长休眠/跨年测试循环卡顿）
        if total_dt >= 48.0 * 3600.0:
            awake_h = compute_awake_hours(self._rhythm_cfg)
            sleep_h = max(0.0, 24.0 - awake_h)
            gain_per_day = sleep_rate * sleep_h + rest_rate * awake_h
            bat = min(100.0, bat + gain_per_day * (total_dt / 86400.0))
        else:
            # 按 15 分钟切片精确区分 SLEEPING 与 RESTING 时段
            t = cur_t
            while t < target_ts and bat < 100.0 - 1e-6:
                dt = min(900.0, target_ts - t)
                mid = t + dt * 0.5
                rate = sleep_rate if is_sleep_hour_at(mid, self._rhythm_cfg) else rest_rate
                bat = min(100.0, bat + rate * (dt / 3600.0))
                t += dt

        return _SocialBatteryState(
            battery=round(bat, 3),
            recharging=st.recharging,
            window_cooldown=st.window_cooldown,
            month_key=st.month_key,
            month_offset=st.month_offset,
            window_5h_offset=st.window_5h_offset,
            updated_at=target_ts,
        )

    def _current_mood_score(self, ts: float) -> float:
        raw = self._db.get_state("mood")
        if isinstance(raw, dict) and raw.get("score") is not None:
            return max(0.0, min(100.0, float(raw["score"])))
        return float(self._cfg.mood_baseline)

    def get_console_month_offset(self, now: float | None = None) -> float:
        """返回调试台手动注入的当月额度偏置（<= 0，用于测试预算收紧）。"""
        ts = now if now is not None else time.time()
        return float(self._load_battery(ts).month_offset)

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
        """记录一次 LLM/Embedding 调用的真实 Token 消耗，应用轻度认知耗电并实时检查 5h 保险丝。"""
        ts = now if now is not None else time.time()
        eff = self.compute_effective_tokens(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            role=role,
            model=model,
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
            thinking_level=str(m.get("thinking_level") or ""),
            thinking_scene=str(m.get("thinking_scene") or ""),
            compact_chars=int(m.get("compact_chars") or 0),
        )
        if eff <= 0 or self._use_planner():
            return eff
        self.calibrator.add_pending_tokens(eff, now=ts)

        st = self._load_battery(ts)
        cal = self.calibrator.snapshot(ts)
        b1 = self._compute_layer1_budget(
            ts, month_offset=st.month_offset, window_5h_offset=st.window_5h_offset
        )
        mood_s = self._current_mood_score(ts)
        pfm = self._compute_pfm_rates(
            daily_target=b1["daily_target"],
            awake_hours=b1["awake_hours"],
            cal=cal,
            mood_score=mood_s,
        )
        evolved = self._evolve_battery(
            st,
            ts,
            sleep_rate=pfm["sleep_rate_per_hour"],
            rest_rate=pfm["rest_rate_per_hour"],
            is_active=False,
        )

        # 轻度 Token 认知耗电（纯潜水一次 6k 约扣 0.5 点，不影响潜水；长思考仍会累）
        tok_w = max(0.0, float(getattr(self._cfg, "drain_per_10k_tokens", 0.8)))
        mood_drain_mult = max(0.85, min(1.15, 1.0 - (mood_s - 50.0) / 333.0))
        tok_drain = min(25.0, (eff / 10_000.0) * tok_w * mood_drain_mult)
        evolved.battery = max(0.0, evolved.battery - tok_drain)

        enter_bat = max(0.0, min(45.0, float(self._cfg.recharge_enter_pct)))
        if evolved.battery <= enter_bat:
            evolved.recharging = True
        if b1["window_5h_pct"] <= b1["window_5h_enter_pct"]:
            evolved.window_cooldown = True

        self._save_battery(evolved)
        return eff

    def record_session_activity(
        self,
        *,
        sent_count: int = 0,
        steps: int = 1,
        active_duration_sec: float = 0.0,
        session_effective_tokens: float = 0.0,
        was_active: bool = False,
        mood_score: float = 50.0,
        wake_reason: str = "",
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Session 结束时更新 5 类变体单耗表、推进活跃波次信封，并触发会话后滚动节律重算。"""
        ts = now if now is not None else time.time()
        loop_steps = max(0, int(steps))
        is_quick_peek = (not was_active) and (int(sent_count) == 0) and (loop_steps <= 1)

        if self._use_planner():
            assert self.planner is not None
            bout_exhausted = False
            v_key = self.planner.costs.classify_session(
                wake_reason=wake_reason or ("active_cycle" if was_active else "heartbeat"),
                was_active=was_active,
                steps=max(1, loop_steps),
                sent_count=int(sent_count),
            )
            if session_effective_tokens > 0:
                self.planner.costs.record_observation(
                    variant_key=v_key,
                    effective_tokens=float(session_effective_tokens),
                    steps=max(1, loop_steps),
                    prompt_tokens=int(prompt_tokens),
                    cached_tokens=int(cached_tokens),
                    completion_tokens=int(completion_tokens),
                    now=ts,
                )
            if was_active:
                _bout, bout_exhausted = self.planner.record_bout_turn(
                    effective_tokens=float(session_effective_tokens),
                    sent_count=int(sent_count),
                    now=ts,
                )
            plan_after = self.planner.replan(ts, month_offset=self.get_console_month_offset(ts))
            today_ratio = max(
                0.0, min(1.0, plan_after.remaining_today / max(1.0, float(plan_after.today_effective_budget)))
            )
            eff_energy_pct = 0.0 if plan_after.remaining_month <= 0.0 else round(
                max(0.22, min(1.0, 0.38 + 0.62 * today_ratio)) * 100.0, 1
            )
            return {
                "social_drain": 0.0,
                "total_drain": 0.0,
                "battery_after": eff_energy_pct,
                "is_idle_peek": is_quick_peek,
                "bout_exhausted": bout_exhausted,
                "calibration": self.calibrator.snapshot(ts).to_dict(),
                "plan": plan_after.to_dict(ts),
            }

        st = self._load_battery(ts)
        cal_before = self.calibrator.snapshot(ts)
        b1 = self._compute_layer1_budget(
            ts, month_offset=st.month_offset, window_5h_offset=st.window_5h_offset
        )
        pfm = self._compute_pfm_rates(
            daily_target=b1["daily_target"],
            awake_hours=b1["awake_hours"],
            cal=cal_before,
            mood_score=mood_score,
        )
        evolved = self._evolve_battery(
            st,
            ts,
            sleep_rate=pfm["sleep_rate_per_hour"],
            rest_rate=pfm["rest_rate_per_hour"],
            is_active=was_active,
        )

        w_sess = max(0.0, float(getattr(self._cfg, "drain_per_session", 3.0)))
        w_loop = max(0.0, float(getattr(self._cfg, "drain_per_loop", 2.2)))
        w_min = max(0.0, float(getattr(self._cfg, "drain_per_active_min", 1.5)))
        w_tok = max(0.0, float(getattr(self._cfg, "drain_per_10k_tokens", 0.8)))
        mood_drain_mult = max(0.85, min(1.15, 1.0 - (float(mood_score) - 50.0) / 333.0))

        if is_quick_peek:
            social_drain = (w_sess * 0.25) * mood_drain_mult
        else:
            act_min = max(0.0, float(active_duration_sec) / 60.0) if was_active else 0.0
            social_drain = (w_sess + loop_steps * w_loop + act_min * w_min) * mood_drain_mult
        social_drain = min(65.0, social_drain)

        tok_drain_already = min(25.0, (max(0.0, float(session_effective_tokens)) / 10_000.0) * w_tok * mood_drain_mult)
        total_drain = min(65.0, social_drain + tok_drain_already)

        evolved.battery = max(0.0, evolved.battery - social_drain)
        enter_bat = max(0.0, min(45.0, float(self._cfg.recharge_enter_pct)))
        if evolved.battery <= enter_bat:
            evolved.recharging = True
        self._save_battery(evolved)

        is_idle_peek = is_quick_peek
        cal_after = self.calibrator.record_session(
            session_tokens=session_effective_tokens,
            battery_drained=total_drain,
            is_idle_peek=is_idle_peek,
            now=ts,
        )

        bout_exhausted = False
        plan_after: RhythmPlanSnapshot | None = None
        if self.planner is not None:
            v_key = self.planner.costs.classify_session(
                wake_reason=wake_reason or ("active_cycle" if was_active else "heartbeat"),
                was_active=was_active,
                steps=max(1, loop_steps),
                sent_count=int(sent_count),
            )
            if session_effective_tokens > 0:
                self.planner.costs.record_observation(
                    variant_key=v_key,
                    effective_tokens=float(session_effective_tokens),
                    steps=max(1, loop_steps),
                    prompt_tokens=int(prompt_tokens),
                    cached_tokens=int(cached_tokens),
                    completion_tokens=int(completion_tokens),
                    now=ts,
                )
            if was_active:
                _bout, bout_exhausted = self.planner.record_bout_turn(
                    effective_tokens=float(session_effective_tokens),
                    sent_count=int(sent_count),
                    now=ts,
                )
            plan_after = self.planner.replan(ts, month_offset=evolved.month_offset)

        return {
            "social_drain": round(social_drain, 2),
            "total_drain": round(total_drain, 2),
            "battery_after": round(evolved.battery, 2),
            "is_idle_peek": is_idle_peek,
            "bout_exhausted": bout_exhausted,
            "calibration": cal_after.to_dict(),
            "plan": plan_after.to_dict(ts) if plan_after is not None else None,
        }

    def apply_feed(self, amount: int, now: float | None = None) -> None:
        """开发者投喂 Token：财务额度自动计入 token_feeds，规划器单轨下直接重排当日剩余额度。"""
        ts = now if now is not None else time.time()
        amt = float(max(0, int(amount)))
        if amt <= 0:
            return
        if self._use_planner():
            assert self.planner is not None
            self.planner.replan(ts, month_offset=self.get_console_month_offset(ts))
            return
        st = self._load_battery(ts)
        cal = self.calibrator.snapshot(ts)
        b1 = self._compute_layer1_budget(
            ts, month_offset=st.month_offset, window_5h_offset=st.window_5h_offset
        )
        pfm = self._compute_pfm_rates(
            daily_target=b1["daily_target"],
            awake_hours=b1["awake_hours"],
            cal=cal,
            mood_score=self._current_mood_score(ts),
        )
        evolved = self._evolve_battery(
            st,
            ts,
            sleep_rate=pfm["sleep_rate_per_hour"],
            rest_rate=pfm["rest_rate_per_hour"],
            is_active=False,
        )
        # 投喂给社交电量补一针（按当前单点单耗换算，钳制在 +8 ~ +45 点）
        boost_pts = max(8.0, min(45.0, amt / max(200.0, cal.tokens_per_pt)))
        evolved.battery = min(100.0, evolved.battery + boost_pts)

        exit_bat = max(20.0, min(95.0, float(self._cfg.recharge_exit_pct)))
        if evolved.recharging and evolved.battery >= exit_bat:
            evolved.recharging = False
        if evolved.window_cooldown and b1["window_5h_pct"] >= b1["window_5h_eff_exit_pct"]:
            evolved.window_cooldown = False
        self._save_battery(evolved)
        if self.planner is not None:
            self.planner.replan(ts, month_offset=evolved.month_offset)

    def adjust_state(
        self,
        *,
        battery_pct: float | None = None,
        window_5h_val: float | None = None,
        month_val: float | None = None,
        mode: str = "percent",  # "percent" | "set" | "delta"
        refill_all: bool = False,
        recharging: bool | None = None,
        window_cooldown: bool | None = None,
        clear_chatter: bool = False,
        reset_calibration: bool = False,
        now: float | None = None,
    ) -> EnergySnapshot:
        """供开发者调试台与 CLI 手动调整社交电量、财务偏置、充能锁与校准状态。"""
        ts = now if now is not None else time.time()
        st = self._load_battery(ts)
        b1 = self._compute_layer1_budget(
            ts, month_offset=st.month_offset, window_5h_offset=st.window_5h_offset
        )
        mode_norm = (mode or "percent").strip().lower()

        if refill_all:
            st.battery = 100.0
            st.recharging = False
            st.window_cooldown = False
            # 回满社交电量和 5h 窗口，解除月度调试收紧，但不退还月度已消耗的额度。
            st.window_5h_offset = float(b1["used_5h"])
            st.month_offset = 0.0
        else:
            if battery_pct is not None:
                v = float(battery_pct)
                if mode_norm == "delta":
                    st.battery = max(0.0, min(100.0, st.battery + v))
                else:
                    st.battery = max(0.0, min(100.0, v))
            if month_val is not None:
                v = float(month_val)
                cap_m = float(b1["monthly_eff"])
                if mode_norm == "percent":
                    target_rem = cap_m * max(0.0, min(100.0, v)) / 100.0
                elif mode_norm == "delta":
                    target_rem = max(0.0, b1["rem_month"] + v)
                else:
                    target_rem = max(0.0, v)
                st.month_offset = min(0.0, target_rem - (cap_m - b1["used_month"]))
            if window_5h_val is not None:
                v = float(window_5h_val)
                cap_5h = float(b1["window_5h_budget"])
                if mode_norm == "percent":
                    target_rem = cap_5h * max(0.0, min(100.0, v)) / 100.0
                elif mode_norm == "delta":
                    target_rem = max(0.0, b1["rem_5h"] + v)
                else:
                    target_rem = max(0.0, v)
                st.window_5h_offset = target_rem - (cap_5h - b1["used_5h"])

        if recharging is not None:
            st.recharging = bool(recharging)
        if window_cooldown is not None:
            st.window_cooldown = bool(window_cooldown)
        st.updated_at = ts
        self._save_battery(st)

        if clear_chatter:
            self._sent_ts = []
            self._save_chatter()

        if reset_calibration:
            if self.planner is not None:
                self.planner.costs.reset()
            if not self._use_planner():
                self.calibrator.reset(now=ts, ignore_pack_prior=True)

        if self.planner is not None:
            self.planner.replan(ts, month_offset=st.month_offset)

        return self.evaluate(ts)

    def record_sent_messages(self, sent_timestamps: list[float], now: float | None = None) -> None:
        """仅登记近 15 分钟发言时间戳（极简防刷屏刹车）。"""
        ts = now if now is not None else time.time()
        cutoff = ts - 900.0
        self._sent_ts = [t for t in self._sent_ts if t >= cutoff]
        if sent_timestamps:
            self._sent_ts.extend(sent_timestamps)
        self._save_chatter()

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
        mood_score: float | None = None,
    ) -> EnergySnapshot:
        """实时评估拟人社交电量、在线自校准 PFM 速率与 5h/月弹性配额。"""
        ts = now if now is not None else time.time()
        cal = self.calibrator.snapshot(ts)
        st = self._load_battery(ts)
        b1 = self._compute_layer1_budget(
            ts, month_offset=st.month_offset, window_5h_offset=st.window_5h_offset
        )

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

        plan: RhythmPlanSnapshot | None = None
        if self.planner is not None:
            plan = self.planner.evaluate(ts, month_offset=st.month_offset)

        if not self._cfg.enabled:
            m_score = mood_score if mood_score is not None else self._current_mood_score(ts)
            pfm = self._compute_pfm_rates(
                daily_target=b1["daily_target"],
                awake_hours=b1["awake_hours"],
                cal=cal,
                mood_score=m_score,
            )
            return EnergySnapshot(
                tier="abundant",
                energy=1.0,
                energy_pct=100.0,
                battery_pct=100.0,
                sleep_rate_per_hour=pfm["sleep_rate_per_hour"],
                rest_rate_per_hour=pfm["rest_rate_per_hour"],
                sustainable_waves_per_day=pfm["sustainable_waves_per_day"],
                operating_regime="budget_abundant",
                idle_tick_mult=1.0,
                used_5h=round(b1["used_5h"], 1),
                window_5h_budget=b1["window_5h_budget"],
                remaining_5h=round(float(b1["window_5h_budget"]), 1),
                window_5h_pct=100.0,
                window_5h_cooldown=False,
                window_5h_enter_pct=b1["window_5h_enter_pct"],
                window_5h_exit_pct=b1["window_5h_exit_pct"],
                used_month=round(b1["used_month"], 1),
                monthly_base_budget=b1["monthly_base"],
                fed_month=b1["fed_month"],
                monthly_effective_budget=b1["monthly_eff"],
                remaining_month=round(b1["rem_month"], 1),
                month_remaining_days=round(b1["rem_days"], 2),
                month_health=1.0,
                daily_target_budget=round(b1["daily_target"], 1),
                month_exhausted=b1["month_exhausted"],
                calibration=cal,
                hour_energy=1.0,
                hour_energy_pct=100.0,
                day_energy=1.0,
                day_energy_pct=100.0,
                week_energy=1.0,
                week_energy_pct=100.0,
                month_energy=round(b1["rem_month"] / b1["monthly_eff"], 4),
                month_energy_pct=round(b1["rem_month"] * 100.0 / b1["monthly_eff"], 1),
                used_60m=round(b1["used_60m"], 1),
                hourly_budget=b1["window_5h_budget"],
                remaining_hour=round(float(b1["window_5h_budget"]), 1),
                used_today=round(b1["used_today"], 1),
                daily_base_budget=b1["planned_daily"],
                fed_today=b1["fed_today"],
                daily_effective_budget=int(round(b1["daily_target"])),
                remaining_today=round(float(b1["daily_target"]), 1),
                weekly_budget=b1["est_weekly"],
                remaining_week=round(float(b1["est_weekly"]), 1),
                rate_m_to_w_per_day=0.0,
                rate_w_to_d_per_day=round(b1["daily_target"], 1),
                rate_d_to_h_per_hour=pfm["rest_rate_per_hour"],
                awake_hours=b1["awake_hours"],
                budget_warnings=list(b1["warnings"]),
                msgs_15m=msgs_15m,
                chatter_throttled=False,
                state_label="本月预算已耗尽（暂停所有计费模型）" if b1["month_exhausted"] else "100%（精力充沛）",
                min_unread_to_wake=1,
                tick_multiplier=1.0,
                at_cooldown_multiplier=1.0,
                at_energy_multiplier=1.0,
                allow_active=not b1["month_exhausted"],
                allow_skim_llm=not b1["month_exhausted"],
                consolidation_mode="paused" if b1["month_exhausted"] else "normal",
                effective_max_messages=0 if b1["month_exhausted"] else base_max_msgs,
                effective_max_steps=0 if b1["month_exhausted"] else base_max_steps,
                plan=plan,
            )

        # v1.16.0：当滚动节律规划器启用时，完全由规划器依据今日/本月真实等效 Token 预算裁决，
        # 彻底消除虚拟社交电量 18%~45% 死锁区、5h 滞回锁误封与心跳回血倒挂。
        if getattr(self._cfg, "planner_enabled", True) and plan is not None:
            month_exhausted = bool(plan.remaining_month <= 0.0)
            month_raw_ratio = max(
                0.0, min(1.0, plan.remaining_month / max(1.0, float(plan.monthly_effective_budget)))
            )
            today_ratio = max(
                0.0, min(1.0, plan.remaining_today / max(1.0, float(plan.today_effective_budget)))
            )
            base_rest_min = max(1, int(self._rhythm_cfg.rest_min_unread if self._rhythm_cfg else 2))

            if month_exhausted:
                tier = "critical"
                energy = 0.0
                min_unread = 9999
                at_cd_mult = 2.5
                at_e_mult = 0.0
                allow_active = False
                allow_skim = False
                cons_mode = "paused"
                eff_msgs = 0
                eff_steps = 0
                rech = True
                rech_reason = "month_exhausted"
            elif plan.remaining_today <= 0.0 and not plan.current_bout.active:
                # 今日加权日额度已提前花完（月池仍有余额）：转入省电被动响应，明日自动恢复新一日配额
                tier = "tired"
                energy = 0.22
                min_unread = 1 if is_active else max(6, base_rest_min * 3)
                at_cd_mult = 1.8
                at_e_mult = 0.75
                allow_active = bool(is_admin_wake)
                allow_skim = True
                cons_mode = "deferred"
                eff_msgs = max(1, base_max_msgs - 1) if not is_admin_wake else base_max_msgs
                eff_steps = max(4, base_max_steps - 2) if not is_admin_wake else base_max_steps
                rech = False
                rech_reason = ""
            elif plan.clamped_by_budget and plan.remaining_bouts_today <= 0 and not plan.current_bout.active:
                tier = "normal"
                energy = max(0.36, round(0.35 + 0.35 * today_ratio, 4))
                min_unread = 1 if is_active else max(3, base_rest_min)
                at_cd_mult = 1.25
                at_e_mult = 0.95
                allow_active = bool(is_admin_wake)
                allow_skim = True
                cons_mode = "batched"
                eff_msgs = base_max_msgs
                eff_steps = base_max_steps
                rech = False
                rech_reason = ""
            else:
                energy = round(max(0.45, min(1.0, 0.38 + 0.62 * today_ratio)), 4)
                tier = "abundant" if energy >= 0.70 else "normal"
                min_unread = 1 if is_active else base_rest_min
                at_cd_mult = 1.0
                at_e_mult = 1.0
                allow_active = True
                allow_skim = True
                cons_mode = "normal"
                eff_msgs = base_max_msgs
                eff_steps = base_max_steps
                rech = False
                rech_reason = ""

            e_pct = round(energy * 100.0, 1)
            today_pct = round(today_ratio * 100.0, 1)
            regime = "budget_constrained" if plan.clamped_by_budget else "budget_abundant"
            all_warns = [*b1["warnings"], *plan.warnings]
            return EnergySnapshot(
                tier=tier,
                energy=energy,
                energy_pct=e_pct,
                battery_pct=e_pct,
                sleep_rate_per_hour=0.0,
                rest_rate_per_hour=0.0,
                sustainable_waves_per_day=float(plan.planned_total_bouts_today),
                operating_regime=regime,
                idle_tick_mult=1.0,
                used_5h=round(b1["used_5h"], 1),
                window_5h_budget=int(round(plan.today_effective_budget)),
                remaining_5h=round(plan.remaining_today, 1),
                window_5h_pct=today_pct,
                window_5h_cooldown=False,
                window_5h_enter_pct=0.0,
                window_5h_exit_pct=0.0,
                used_month=round(plan.used_month, 1),
                monthly_base_budget=b1["monthly_base"],
                fed_month=plan.fed_today if plan.fed_today > b1["fed_month"] else b1["fed_month"],
                monthly_effective_budget=plan.monthly_effective_budget,
                remaining_month=round(plan.remaining_month, 1),
                month_remaining_days=round(plan.month_remaining_days, 2),
                month_health=round(plan.month_health, 4),
                daily_target_budget=round(plan.today_effective_budget, 1),
                month_exhausted=month_exhausted,
                calibration=cal,
                hour_energy=energy,
                hour_energy_pct=e_pct,
                day_energy=round(today_ratio, 4),
                day_energy_pct=today_pct,
                week_energy=round(min(1.0, plan.month_health), 4),
                week_energy_pct=round(min(100.0, plan.month_health * 100.0), 1),
                month_energy=round(month_raw_ratio, 4),
                month_energy_pct=round(month_raw_ratio * 100.0, 1),
                used_60m=round(b1["used_60m"], 1),
                hourly_budget=int(round(plan.per_bout_token_budget)),
                remaining_hour=round(plan.remaining_today, 1),
                used_today=round(plan.used_today, 1),
                daily_base_budget=int(round(plan.today_base_budget)),
                fed_today=plan.fed_today,
                daily_effective_budget=int(round(plan.today_effective_budget)),
                remaining_today=round(plan.remaining_today, 1),
                weekly_budget=b1["est_weekly"],
                remaining_week=round(min(plan.remaining_month, plan.today_base_budget * 7.0), 1),
                rate_m_to_w_per_day=0.0,
                rate_w_to_d_per_day=round(plan.today_effective_budget, 1),
                rate_d_to_h_per_hour=round(plan.per_bout_token_budget, 1),
                awake_hours=plan.awake_hours_total,
                budget_warnings=all_warns,
                msgs_15m=msgs_15m,
                chatter_throttled=False,
                state_label=plan.subjective_feel,
                min_unread_to_wake=min_unread,
                tick_multiplier=1.0,
                at_cooldown_multiplier=at_cd_mult,
                at_energy_multiplier=at_e_mult,
                allow_active=allow_active,
                allow_skim_llm=allow_skim,
                consolidation_mode=cons_mode,
                effective_max_messages=eff_msgs,
                effective_max_steps=eff_steps,
                recharging=rech,
                recharge_reason=rech_reason,
                recharge_enter_pct=0.0,
                recharge_exit_pct=0.0,
                recharge_effective_exit_pct=0.0,
                plan=plan,
            )

        m_score = mood_score if mood_score is not None else self._current_mood_score(ts)
        pfm = self._compute_pfm_rates(
            daily_target=b1["daily_target"],
            awake_hours=b1["awake_hours"],
            cal=cal,
            mood_score=m_score,
        )
        evolved = self._evolve_battery(
            st,
            ts,
            sleep_rate=pfm["sleep_rate_per_hour"],
            rest_rate=pfm["rest_rate_per_hour"],
            is_active=is_active,
        )

        # 滞回充能锁评估（双通道：社交电量小憩锁 + 5h 保险丝冷却锁）
        enter_bat = max(0.0, min(45.0, float(self._cfg.recharge_enter_pct)))
        exit_bat = max(enter_bat + 5.0, min(95.0, float(self._cfg.recharge_exit_pct)))
        bat_recharging = evolved.recharging
        win_cooldown = evolved.window_cooldown
        lock_changed = False

        if not bat_recharging and evolved.battery <= enter_bat:
            bat_recharging = True
            lock_changed = True
        elif bat_recharging and evolved.battery >= exit_bat:
            bat_recharging = False
            lock_changed = True

        if not win_cooldown and b1["window_5h_pct"] <= b1["window_5h_enter_pct"]:
            win_cooldown = True
            lock_changed = True
        elif win_cooldown and b1["rem_5h"] > 0 and b1["window_5h_pct"] >= b1["window_5h_eff_exit_pct"]:
            win_cooldown = False
            lock_changed = True

        if lock_changed:
            evolved.recharging = bat_recharging
            evolved.window_cooldown = win_cooldown
            self._save_battery(evolved)

        battery_pct = round(evolved.battery, 1)
        battery_norm = max(0.0, min(1.0, evolved.battery / 100.0))
        month_exhausted = bool(b1["month_exhausted"])
        recharging = bool(bat_recharging or win_cooldown)

        if month_exhausted:
            recharge_reason = "month_exhausted"
            energy = 0.0
        elif win_cooldown:
            recharge_reason = "window_5h_fuse"
            energy = min(battery_norm, b1["window_5h_pct"] / 100.0)
        elif bat_recharging:
            recharge_reason = "battery_nap"
            energy = battery_norm
        else:
            recharge_reason = ""
            # 财务绿灯时：精力完全由拟人社交电量决定，绝不被月度绝对剩余率拖拽！
            energy = battery_norm

        # 四级拟人状态决策
        if month_exhausted:
            tier = "critical"
            min_unread = 9999
            tick_mult = 2.5
            at_cd_mult = 2.5
            at_e_mult = 0.0
            allow_active = False
            allow_skim = False
            cons_mode = "paused"
            eff_msgs = 0
            eff_steps = 0
            tier_desc = "本月预算已耗尽（暂停所有计费模型）"
        elif win_cooldown:
            tier = "tired" if battery_norm >= self._cfg.tired_threshold else "critical"
            min_unread = 9999
            tick_mult = 2.2
            at_cd_mult = 2.2
            at_e_mult = 0.0
            allow_active = False
            allow_skim = False
            cons_mode = "deferred"
            eff_msgs = 2 if is_admin_wake else 0
            eff_steps = 5 if is_admin_wake else 4
            tier_desc = (
                f"5h 保险丝冷却中（5h余{round(b1['window_5h_pct']):.0f}%→"
                f"{round(b1['window_5h_eff_exit_pct']):.0f}%解锁，仅响应开发者）"
            )
        elif bat_recharging:
            tier = "tired" if battery_norm >= self._cfg.tired_threshold else "critical"
            min_unread = 9999
            tick_mult = 2.0
            at_cd_mult = 2.0
            at_e_mult = 0.0
            allow_active = False
            allow_skim = False
            cons_mode = "deferred"
            eff_msgs = 2 if is_admin_wake else 0
            eff_steps = 5 if is_admin_wake else 4
            tier_desc = (
                f"小憩充能中（电量{round(battery_pct):.0f}%→{round(exit_bat):.0f}%满血出关，仅响应开发者）"
            )
        elif energy >= self._cfg.abundant_threshold:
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
            tier_desc = "精力充沛"
        elif energy >= self._cfg.normal_threshold:
            tier = "normal"
            min_unread = 1 if is_active else 2
            tick_mult = 1.35
            at_cd_mult = 1.25
            at_e_mult = 1.0
            allow_active = True
            allow_skim = True
            cons_mode = "batched"
            eff_msgs = base_max_msgs
            eff_steps = base_max_steps
            tier_desc = "状态平稳"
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
            min_unread = 9999
            tick_mult = 2.5
            at_cd_mult = 2.5
            at_e_mult = 0.0
            allow_active = False
            allow_skim = False
            cons_mode = "paused"
            eff_msgs = 2 if is_admin_wake else 0
            eff_steps = 5 if is_admin_wake else 4
            tier_desc = "电量告急（进入省电休整，仅响应开发者私聊或群内@）"

        # v1.13.0：已移除 15 分钟防刷屏刹车（由单轮配额 + 社交电量 + 5h/月预算统一节流，不再额外截断连发短句）
        chatter_throttled = False
        health_pct = round(b1["month_health"] * 100.0)
        label = (
            f"{round(energy * 100):.0f}%（{tier_desc} · "
            f"社交电量{round(battery_pct):.0f}% / 5h窗口{round(b1['window_5h_pct']):.0f}% / "
            f"月健康度{health_pct}%）"
        )

        month_raw_ratio = max(0.0, min(1.0, b1["rem_month"] / max(1.0, float(b1["monthly_eff"]))))
        rem_today_est = max(0.0, b1["daily_target"] - b1["used_today"])

        return EnergySnapshot(
            tier=tier,
            energy=round(energy, 4),
            energy_pct=round(energy * 100.0, 1),
            battery_pct=battery_pct,
            sleep_rate_per_hour=pfm["sleep_rate_per_hour"],
            rest_rate_per_hour=pfm["rest_rate_per_hour"],
            sustainable_waves_per_day=pfm["sustainable_waves_per_day"],
            operating_regime=pfm["operating_regime"],
            idle_tick_mult=pfm["idle_tick_mult"],
            used_5h=round(b1["used_5h"], 1),
            window_5h_budget=b1["window_5h_budget"],
            remaining_5h=round(b1["rem_5h"], 1),
            window_5h_pct=round(b1["window_5h_pct"], 1),
            window_5h_cooldown=win_cooldown,
            window_5h_enter_pct=b1["window_5h_enter_pct"],
            window_5h_exit_pct=b1["window_5h_eff_exit_pct"],
            used_month=round(b1["used_month"], 1),
            monthly_base_budget=b1["monthly_base"],
            fed_month=b1["fed_month"],
            monthly_effective_budget=b1["monthly_eff"],
            remaining_month=round(b1["rem_month"], 1),
            month_remaining_days=round(b1["rem_days"], 2),
            month_health=round(b1["month_health"], 4),
            daily_target_budget=round(b1["daily_target"], 1),
            month_exhausted=month_exhausted,
            calibration=cal,
            hour_energy=round(battery_norm, 4),
            hour_energy_pct=battery_pct,
            day_energy=round(b1["window_5h_pct"] / 100.0, 4),
            day_energy_pct=round(b1["window_5h_pct"], 1),
            week_energy=round(min(1.0, b1["month_health"]), 4),
            week_energy_pct=round(min(100.0, b1["month_health"] * 100.0), 1),
            month_energy=round(month_raw_ratio, 4),
            month_energy_pct=round(month_raw_ratio * 100.0, 1),
            used_60m=round(b1["used_60m"], 1),
            hourly_budget=b1["window_5h_budget"],
            remaining_hour=round(b1["rem_5h"], 1),
            used_today=round(b1["used_today"], 1),
            daily_base_budget=b1["planned_daily"],
            fed_today=b1["fed_today"],
            daily_effective_budget=int(round(b1["daily_target"])),
            remaining_today=round(rem_today_est, 1),
            weekly_budget=b1["est_weekly"],
            remaining_week=round(min(b1["rem_month"], b1["daily_target"] * 7.0), 1),
            rate_m_to_w_per_day=0.0,
            rate_w_to_d_per_day=round(b1["daily_target"], 1),
            rate_d_to_h_per_hour=pfm["rest_rate_per_hour"],
            awake_hours=b1["awake_hours"],
            budget_warnings=list(b1["warnings"]),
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
            recharge_reason=recharge_reason,
            recharge_enter_pct=enter_bat,
            recharge_exit_pct=exit_bat,
            recharge_effective_exit_pct=b1["window_5h_eff_exit_pct"] if win_cooldown else exit_bat,
        )


class EnergyPaceController:
    """v1.10.0 轻量兼容桥：直接从在线成本自校准与月度健康度派生动态节奏乘子（无黑盒死区振荡）。"""

    _STATE_KEY = "energy_adaptive"

    def __init__(
        self,
        db: KatBotDB,
        cfg: EnergyConfig,
        *,
        energy_engine: TokenEnergyEngine | None = None,
    ) -> None:
        self._db = db
        self._cfg = cfg
        self._engine = energy_engine

    def evaluate(self, now: float | None = None) -> EnergyAdaptiveSnapshot:
        ts = now if now is not None else time.time()
        if self._engine is not None:
            e = self._engine.evaluate(ts)
            # 预算宽裕(month_health >= 0.85)时保持 1.0 原生个性，仅预算吃紧时温和收敛意愿
            at_mult = 1.0 if e.month_health >= 0.85 else max(0.60, min(1.0, e.month_health / 0.85))
            pro_mult = 1.0 if e.month_health >= 0.85 else max(0.45, min(1.0, e.month_health / 0.85))
            return EnergyAdaptiveSnapshot(
                energy_ema=round(e.battery_pct / 100.0, 4),
                deadband_zone=e.operating_regime,
                tick_pace_mult=round(e.idle_tick_mult, 4),
                at_willingness_mult=round(at_mult, 4),
                proactive_pace_mult=round(pro_mult, 4),
                updated_at=ts,
            )
        return EnergyAdaptiveSnapshot(
            energy_ema=1.0,
            deadband_zone="budget_abundant",
            tick_pace_mult=1.0,
            at_willingness_mult=1.0,
            proactive_pace_mult=1.0,
            updated_at=ts,
        )

    def sample(
        self,
        energy_snap: EnergySnapshot,
        *,
        now: float | None = None,
        is_sleeping: bool = False,
    ) -> EnergyAdaptiveSnapshot:
        _ = (energy_snap, is_sleeping)
        return self.evaluate(now)

    def reset_adaptive(self, now: float | None = None) -> EnergyAdaptiveSnapshot:
        ts = now if now is not None else time.time()
        if self._engine is not None:
            if self._engine.planner is not None:
                self._engine.planner.costs.reset()
            if not self._engine._use_planner():
                self._engine.calibrator.reset(now=ts, ignore_pack_prior=True)
        return self.evaluate(ts)
