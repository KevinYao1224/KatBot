"""第一性原理分类单耗建模 + 星期/时段加权日预算 + 会话后滚动节律规划器（katbot.state.planner）。

核心设计：
1. **以等效 Token 为唯一守恒物理量**：彻底取代旧版虚拟社交电量（0-100 点）、启发式回血与多重滞回锁；
2. **两层因子化单耗模型（VariantCostEstimator）**：
   - 底层静态结构底盘随 Prompt 包、Tool Schema、`[thinking]` 档位与计费权重热变更即时 0 延迟重算；
   - 上层收敛为 5 类标准会话变体（`rest_peek` / `rest_light` / `direct_call` / `active_turn` / `sleep_consolidate`），
     在线 EMA 跟踪实测步数、KV 缓存命中率与残差乘子，免受高维笛卡尔积稀疏性困扰；
3. **星期加权日预算与自动滚存（WeightedBudgetAllocator）**：
   - 支持周末额度倍率（如 `1.5×`）或 7 天独立权重；
   - 冷清日未花完额度无需人工搬运，次日按实时月剩余池 100% 自动滚存分摊；
4. **日内时段权重 + 会话后滚动重规划（RhythmPlanner.replan）**：
   - 支持早/午/晚黄金档活跃密度权重，每次 Session 结束 `< 0.5 ms` 重新求解剩余清醒时段的
     `(剩余活跃波次 N_rem, 单波时长 D_eff, 单波预算信封 B_bout, 休息巡检间隔 rest_tick_sec)`；
   - 预算充裕时在拟人防话痨硬上限内尽量把额度花在高质量互动上；预算吃紧时先拉长休息空转巡检，再缩减波次并输出量化截断警告；
5. **波次信封与蓄势点火（ActiveBoutEnvelope & ACTIVE_ARMED）**：
   - 将单轮推理结束（Turn Close）与活跃波次生命周期（Bout Envelope）解耦，根治“进 ACTIVE 5 秒秒退”；
   - 到点先进入 0-Token `ACTIVE_ARMED` 蓄势态，有未读热聊才正式点火，同时支持 `RESTING` 撞见好话题提前兑换波次。
"""

from __future__ import annotations

import datetime
import json
import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..prompts.catalog import estimate_tokens
from ..store.models import UnreadSummary, WakeReason

if TYPE_CHECKING:
    from ..config import EnergyConfig, KatBotConfig, RhythmConfig, ThinkingConfig
    from ..prompts.manager import PromptManager
    from ..store.db import KatBotDB
    from ..tools.registry import ToolBroker

# 5 类标准会话变体定义
VARIANT_KEYS: tuple[str, ...] = (
    "rest_peek",
    "rest_light",
    "direct_call",
    "active_turn",
    "sleep_consolidate",
)

VARIANT_META: dict[str, dict[str, Any]] = {
    "rest_peek": {
        "label": "休息期纯扫视潜水",
        "desc": "1 步看预览直接潜水（0 发言，无跨轮缓存）",
        "default_steps": 1.0,
        "default_cache_ratio": 0.05,
        "multi_chat_prob": 0.25,
        "skim_prob": 0.0,
    },
    "rest_light": {
        "label": "休息期轻互动接茬",
        "desc": "顺手接 1 句或贴表情/翻屏（1~2 步）",
        "default_steps": 1.45,
        "default_cache_ratio": 0.18,
        "multi_chat_prob": 0.35,
        "skim_prob": 0.12,
    },
    "direct_call": {
        "label": "被动强触发响应",
        "desc": "群 @Bot / 私聊 / 定时提醒 / 开发者消息",
        "default_steps": 2.10,
        "default_cache_ratio": 0.32,
        "multi_chat_prob": 0.30,
        "skim_prob": 0.15,
    },
    "active_turn": {
        "label": "活跃波次单轮对话",
        "desc": "ACTIVE 专注连聊单轮（提档思考 + 前缀高缓存）",
        "default_steps": 2.25,
        "default_cache_ratio": 0.48,
        "multi_chat_prob": 0.45,
        "skim_prob": 0.15,
    },
    "sleep_consolidate": {
        "label": "夜间全局记忆整理",
        "desc": "入睡后单次整合当日观察、中期池与人物档案",
        "default_steps": 1.0,
        "default_cache_ratio": 0.0,
        "multi_chat_prob": 0.0,
        "skim_prob": 0.0,
    },
}

# 节律风格预设：(默认日波次, 默认单波分钟, 弹性波次范围, 弹性时长范围, 人类可读标题)
RHYTHM_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "balanced_waves": {
        "label": "均衡波次（推荐 · 每天 3~4 波自然水群）",
        "bouts": 3,
        "bout_minutes": 20.0,
        "min_bouts": 2,
        "max_bouts": 5,
        "min_minutes": 12.0,
        "max_minutes": 30.0,
    },
    "long_deep": {
        "label": "长驻深聊（每天 1~2 次集中长时间泡群）",
        "bouts": 1,
        "bout_minutes": 45.0,
        "min_bouts": 1,
        "max_bouts": 2,
        "min_minutes": 25.0,
        "max_minutes": 60.0,
    },
    "frequent_short": {
        "label": "高频短冒头（每隔一两小时短聊几分钟）",
        "bouts": 6,
        "bout_minutes": 8.0,
        "min_bouts": 4,
        "max_bouts": 10,
        "min_minutes": 5.0,
        "max_minutes": 14.0,
    },
    "custom": {
        "label": "自定义次数与时长",
        "bouts": 3,
        "bout_minutes": 20.0,
        "min_bouts": 0,
        "max_bouts": 12,
        "min_minutes": 5.0,
        "max_minutes": 60.0,
    },
}

# 硬物理与防话痨红线
HARD_MIN_BOUT_MIN = 5.0
HARD_MAX_BOUT_MIN = 60.0
HARD_MAX_BOUTS_PER_DAY = 12
HARD_MIN_BOUT_GAP_MIN = 15.0
HARD_MIN_REST_TICK_SEC = 300.0   # 休息期最快 5 分钟一次巡检（绝不退化为伪活跃）
HARD_MAX_REST_TICK_SEC = 2700.0  # 休息期最慢 45 分钟保底巡检


def _tier_expected_output_tokens(
    tier: str,
    thinking_cfg: ThinkingConfig | None = None,
    *,
    supports_cot: bool = True,
    out_verbosity_mult: float = 1.0,
) -> float:
    """根据思考档位、模型是否支持 CoT 推理及模型输出冗长度特化估算单步平均输出 Token 数。"""
    t = (tier or "low").strip().lower()
    if not supports_cot or t == "off":
        return 125.0 * out_verbosity_mult
    if t == "minimal":
        b = int(getattr(thinking_cfg, "budget_minimal", 256) or 256)
        return (125.0 + min(300.0, b * 0.42)) * out_verbosity_mult
    if t == "medium":
        b = int(getattr(thinking_cfg, "budget_medium", 1536) or 1536)
        return (165.0 + min(1200.0, b * 0.28)) * out_verbosity_mult
    if t == "high":
        b = int(getattr(thinking_cfg, "budget_high", 4096) or 4096)
        return (215.0 + min(2800.0, b * 0.26)) * out_verbosity_mult
    # default: low
    b = int(getattr(thinking_cfg, "budget_low", 512) or 512)
    return (140.0 + min(600.0, b * 0.36)) * out_verbosity_mult


def _resolve_model_io_profile(
    model: str,
    *,
    enable_thinking: bool | None = None,
    thinking_param_mode: str = "auto",
    static_tok: int = 2000,
) -> tuple[bool, float, float]:
    """按具体模型与路由配置推导 `(supports_cot, out_verbosity_mult, cold_cache_mult)`。"""
    m = (model or "").strip().lower()
    mode = (thinking_param_mode or "auto").strip().lower()
    if enable_thinking is False or mode == "none":
        supports_cot = False
    elif mode in ("qwen", "openai"):
        supports_cot = True
    elif not m or m.startswith(("test", "mock")):
        supports_cot = True
    elif any(k in m for k in ("gpt-4o", "gpt-4-turbo", "gpt-3.5", "claude-3-haiku", "claude-3-5-haiku")):
        supports_cot = False
    else:
        supports_cot = True

    out_mult = 1.0
    cache_mult = 1.0
    if "deepseek" in m:
        # DeepSeek 64-token 细粒度前缀缓存命中偏高，CoT 略详细
        out_mult = 1.12
        cache_mult = 1.08
    elif "claude" in m or "gemini" in m:
        out_mult = 0.92
    elif any(m.startswith(p) for p in ("gpt-", "o1", "o3", "o4")):
        # OpenAI Prompt Caching 需前缀 >= 1024 tokens 才激活
        if static_tok < 1024:
            cache_mult = 0.35
    return supports_cot, out_mult, cache_mult


def resolve_awake_day_window(
    ts: float,
    rhythm_cfg: RhythmConfig | None = None,
) -> tuple[str, datetime.date, float, float, float]:
    """解析当前所属的「作息清醒日」（避免凌晨 00:00~01:00 入睡前跨午夜突变重置今日排期）。

    返回 `(awake_day_key, anchor_date, awake_start_ts, sleep_start_ts, awake_hours)`。
    例如 `sleep_start=1, sleep_end=8` 时：
    - `2026-12-10 21:00` 属于 `2026-12-10` 清醒日窗口 `[12-10 08:00, 12-11 01:00)`（17h）；
    - `2026-12-11 00:30` 仍属于 `2026-12-10` 清醒日窗口最后半小时；
    - `2026-12-11 03:00`（睡眠中）锚定即将或正在进入的下一清醒日 `2026-12-11` `[12-11 08:00, 12-12 01:00)`。
    """
    dt = datetime.datetime.fromtimestamp(ts)
    s_start = int(getattr(rhythm_cfg, "sleep_start_hour", 1) if rhythm_cfg else 1) % 24
    s_end = int(getattr(rhythm_cfg, "sleep_end_hour", 8) if rhythm_cfg else 8) % 24

    if s_start == s_end:
        day_start = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + datetime.timedelta(days=1)
        return dt.strftime("%Y-%m-%d"), day_start.date(), day_start.timestamp(), day_end.timestamp(), 24.0

    sleep_h = (s_end - s_start) if s_start < s_end else (24 - s_start + s_end)
    awake_h = float(max(1, 24 - sleep_h))

    if s_start < s_end:
        # 例如 01:00 ~ 08:00 睡觉：清醒窗口为当日 08:00 -> 次日 01:00
        if dt.hour < s_start:
            anchor = (dt - datetime.timedelta(days=1)).date()
        else:
            anchor = dt.date()
        w_start = datetime.datetime.combine(anchor, datetime.time(hour=s_end))
        w_end = w_start + datetime.timedelta(hours=awake_h)
    else:
        # 例如 23:00 ~ 07:00 睡觉：清醒窗口为当日 07:00 -> 当日 23:00
        if dt.hour >= s_start:
            anchor = (dt + datetime.timedelta(days=1)).date()
        else:
            anchor = dt.date()
        w_start = datetime.datetime.combine(anchor, datetime.time(hour=s_end))
        w_end = w_start + datetime.timedelta(hours=awake_h)

    return anchor.strftime("%Y-%m-%d"), anchor, w_start.timestamp(), w_end.timestamp(), awake_h


def sleep_consolidation_calendar_status(
    now: float, *, last_run_at: float, last_run_day: str, min_interval_hours: float
) -> str:
    """Return the nightly worker's local-day and elapsed-time eligibility."""
    if datetime.datetime.fromtimestamp(now).date().isoformat() == last_run_day:
        return "already_ran_today"
    if last_run_at > 0 and now - last_run_at < max(1.0, min_interval_hours) * 3600.0:
        return "cooldown"
    return "due"


def resolve_weekday_weights(energy_cfg: EnergyConfig | None) -> list[float]:
    """返回周一(0)至周日(6)的 7 天日预算权重列表。"""
    if energy_cfg is not None:
        raw = getattr(energy_cfg, "weekday_weights", None)
        if isinstance(raw, (list, tuple)) and len(raw) == 7:
            cleaned = [max(0.1, min(5.0, float(x))) for x in raw]
            if sum(cleaned) > 0:
                return cleaned
        wk_mult = max(0.3, min(4.0, float(getattr(energy_cfg, "weekend_budget_mult", 1.5) or 1.5)))
    else:
        wk_mult = 1.5
    return [1.0, 1.0, 1.0, 1.0, 1.0, round(wk_mult, 3), round(wk_mult, 3)]


def diurnal_hour_weight(
    hour: int,
    *,
    morning_weight: float = 0.65,
    evening_weight: float = 1.60,
) -> float:
    """给定本地小时 (0..23) 的热闹度活跃权重：早间偏静、下午基准 1.0、晚间 18:00~凌晨 01:59 黄金档加权。"""
    h = int(hour) % 24
    if 6 <= h < 12:
        return max(0.15, min(3.0, float(morning_weight)))
    if 12 <= h < 18:
        return 1.0
    # 18:00 ~ 23:59 及 00:00 ~ 05:59 熬夜黄金档
    return max(0.3, min(4.0, float(evening_weight)))


def learn_diurnal_hourly_weights(
    *,
    hourly_counts: list[int] | None,
    rhythm_cfg: RhythmConfig | None = None,
    morning_weight: float = 0.65,
    evening_weight: float = 1.60,
    prior_strength: float = 400.0,
) -> tuple[list[float], float, int]:
    """用 messages 24h 分布与三段先验做经验贝叶斯融合，返回 `(24h 权重, 实测融合占比, 清醒消息样本数)`。"""
    prior_24 = [
        diurnal_hour_weight(h, morning_weight=morning_weight, evening_weight=evening_weight)
        for h in range(24)
    ]
    if not hourly_counts or len(hourly_counts) != 24:
        return [round(w, 3) for w in prior_24], 0.0, 0

    s_start = int(getattr(rhythm_cfg, "sleep_start_hour", 1) if rhythm_cfg else 1) % 24
    s_end = int(getattr(rhythm_cfg, "sleep_end_hour", 8) if rhythm_cfg else 8) % 24

    def _is_sleep_hr(h: int) -> bool:
        if s_start == s_end:
            return False
        if s_start < s_end:
            return s_start <= h < s_end
        return h >= s_start or h < s_end

    awake_idx = [h for h in range(24) if not _is_sleep_hr(h)] or list(range(24))
    awake_msgs = sum(max(0, int(hourly_counts[h])) for h in awake_idx)
    if awake_msgs <= 0:
        return [round(w, 3) for w in prior_24], 0.0, 0

    prior_awake_mean = sum(prior_24[h] for h in awake_idx) / max(1, len(awake_idx))
    lam = min(0.85, float(awake_msgs) / (float(awake_msgs) + max(50.0, float(prior_strength))))
    out: list[float] = []
    for h in range(24):
        cnt = max(0, int(hourly_counts[h]))
        raw_emp = (cnt / float(awake_msgs)) * len(awake_idx) * prior_awake_mean
        emp_clamped = max(0.25, min(3.0, raw_emp))
        blended = (1.0 - lam) * prior_24[h] + lam * emp_clamped
        out.append(round(max(0.20, min(3.0, blended)), 3))
    return out, round(lam, 3), int(awake_msgs)


def learn_weekday_weights(
    *,
    energy_cfg: EnergyConfig | None,
    weekday_totals: list[int] | None,
    weekday_days: list[int] | None,
    min_observed_weekdays: int = 3,
    min_total_messages: int = 150,
) -> tuple[list[float], float]:
    """用近 N 天每天平均消息量平滑校准周一~周日日预算权重（若用户已手写 7 天权重则原样尊重）。"""
    prior_7 = resolve_weekday_weights(energy_cfg)
    if energy_cfg is not None:
        raw_manual = getattr(energy_cfg, "weekday_weights", None)
        if isinstance(raw_manual, (list, tuple)) and len(raw_manual) == 7:
            return prior_7, 0.0
    if not weekday_totals or not weekday_days or len(weekday_totals) != 7 or len(weekday_days) != 7:
        return prior_7, 0.0

    obs = [
        (d, max(0, int(weekday_totals[d])) / float(int(weekday_days[d])))
        for d in range(7)
        if int(weekday_days[d]) > 0 and int(weekday_totals[d]) > 0
    ]
    total_msgs = sum(max(0, int(x)) for x in weekday_totals)
    if len(obs) < min_observed_weekdays or total_msgs < min_total_messages:
        return prior_7, 0.0

    avg_by_day = dict(obs)
    overall_avg = sum(avg_by_day.values()) / max(1, len(avg_by_day))
    prior_mean = sum(prior_7) / 7.0
    coverage = len(obs) / 7.0

    out: list[float] = []
    lams: list[float] = []
    for d in range(7):
        if d in avg_by_day and overall_avg > 0.0:
            emp_w = max(0.45, min(2.5, (avg_by_day[d] / overall_avg) * prior_mean))
            days_d = float(int(weekday_days[d]))
            lam_d = min(0.75, coverage * (days_d / (days_d + 1.5)))
            lams.append(lam_d)
            blended = (1.0 - lam_d) * prior_7[d] + lam_d * emp_w
            out.append(round(max(0.40, min(2.5, blended)), 3))
        else:
            out.append(round(prior_7[d], 3))
    avg_lam = sum(lams) / max(1, len(lams))
    return out, round(avg_lam, 3)


def integrate_diurnal_weight(
    start_ts: float,
    end_ts: float,
    *,
    morning_weight: float = 0.65,
    evening_weight: float = 1.60,
    hourly_weights: list[float] | None = None,
) -> float:
    """在区间 `[start_ts, end_ts]` 上按 15 分钟切片积分日内活跃权重（单位：加权小时）。"""
    if end_ts <= start_ts:
        return 0.0
    use_table = isinstance(hourly_weights, (list, tuple)) and len(hourly_weights) == 24
    total = 0.0
    t = start_ts
    while t < end_ts:
        dt = min(900.0, end_ts - t)
        mid_hr = datetime.datetime.fromtimestamp(t + dt * 0.5).hour
        w = (
            max(0.15, min(4.0, float(hourly_weights[mid_hr])))
            if use_table
            else diurnal_hour_weight(mid_hr, morning_weight=morning_weight, evening_weight=evening_weight)
        )
        total += w * (dt / 3600.0)
        t += dt
    return total


def advance_by_diurnal_mass(
    start_ts: float,
    end_ts: float,
    target_mass: float,
    *,
    morning_weight: float = 0.65,
    evening_weight: float = 1.60,
    hourly_weights: list[float] | None = None,
) -> float:
    """从 `start_ts` 出发沿时间推进，直到累积满 `target_mass` 加权小时，返回目标时间戳。"""
    if target_mass <= 0.0 or end_ts <= start_ts:
        return start_ts
    use_table = isinstance(hourly_weights, (list, tuple)) and len(hourly_weights) == 24
    acc = 0.0
    t = start_ts
    while t < end_ts:
        dt = min(300.0, end_ts - t)
        mid_hr = datetime.datetime.fromtimestamp(t + dt * 0.5).hour
        w = (
            max(0.15, min(4.0, float(hourly_weights[mid_hr])))
            if use_table
            else diurnal_hour_weight(mid_hr, morning_weight=morning_weight, evening_weight=evening_weight)
        )
        dm = w * (dt / 3600.0)
        if acc + dm >= target_mass:
            frac = (target_mass - acc) / max(1e-9, dm)
            return t + dt * max(0.0, min(1.0, frac))
        acc += dm
        t += dt
    return end_ts


@dataclass(slots=True)
class VariantCostEntry:
    """单个标准会话变体的静态先验与在线实测校准状态。"""

    key: str
    label: str
    desc: str
    structural_prior_tokens: float  # 由当前 Prompt/Tools/Thinking 即时算出的结构底盘等效 Token
    residual_mult: float            # 在线实测残差乘子 alpha ∈ [0.45, 2.6]
    estimated_tokens: float         # 最终期望单耗 = structural_prior × residual_mult
    avg_steps: float
    cache_hit_rate: float
    samples: float
    avg_out_per_step: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "desc": self.desc,
            "structural_prior_tokens": round(self.structural_prior_tokens, 0),
            "residual_mult": round(self.residual_mult, 3),
            "estimated_tokens": round(self.estimated_tokens, 0),
            "avg_steps": round(self.avg_steps, 2),
            "cache_hit_rate": round(self.cache_hit_rate, 3),
            "avg_out_per_step": round(self.avg_out_per_step, 1),
            "samples": round(self.samples, 1),
        }


@dataclass(slots=True)
class ActiveBoutEnvelope:
    """单次 ACTIVE 活跃波次的生命周期信封（将单轮 Turn 收尾与整段波次在线解耦）。"""

    bout_id: int = 0
    active: bool = False
    started_at: float = 0.0
    planned_duration_sec: float = 1200.0
    bout_token_budget: float = 90_000.0
    tokens_used: float = 0.0
    turns_count: int = 0
    messages_sent: int = 0
    last_activity_at: float = 0.0
    source: str = ""  # "scheduled" | "hot_group" | "redeemed" | "console"

    @property
    def planned_end_at(self) -> float:
        return self.started_at + self.planned_duration_sec if self.active else 0.0

    def remaining_sec(self, now: float) -> float:
        if not self.active:
            return 0.0
        return max(0.0, self.planned_end_at - now)

    def remaining_tokens(self) -> float:
        if not self.active:
            return 0.0
        return max(0.0, self.bout_token_budget - self.tokens_used)

    def progress_ratio(self, now: float) -> float:
        if not self.active:
            return 0.0
        time_r = (now - self.started_at) / max(60.0, self.planned_duration_sec)
        tok_r = self.tokens_used / max(1000.0, self.bout_token_budget)
        return max(0.0, min(1.0, max(time_r, tok_r)))

    def is_meaningful(self, now: float | None = None) -> bool:
        """过滤掉“看了一眼无人可接、0 发言几秒退出”的假点火，避免白扣当日一次波次名额。"""
        ts = now if now is not None else self.last_activity_at or self.started_at
        dur = max(0.0, ts - self.started_at)
        return self.messages_sent > 0 or self.turns_count >= 2 or dur >= 150.0

    def to_dict(self, now: float | None = None) -> dict[str, Any]:
        ts = now if now is not None else time.time()
        elapsed = max(0.0, ts - self.started_at) if (self.active and self.started_at > 0) else 0.0
        return {
            "bout_id": self.bout_id,
            "active": self.active,
            "started_at": self.started_at,
            "planned_end_at": self.planned_end_at,
            "elapsed_sec": round(elapsed, 1),
            "elapsed_min": round(elapsed / 60.0, 1),
            "planned_duration_sec": round(self.planned_duration_sec, 1),
            "planned_duration_min": round(self.planned_duration_sec / 60.0, 1),
            "remaining_min": round(self.remaining_sec(ts) / 60.0, 1),
            "bout_token_budget": round(self.bout_token_budget, 0),
            "tokens_used": round(self.tokens_used, 0),
            "remaining_tokens": round(self.remaining_tokens(), 0),
            "progress_pct": round(self.progress_ratio(ts) * 100.0, 1),
            "turns_count": self.turns_count,
            "messages_sent": self.messages_sent,
            "last_activity_at": self.last_activity_at,
            "source": self.source,
        }


@dataclass(slots=True)
class RhythmPlanSnapshot:
    """会话后滚动节律规划器产出的完整决策与可观测快照。"""

    # 日期与月/日额度切分
    awake_day_key: str
    is_weekend: bool
    today_weight: float
    weekday_weights: list[float]
    monthly_effective_budget: int
    used_month: float
    remaining_month: float
    month_remaining_days: float
    month_health: float

    today_base_budget: float
    fed_today: int
    today_effective_budget: float
    used_today: float
    remaining_today: float

    # 剩余时间与四桶预算拆解
    awake_hours_total: float
    remaining_awake_hours: float
    sleep_reserve_tokens: float
    reactive_reserve_tokens: float
    controllable_budget_tokens: float
    planned_active_budget_tokens: float
    planned_rest_budget_tokens: float
    unallocated_surplus_tokens: float

    # 用户目标 vs 求解生效排期
    rhythm_style: str
    style_label: str
    requested_bouts: int
    requested_bout_minutes: float
    completed_bouts_today: int
    remaining_bouts_today: int
    planned_total_bouts_today: int
    effective_bout_minutes: float
    per_bout_token_budget: float
    expected_bout_cost_tokens: float
    active_turns_per_min: float

    rest_tick_sec: float
    expected_rest_peeks_remaining: float
    rest_wake_prob: float

    # 实时点火与波次状态
    is_sleeping_window: bool
    active_armed: bool
    next_active_window_at: float
    current_bout: ActiveBoutEnvelope

    # 静态底盘 + 5 类变体单耗表 + 截断告警
    static_prefix_tokens: int
    variants: dict[str, VariantCostEntry]
    clamped_by_budget: bool
    clamped_by_hard_limit: bool
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    subjective_feel: str = ""
    effective_weights: dict[str, Any] = field(default_factory=dict)
    activity_profile: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, now: float | None = None) -> dict[str, Any]:
        ts = now if now is not None else time.time()
        return {
            "awake_day_key": self.awake_day_key,
            "is_weekend": self.is_weekend,
            "today_weight": round(self.today_weight, 2),
            "weekday_weights": [round(x, 2) for x in self.weekday_weights],
            "monthly_effective_budget": self.monthly_effective_budget,
            "used_month": round(self.used_month, 1),
            "remaining_month": round(self.remaining_month, 1),
            "month_remaining_days": round(self.month_remaining_days, 2),
            "month_health": round(self.month_health, 4),
            "today_base_budget": round(self.today_base_budget, 0),
            "fed_today": self.fed_today,
            "today_effective_budget": round(self.today_effective_budget, 0),
            "used_today": round(self.used_today, 0),
            "remaining_today": round(self.remaining_today, 0),
            "awake_hours_total": round(self.awake_hours_total, 2),
            "remaining_awake_hours": round(self.remaining_awake_hours, 2),
            "sleep_reserve_tokens": round(self.sleep_reserve_tokens, 0),
            "reactive_reserve_tokens": round(self.reactive_reserve_tokens, 0),
            "controllable_budget_tokens": round(self.controllable_budget_tokens, 0),
            "planned_active_budget_tokens": round(self.planned_active_budget_tokens, 0),
            "planned_rest_budget_tokens": round(self.planned_rest_budget_tokens, 0),
            "unallocated_surplus_tokens": round(self.unallocated_surplus_tokens, 0),
            "rhythm_style": self.rhythm_style,
            "style_label": self.style_label,
            "requested_bouts": self.requested_bouts,
            "requested_bout_minutes": round(self.requested_bout_minutes, 1),
            "completed_bouts_today": self.completed_bouts_today,
            "remaining_bouts_today": self.remaining_bouts_today,
            "planned_total_bouts_today": self.planned_total_bouts_today,
            "effective_bout_minutes": round(self.effective_bout_minutes, 1),
            "per_bout_token_budget": round(self.per_bout_token_budget, 0),
            "expected_bout_cost_tokens": round(self.expected_bout_cost_tokens, 0),
            "active_turns_per_min": round(self.active_turns_per_min, 3),
            "rest_tick_sec": round(self.rest_tick_sec, 1),
            "rest_tick_min": round(self.rest_tick_sec / 60.0, 1),
            "expected_rest_peeks_remaining": round(self.expected_rest_peeks_remaining, 1),
            "rest_wake_prob": round(self.rest_wake_prob, 2),
            "is_sleeping_window": self.is_sleeping_window,
            "active_armed": self.active_armed,
            "next_active_window_at": self.next_active_window_at,
            "next_active_in_min": (
                0.0
                if self.active_armed or self.next_active_window_at <= 0
                else round(max(0.0, self.next_active_window_at - ts) / 60.0, 1)
            ),
            "current_bout": self.current_bout.to_dict(ts),
            "static_prefix_tokens": self.static_prefix_tokens,
            "variants": {k: v.to_dict() for k, v in self.variants.items()},
            "clamped_by_budget": self.clamped_by_budget,
            "clamped_by_hard_limit": self.clamped_by_hard_limit,
            "warnings": list(self.warnings),
            "notes": list(self.notes),
            "subjective_feel": self.subjective_feel,
            "effective_weights": dict(self.effective_weights),
            "activity_profile": dict(self.activity_profile),
        }


class VariantCostEstimator:
    """两层因子化单耗模型：静态提示词/工具底盘实时测算 + 5 类会话变体在线 EMA 校准。"""

    _STATE_KEY = "cost_variants"

    def __init__(
        self,
        db: KatBotDB | None = None,
        *,
        full_cfg: KatBotConfig | None = None,
        prompts: PromptManager | None = None,
        broker: ToolBroker | None = None,
    ) -> None:
        self._db = db
        self._cfg = full_cfg
        self._prompts = prompts
        self._broker = broker
        self._cached_static_sig: tuple[Any, ...] | None = None
        self._cached_static_tok: int = 2100

    def bind_runtime(
        self,
        *,
        full_cfg: KatBotConfig | None = None,
        prompts: PromptManager | None = None,
        broker: ToolBroker | None = None,
    ) -> None:
        if full_cfg is not None:
            self._cfg = full_cfg
        if prompts is not None:
            self._prompts = prompts
        if broker is not None:
            self._broker = broker
        self._cached_static_sig = None

    def measure_static_prefix_tokens(self) -> int:
        """实时测量当前激活提示词包 System Prompt + Core Tools Schema 的静态输入 Token 数。"""
        cfg = self._cfg
        pack = (cfg.prompts.pack if cfg else "Basic") or "Basic"
        sys_tok = 950
        tools_tok = 1150

        if self._prompts is not None and cfg is not None:
            try:
                sys_txt = self._prompts.render(
                    "system",
                    {
                        "bot_name": cfg.bot.name,
                        "persona_prompt": cfg.bot.persona_prompt.strip(),
                        "admins_list": cfg.bot.format_admins_list(),
                        "admins_section": cfg.bot.format_admins_section(),
                    },
                    pack=pack,
                )
                sys_tok = estimate_tokens(sys_txt)
            except Exception:
                sys_tok = 950

        if self._broker is not None:
            try:
                from ..tools.registry import ToolExecutionContext

                schemas = self._broker.get_openai_tools(ToolExecutionContext(session_id="cost_est"))
                tools_tok = estimate_tokens(json.dumps(schemas, ensure_ascii=False))
            except Exception:
                tools_tok = 1150

        self._cached_static_tok = max(300, int(sys_tok + tools_tok))
        return self._cached_static_tok

    def _load_state(self) -> dict[str, Any]:
        default_variants = {
            k: {
                "residual_mult": 1.0,
                "avg_steps": float(VARIANT_META[k]["default_steps"]),
                "cache_hit_rate": float(VARIANT_META[k]["default_cache_ratio"]),
                "avg_out_per_step": 0.0,
                "samples": 0.0,
            }
            for k in VARIANT_KEYS
        }
        raw: dict[str, Any] | None = None
        if self._db is not None:
            raw = self._db.get_state(self._STATE_KEY)
        if not isinstance(raw, dict) or not isinstance(raw.get("variants"), dict):
            # 尝试从配置包 [calibration].variants_json 冷启动恢复
            if self._cfg is not None and getattr(self._cfg.calibration, "variants_json", ""):
                try:
                    parsed = json.loads(self._cfg.calibration.variants_json)
                    if isinstance(parsed, dict):
                        for k in VARIANT_KEYS:
                            if isinstance(parsed.get(k), dict):
                                src = parsed[k]
                                default_variants[k] = {
                                    "residual_mult": max(0.45, min(2.6, float(src.get("residual_mult", 1.0)))),
                                    "avg_steps": max(1.0, min(12.0, float(src.get("avg_steps", default_variants[k]["avg_steps"])))),
                                    "cache_hit_rate": max(0.0, min(0.92, float(src.get("cache_hit_rate", default_variants[k]["cache_hit_rate"])))),
                                    "avg_out_per_step": max(0.0, min(8000.0, float(src.get("avg_out_per_step", 0.0)))),
                                    "samples": max(0.0, min(50.0, float(src.get("samples", 0.0)) * 0.5)),
                                }
                except Exception:
                    pass
            return {
                "model": (self._cfg.llm.route("main").model if self._cfg else ""),
                "variants": default_variants,
                "active_turns_per_min": 0.55,
                "rest_wake_prob": 0.45,
                "rest_reply_prob": 0.35,
                "direct_per_hour": 0.45,
                "updated_at": time.time(),
            }

        cur_model = (self._cfg.llm.route("main").model if self._cfg else "").strip()
        stored_model = str(raw.get("model") or "").strip()
        model_switched = bool(cur_model and stored_model and cur_model.lower() != stored_model.lower())

        merged = {}
        raw_v = raw.get("variants") or {}
        for k in VARIANT_KEYS:
            rv = raw_v.get(k) if isinstance(raw_v.get(k), dict) else {}
            res_m = max(0.45, min(2.6, float(rv.get("residual_mult", 1.0))))
            samp = max(0.0, float(rv.get("samples", 0.0)))
            avg_out = max(0.0, min(8000.0, float(rv.get("avg_out_per_step", 0.0))))
            cache_r = max(0.0, min(0.92, float(rv.get("cache_hit_rate", default_variants[k]["cache_hit_rate"]))))
            if model_switched:
                # 切换了底层主模型：重置旧模型专属的每步输出长度与缓存率偏移，残差阻尼回退以快速适应新模型
                res_m = 1.0 + (res_m - 1.0) * 0.4
                samp = min(samp, 2.0)
                avg_out = 0.0
                cache_r = 0.5 * cache_r + 0.5 * default_variants[k]["cache_hit_rate"]
            merged[k] = {
                "residual_mult": res_m,
                "avg_steps": max(1.0, min(12.0, float(rv.get("avg_steps", default_variants[k]["avg_steps"])))),
                "cache_hit_rate": round(cache_r, 3),
                "avg_out_per_step": round(avg_out, 1),
                "samples": samp,
            }
        out = {
            "model": cur_model or stored_model,
            "variants": merged,
            "active_turns_per_min": max(0.20, min(1.50, float(raw.get("active_turns_per_min", 0.55)))),
            "rest_wake_prob": max(0.12, min(0.92, float(raw.get("rest_wake_prob", 0.45)))),
            "rest_reply_prob": max(0.05, min(0.85, float(raw.get("rest_reply_prob", 0.35)))),
            "direct_per_hour": max(0.05, min(4.0, float(raw.get("direct_per_hour", 0.45)))),
            "updated_at": float(raw.get("updated_at") or time.time()),
        }
        if model_switched and self._db is not None:
            self._db.set_state(self._STATE_KEY, out)
        return out

    def resolve_role_weights(self, role: str = "main") -> tuple[float, float, float, str]:
        cfg = self._cfg
        if cfg is not None:
            return cfg.llm.resolve_token_weights(cfg.energy, role=role)
        return (1.0, 0.2, 3.0, "manual")

    def _compute_structural_prior(
        self,
        key: str,
        *,
        static_tok: int,
        avg_steps: float,
        cache_ratio: float,
        avg_out_per_step: float = 0.0,
        samples: float = 0.0,
    ) -> float:
        cfg = self._cfg
        t_cfg = cfg.thinking if cfg else None
        h_cfg = cfg.horizon if cfg else None

        if key == "sleep_consolidate":
            w_mem_in, _, w_mem_out, _ = self.resolve_role_weights("memory")
            mem_route = cfg.llm.route("memory") if cfg else None
            mem_cot, mem_verb, _ = _resolve_model_io_profile(
                mem_route.model if mem_route else "",
                enable_thinking=(mem_route.enable_thinking if mem_route else None),
                thinking_param_mode=(mem_route.thinking_param_mode if mem_route else "auto"),
                static_tok=1600,
            )
            s_tier = (getattr(t_cfg, "sleep_consolidate", "medium") if t_cfg else "medium") or "medium"
            max_tx_chars = int(getattr(cfg.memory, "sleep_consolidation_max_transcript_chars", 3600) if cfg else 3600)
            in_tok = 1600.0 + (max_tx_chars / 1.8) * 0.75
            struct_out = _tier_expected_output_tokens(
                s_tier, t_cfg, supports_cot=mem_cot, out_verbosity_mult=mem_verb
            ) + 420.0
            if avg_out_per_step > 0 and samples > 0:
                blend = min(0.70, samples / 6.0)
                out_tok = (1.0 - blend) * struct_out + blend * avg_out_per_step
            else:
                out_tok = struct_out
            return max(2000.0, in_tok * max(0.01, w_mem_in) + out_tok * max(0.05, w_mem_out))

        w_in, w_cache, w_out, _ = self.resolve_role_weights("main")
        w_sk_in, _, w_sk_out, _ = self.resolve_role_weights("skim")
        main_route = cfg.llm.route("main") if cfg else None
        supports_cot, out_verb, cold_cache_mult = _resolve_model_io_profile(
            main_route.model if main_route else "",
            enable_thinking=(main_route.enable_thinking if main_route else None),
            thinking_param_mode=(main_route.thinking_param_mode if main_route else "auto"),
            static_tok=static_tok,
        )

        meta = VARIANT_META[key]
        single_prev_chars = int(getattr(h_cfg, "wake_preview_max_chars", 900) if h_cfg else 900)
        multi_prev_chars = int(getattr(h_cfg, "wake_preview_total_max_chars", 1600) if h_cfg else 1600)
        wake_single_tok = 1150.0 + single_prev_chars * 0.52
        wake_multi_tok = 1450.0 + multi_prev_chars * 0.62
        p_multi = float(meta["multi_chat_prob"])
        wake_dyn_tok = (1.0 - p_multi) * wake_single_tok + p_multi * wake_multi_tok

        # 解析该变体对应的主思考档位
        base_tier = (getattr(t_cfg, "default", "low") if t_cfg else "low") or "low"
        if key in ("rest_peek", "rest_light"):
            tier = (getattr(t_cfg, "resting_heartbeat", "") if t_cfg else "") or base_tier
        elif key == "direct_call":
            tier = (getattr(t_cfg, "direct_call", "") if t_cfg else "") or base_tier
        else:
            tier = (getattr(t_cfg, "active", "medium") if t_cfg else "medium") or base_tier

        struct_out_per_step = _tier_expected_output_tokens(
            tier, t_cfg, supports_cot=supports_cot, out_verbosity_mult=out_verb
        )
        if avg_out_per_step > 0 and samples > 0:
            # 融合模型在线实测每步输出长度（保留对思考档位调整的结构敏感性）
            blend = min(0.65, samples / 8.0)
            out_per_step = (1.0 - blend) * struct_out_per_step + blend * avg_out_per_step
        else:
            out_per_step = struct_out_per_step

        # 冷启动尚未积累真实缓存率样本时，按模型族前缀缓存机制修正先验缓存率
        if samples < 1.0:
            eff_cache_ratio = max(0.0, min(0.92, cache_ratio * cold_cache_mult))
        else:
            eff_cache_ratio = max(0.0, min(0.95, cache_ratio))

        step1_in = float(static_tok) + wake_dyn_tok
        # 后续步骤带上有界的对话历史；稳定前缀仍可命中缓存。
        steps = max(1.0, float(avg_steps))
        extra_steps = max(0.0, steps - 1.0)
        loop_in = step1_in + 680.0
        total_in = step1_in + extra_steps * loop_in

        eff_in_weight = (1.0 - eff_cache_ratio) * max(0.01, w_in) + eff_cache_ratio * max(0.005, w_cache)
        main_eff = total_in * eff_in_weight + (steps * out_per_step) * max(0.05, w_out)

        # 顺带计入低概率触发 skim 子模型的期望摊销（按 skim 自身模型相对权重折算）
        skim_eff = float(meta["skim_prob"]) * (1450.0 * max(0.01, w_sk_in) + 140.0 * max(0.05, w_sk_out))
        return max(1200.0, main_eff + skim_eff)

    def snapshot_entries(self) -> tuple[int, dict[str, VariantCostEntry], dict[str, Any]]:
        """返回 `(static_prefix_tokens, 5类变体估算字典, 辅助速率状态)`。"""
        static_tok = self.measure_static_prefix_tokens()
        st = self._load_state()
        entries: dict[str, VariantCostEntry] = {}
        for k in VARIANT_KEYS:
            vs = st["variants"][k]
            prior = self._compute_structural_prior(
                k,
                static_tok=static_tok,
                avg_steps=vs["avg_steps"],
                cache_ratio=vs["cache_hit_rate"],
                avg_out_per_step=float(vs.get("avg_out_per_step", 0.0)),
                samples=float(vs.get("samples", 0.0)),
            )
            res_m = vs["residual_mult"]
            entries[k] = VariantCostEntry(
                key=k,
                label=VARIANT_META[k]["label"],
                desc=VARIANT_META[k]["desc"],
                structural_prior_tokens=prior,
                residual_mult=res_m,
                estimated_tokens=max(1000.0, prior * res_m),
                avg_steps=vs["avg_steps"],
                cache_hit_rate=vs["cache_hit_rate"],
                samples=vs["samples"],
                avg_out_per_step=float(vs.get("avg_out_per_step", 0.0)),
            )
        return static_tok, entries, st

    @staticmethod
    def classify_session(
        *,
        wake_reason: WakeReason | str,
        was_active: bool,
        steps: int,
        sent_count: int,
    ) -> str:
        r_str = wake_reason.value if isinstance(wake_reason, WakeReason) else str(wake_reason or "")
        if r_str == "sleep_consolidate":
            return "sleep_consolidate"
        if was_active or r_str == WakeReason.ACTIVE_CYCLE.value:
            return "active_turn"
        if r_str in (
            WakeReason.AT_BOT.value,
            WakeReason.ADMIN_MESSAGE.value,
            WakeReason.SPECIAL_PRIVATE.value,
            WakeReason.PLAN_DUE.value,
            WakeReason.CUSTOM_HOOK.value,
        ):
            return "direct_call"
        if steps <= 1 and sent_count <= 0:
            return "rest_peek"
        return "rest_light"

    def observe_session(
        self,
        *,
        wake_reason: WakeReason | str,
        was_active: bool,
        sent_count: int,
        steps: int,
        effective_tokens: float,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        now: float | None = None,
    ) -> str:
        """按本次会话特征自动归类到 5 类变体之一并更新在线单耗校准，返回命中的变体名。"""
        vkey = self.classify_session(
            wake_reason=wake_reason,
            was_active=was_active,
            steps=steps,
            sent_count=sent_count,
        )
        self.record_observation(
            variant_key=vkey,
            effective_tokens=effective_tokens,
            steps=steps,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            now=now,
        )
        return vkey

    def record_observation(
        self,
        *,
        variant_key: str,
        effective_tokens: float,
        steps: int = 1,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        now: float | None = None,
    ) -> None:
        """用一次真实完结的 Session 或夜间整理账单在线更新对应变体的单耗残差、步数、缓存率与每步输出量。"""
        if variant_key not in VARIANT_META or effective_tokens <= 0 or self._db is None:
            return
        ts = now if now is not None else time.time()
        static_tok = self.measure_static_prefix_tokens()
        st = self._load_state()
        vs = st["variants"][variant_key]

        alpha = 0.24 if vs["samples"] < 6.0 else 0.10
        obs_steps = max(1.0, min(12.0, float(max(1, steps))))
        vs["avg_steps"] = round(vs["avg_steps"] * (1.0 - alpha) + obs_steps * alpha, 3)

        if prompt_tokens > 0:
            obs_cache = max(0.0, min(0.95, float(cached_tokens) / float(prompt_tokens)))
            vs["cache_hit_rate"] = round(vs["cache_hit_rate"] * (1.0 - alpha) + obs_cache * alpha, 3)

        if completion_tokens > 0:
            obs_out = max(20.0, min(6000.0, float(completion_tokens) / obs_steps))
            prev_out = float(vs.get("avg_out_per_step", 0.0))
            vs["avg_out_per_step"] = round(
                obs_out if prev_out <= 0.0 else (prev_out * (1.0 - alpha) + obs_out * alpha),
                1,
            )

        prior = self._compute_structural_prior(
            variant_key,
            static_tok=static_tok,
            avg_steps=vs["avg_steps"],
            cache_ratio=vs["cache_hit_rate"],
            avg_out_per_step=float(vs.get("avg_out_per_step", 0.0)),
            samples=float(vs.get("samples", 0.0)) + 1.0,
        )
        obs_mult = float(effective_tokens) / max(500.0, prior)
        # Winsorize 防极端异常单轮污染稳态表
        clipped_mult = max(0.45, min(2.60, max(vs["residual_mult"] * 0.4, min(vs["residual_mult"] * 2.5, obs_mult))))
        vs["residual_mult"] = round(vs["residual_mult"] * (1.0 - alpha) + clipped_mult * alpha, 4)
        vs["samples"] = round(min(1000.0, vs["samples"] + 1.0), 1)
        st["updated_at"] = ts
        if self._cfg is not None:
            st["model"] = self._cfg.llm.route("main").model
        self._db.set_state(self._STATE_KEY, st)

    def record_rest_tick_check(
        self, *, woke_llm: bool | None = None, sent_reply: bool | None = None
    ) -> None:
        """分别记录巡检是否唤醒及已唤醒巡检的实际回复结果。"""
        if self._db is None:
            return
        st = self._load_state()
        if woke_llm is not None:
            st["rest_wake_prob"] = round(
                max(0.12, min(0.92, st["rest_wake_prob"] * 0.92 + float(woke_llm) * 0.08)),
                3,
            )
        if sent_reply is not None:
            st["rest_reply_prob"] = round(
                max(0.05, min(0.85, st["rest_reply_prob"] * 0.90 + (1.0 if sent_reply else 0.0) * 0.10)),
                3,
            )
        self._db.set_state(self._STATE_KEY, st)

    def record_active_bout_rate(self, *, duration_min: float, turns_count: int) -> None:
        """活跃波次结束时更新活跃期每分钟实际对话轮数 r_turns/min。"""
        if self._db is None or duration_min < 2.0 or turns_count < 1:
            return
        obs_rate = max(0.18, min(1.50, float(turns_count) / float(duration_min)))
        st = self._load_state()
        st["active_turns_per_min"] = round(st["active_turns_per_min"] * 0.80 + obs_rate * 0.20, 3)
        self._db.set_state(self._STATE_KEY, st)

    def export_compact_json(self) -> str:
        st = self._load_state()
        compact = {
            k: {
                "residual_mult": round(v["residual_mult"], 3),
                "avg_steps": round(v["avg_steps"], 2),
                "cache_hit_rate": round(v["cache_hit_rate"], 3),
                "avg_out_per_step": round(float(v.get("avg_out_per_step", 0.0)), 1),
                "samples": round(v["samples"], 1),
            }
            for k, v in st["variants"].items()
            if v.get("samples", 0) > 0
        }
        return json.dumps(compact, ensure_ascii=False, separators=(",", ":")) if compact else ""

    def reset(self) -> None:
        if self._db is not None:
            self._db.set_state(self._STATE_KEY, {})


def resolve_style_targets(energy_cfg: EnergyConfig) -> tuple[str, str, int, float, tuple[int, int], tuple[float, float]]:
    """根据配置的节律风格解析 `(style_key, style_label, req_bouts, req_min, elastic_bouts, elastic_min)`。"""
    raw_style = str(getattr(energy_cfg, "rhythm_style", "balanced_waves") or "balanced_waves").strip().lower()
    style = raw_style if raw_style in RHYTHM_STYLE_PRESETS else "balanced_waves"
    preset = RHYTHM_STYLE_PRESETS[style]

    raw_n = getattr(energy_cfg, "target_active_bouts_per_day", None)
    raw_d = getattr(energy_cfg, "target_active_bout_minutes", None)
    req_n = int(preset["bouts"] if raw_n is None else raw_n)
    req_d = float(preset["bout_minutes"] if raw_d is None else raw_d)

    e_bouts = (int(preset["min_bouts"]), int(preset["max_bouts"]))
    e_min = (float(preset["min_minutes"]), float(preset["max_minutes"]))
    return style, str(preset["label"]), req_n, req_d, e_bouts, e_min


def solve_rhythm_plan_stateless(
    *,
    now: float,
    energy_cfg: EnergyConfig,
    rhythm_cfg: RhythmConfig,
    monthly_base_budget: int,
    used_month: float,
    fed_month: int,
    month_offset: float,
    used_awake_day: float,
    fed_awake_day: int,
    completed_bouts_today: int,
    current_bout: ActiveBoutEnvelope,
    sleep_consolidation_needed: bool,
    static_prefix_tokens: int,
    variants: dict[str, VariantCostEntry],
    rates: dict[str, Any],
    stored_next_active_at: float = 0.0,
    recompute_next_window: bool = False,
    effective_weights: dict[str, Any] | None = None,
    hourly_weights: list[float] | None = None,
    learned_weekday_weights: list[float] | None = None,
    activity_profile: dict[str, Any] | None = None,
) -> RhythmPlanSnapshot:
    """纯函数式闭式滚动节律求解器（< 0.5 ms，运行时会话后重规划与 WebUI 配置实时预览 100% 同源）。"""
    from .energy import is_sleep_hour_at, local_month_bounds

    awake_key, anchor_date, w_start, w_end, awake_h = resolve_awake_day_window(now, rhythm_cfg)
    _, _, m_end, days_in_month = local_month_bounds(now)
    rem_days_raw = max(1.0, (m_end - now) / 86400.0)

    if isinstance(learned_weekday_weights, (list, tuple)) and len(learned_weekday_weights) == 7:
        weights_7 = [max(0.1, min(5.0, float(x))) for x in learned_weekday_weights]
    else:
        weights_7 = resolve_weekday_weights(energy_cfg)
    today_w = weights_7[anchor_date.weekday()]
    is_weekend = anchor_date.weekday() >= 5

    # 计算从当前清醒日 anchor_date 到本自然月末各天的总权重（含今日）
    end_dt = datetime.datetime.fromtimestamp(m_end - 1.0).date()
    sum_future_weights = 0.0
    cursor_d = anchor_date
    if cursor_d > end_dt:
        sum_future_weights = today_w
    else:
        while cursor_d <= end_dt:
            sum_future_weights += weights_7[cursor_d.weekday()]
            cursor_d += datetime.timedelta(days=1)
    sum_future_weights = max(today_w, sum_future_weights)

    b_m = max(10_000, int(monthly_base_budget))
    monthly_eff = b_m + max(0, int(fed_month))
    rem_month = max(0.0, float(monthly_eff) - float(used_month) + float(month_offset))

    # 今日起床池 = 当前月剩余 + 今日已用 - 今日投喂（日内恒等不漂移，冷清日未用完次日 100% 自动滚入剩余池）
    pool_at_day_start = max(0.0, rem_month + max(0.0, used_awake_day) - max(0.0, float(fed_awake_day)))
    today_base = pool_at_day_start * (today_w / sum_future_weights)
    today_eff = min(rem_month + max(0.0, used_awake_day), today_base + max(0, int(fed_awake_day)))
    rem_today = min(rem_month, max(0.0, today_eff - max(0.0, used_awake_day)))

    # 月健康度：当前加权日可用基线 vs 理论月均加权日基线
    avg_w = sum(weights_7) / 7.0
    planned_weighted_today = (float(b_m) / max(1.0, float(days_in_month))) * (today_w / max(0.1, avg_w))
    month_health = (today_base / max(1.0, planned_weighted_today)) if rem_month > 0 else 0.0

    is_sleeping = is_sleep_hour_at(now, rhythm_cfg)
    if is_sleeping:
        rem_awake_h = awake_h
        eff_plan_start = w_start
    else:
        rem_awake_h = max(0.10, min(awake_h, (w_end - now) / 3600.0))
        eff_plan_start = max(now, w_start)

    # 1. 扣除两项刚性预留：今晚睡眠记忆整理 + 剩余时长被动强唤醒预留
    c_peek = variants["rest_peek"].estimated_tokens
    c_light = variants["rest_light"].estimated_tokens
    c_direct = variants["direct_call"].estimated_tokens
    c_active = variants["active_turn"].estimated_tokens
    c_sleep = variants["sleep_consolidate"].estimated_tokens

    sleep_res = min(rem_today * 0.35, c_sleep) if (sleep_consolidation_needed and rem_today > 0) else 0.0
    after_sleep = max(0.0, rem_today - sleep_res)

    direct_rate = float(rates.get("direct_per_hour", 0.45))
    raw_reactive = direct_rate * rem_awake_h * c_direct
    reactive_res = min(after_sleep * 0.22, raw_reactive)
    b_ctrl = max(0.0, after_sleep - reactive_res)

    # 若当前正处于进行中的活跃波次，优先保障其剩余波次预算，再规划后续波次
    ongoing_commit = current_bout.remaining_tokens() if current_bout.active else 0.0
    b_ctrl_after_ongoing = max(0.0, b_ctrl - ongoing_commit)

    # 2. 解析用户期望与硬物理/防刷屏上限
    style_key, style_label, req_n_raw, req_d_raw, elastic_bouts, elastic_min = resolve_style_targets(energy_cfg)
    warnings: list[str] = []
    notes: list[str] = []
    clamped_hard = False
    clamped_budget = False

    req_n = max(0, int(req_n_raw))
    req_d = float(req_d_raw)
    if req_n > HARD_MAX_BOUTS_PER_DAY:
        clamped_hard = True
        warnings.append(f"期望日活跃次数({req_n}) 超出硬上限 {HARD_MAX_BOUTS_PER_DAY} 次，已按 {HARD_MAX_BOUTS_PER_DAY} 次截断。")
        req_n = HARD_MAX_BOUTS_PER_DAY
    if req_d < HARD_MIN_BOUT_MIN or req_d > HARD_MAX_BOUT_MIN:
        clamped_hard = True
        clamped_d = max(HARD_MIN_BOUT_MIN, min(HARD_MAX_BOUT_MIN, req_d))
        warnings.append(
            f"期望单次活跃时长({req_d:.0f}m) 超出硬边界 [{HARD_MIN_BOUT_MIN:.0f}m, {HARD_MAX_BOUT_MIN:.0f}m]，已截断为 {clamped_d:.0f}m。"
        )
        req_d = clamped_d

    max_duty = max(0.10, min(0.60, float(getattr(energy_cfg, "max_active_duty_ratio", 0.40) or 0.40)))
    max_total_act_min_day = awake_h * 60.0 * max_duty
    if req_n * req_d > max_total_act_min_day and req_n > 0:
        clamped_hard = True
        # 优先缩时长再缩次数以守住防话痨总占空比
        fit_d = max(HARD_MIN_BOUT_MIN, math.floor(max_total_act_min_day / req_n))
        fit_n = min(req_n, max(1, int(max_total_act_min_day // fit_d)))
        warnings.append(
            f"期望日总活跃时长({req_n}×{req_d:.0f}m={req_n*req_d:.0f}m) 超过清醒时长 {max_duty*100:.0f}% 防话痨红线"
            f"({max_total_act_min_day:.0f}m)，已截断为 {fit_n} 次 × {fit_d:.0f}m。"
        )
        req_n, req_d = fit_n, float(fit_d)

    # 剩余时间物理能容纳的未来波次数上限（扣除正在进行中的波次剩余分钟）
    ongoing_rem_min = (current_bout.remaining_sec(now) / 60.0) if current_bout.active else 0.0
    rem_avail_min = max(0.0, rem_awake_h * 60.0 - ongoing_rem_min)
    done_plus_ongoing = int(completed_bouts_today) + (1 if current_bout.active else 0)
    target_rem_n = max(0, req_n - done_plus_ongoing)
    phys_max_rem_n = (
        int(max(0.0, (rem_avail_min * max_duty * 1.35)) // max(HARD_MIN_BOUT_MIN, min(req_d, 15.0)))
        if rem_avail_min >= HARD_MIN_BOUT_MIN
        else 0
    )
    phys_max_rem_n = min(
        HARD_MAX_BOUTS_PER_DAY,
        phys_max_rem_n,
        int((rem_avail_min + HARD_MIN_BOUT_GAP_MIN * 0.5) // (HARD_MIN_BOUT_MIN + HARD_MIN_BOUT_GAP_MIN * 0.5)),
    )
    n0 = min(target_rem_n, max(0, phys_max_rem_n))
    d0 = req_d

    # 3. 成本函数：活跃单波成本 & 休息巡检成本
    turns_per_min = max(0.20, min(1.50, float(rates.get("active_turns_per_min", 0.55))))
    p_wake = max(0.12, min(0.92, float(rates.get("rest_wake_prob", 0.45))))
    p_reply = max(0.05, min(0.85, float(rates.get("rest_reply_prob", 0.35))))
    c_rest_hb = (1.0 - p_reply) * c_peek + p_reply * c_light

    def _bout_cost(dur_min: float) -> float:
        return (1.0 + turns_per_min * max(HARD_MIN_BOUT_MIN, dur_min)) * c_active

    def _rest_cost(total_act_min: float, tick_sec: float) -> tuple[float, float]:
        rest_sec = max(0.0, (rem_avail_min - total_act_min) * 60.0)
        peeks = (rest_sec / max(HARD_MIN_REST_TICK_SEC, tick_sec)) * p_wake
        return peeks * c_rest_hb, peeks

    min_rest_cost, _ = _rest_cost(n0 * d0, HARD_MAX_REST_TICK_SEC)
    desired_active_cost = n0 * _bout_cost(d0)

    # 4. 闭式求解 (n_eff, d_eff, b_bout, rest_tick_sec)
    if rem_month <= 0.0:
        n_eff = 0
        d_eff = d0
        b_bout = 0.0
        rest_tick = HARD_MAX_REST_TICK_SEC
        clamped_budget = True
        warnings.append("本月等效 Token 硬预算已耗尽，所有计费模型请求与活跃排期已暂停。")
    elif desired_active_cost + min_rest_cost > b_ctrl_after_ongoing and n0 > 0:
        # 预算不足分支：先将休息巡检拉稀到上限省钱，再用剩余额度尽可能保住活跃波次
        clamped_budget = True
        rest_tick = HARD_MAX_REST_TICK_SEC
        avail_for_act = max(0.0, b_ctrl_after_ongoing - min_rest_cost)
        min_viable_d = max(HARD_MIN_BOUT_MIN, min(d0, 8.0))
        cost_at_min_d = _bout_cost(min_viable_d)

        if avail_for_act < cost_at_min_d * 0.75:
            n_eff = 0
            d_eff = min_viable_d
            b_bout = 0.0
            # 用仅剩的一点预算维持低频休息心跳
            if b_ctrl_after_ongoing > 0:
                max_peeks = b_ctrl_after_ongoing / max(500.0, c_rest_hb)
                rest_sec = rem_avail_min * 60.0
                if max_peeks > 0:
                    rest_tick = max(
                        600.0,
                        min(HARD_MAX_REST_TICK_SEC, (rest_sec * p_wake) / max_peeks),
                    )
        else:
            # 优先缩时长到 min_viable_d，不够再减波次数
            n_eff = min(n0, max(1, int(avail_for_act // cost_at_min_d)))
            per_bout_avail = avail_for_act / n_eff
            solved_d = (per_bout_avail / max(500.0, c_active) - 1.0) / turns_per_min
            d_eff = round(max(min_viable_d, min(d0, solved_d)), 1)
            b_bout = max(c_active * 1.5, per_bout_avail)

        if n_eff < n0 or d_eff < d0 - 1.0:
            warnings.append(
                f"当前今日剩余可控额度({round(b_ctrl_after_ongoing):,} eff) 不足支撑剩余 {n0}×{d0:.0f}m 活跃排期"
                f"（约需 {round(desired_active_cost + min_rest_cost):,}），已自动收敛为 {n_eff} 次 × {d_eff:.0f}m + "
                f"{rest_tick/60.0:.0f}m 休息巡检。"
            )
    else:
        # 预算充足/富余分支：完整满足 (n0, d0)，并将富余额度优先用于舒适巡检、充实波次预算及风格弹性上浮
        n_eff = n0
        d_eff = d0
        # 若用户在预设风格（非 custom）下预算极充裕且今日尚未跑满，可在弹性带内温和扩充以充分利用日额度
        if style_key != "custom" and n_eff > 0:
            max_style_d = min(HARD_MAX_BOUT_MIN, elastic_min[1])
            comfort_rest_cost, _ = _rest_cost(n_eff * d_eff, 600.0)
            surplus_for_expand = b_ctrl_after_ongoing - (n_eff * _bout_cost(d_eff) + comfort_rest_cost)
            if surplus_for_expand > c_active * 2.0 and d_eff < max_style_d:
                extra_min_per_bout = (surplus_for_expand * 0.55 / n_eff) / max(500.0, c_active * turns_per_min)
                cand_d = min(max_style_d, d_eff + extra_min_per_bout)
                if (n_eff * cand_d) <= rem_avail_min * max_duty:
                    d_eff = round(cand_d, 1)

        base_bout_cost = _bout_cost(d_eff)
        act_base_total = n_eff * base_bout_cost
        rem_for_rest_and_pad = max(0.0, b_ctrl_after_ongoing - act_base_total)

        # 反推可将预算充分利用的休息心跳间隔（钳制在 [360s, 2400s] 的自然休息区间内）
        rest_sec = max(0.0, (rem_avail_min - n_eff * d_eff) * 60.0)
        if rem_for_rest_and_pad <= 0 or rest_sec <= 0:
            rest_tick = 1200.0
        else:
            # 将剩余额度的 ~55% 分给休息巡检加密，~45% 充实活跃波次单波信封上限
            rest_budget_target = rem_for_rest_and_pad * (0.55 if n_eff > 0 else 1.0)
            target_peeks = rest_budget_target / max(500.0, c_rest_hb)
            raw_tick = (rest_sec * p_wake) / max(0.5, target_peeks)
            rest_tick = max(360.0, min(2400.0, raw_tick))

        actual_rest_cost, _ = _rest_cost(n_eff * d_eff, rest_tick)
        leftover = max(0.0, b_ctrl_after_ongoing - act_base_total - actual_rest_cost)
        if n_eff > 0:
            pad_per_bout = min(base_bout_cost * 0.55, leftover / n_eff)
            b_bout = base_bout_cost + pad_per_bout
        else:
            b_bout = base_bout_cost

    planned_act_cost = ongoing_commit + n_eff * (b_bout if n_eff > 0 else 0.0)
    planned_rest_cost, exp_peeks = _rest_cost(n_eff * d_eff, rest_tick)
    unallocated = max(0.0, b_ctrl - planned_act_cost - planned_rest_cost)
    if unallocated > max(40_000.0, today_eff * 0.18) and not clamped_budget and rem_month > 0:
        notes.append(
            f"今日额度宽裕：已按拟人防刷屏边界排满，预计结余约 {round(unallocated):,} eff 将自动滚入本月后续天数。"
        )

    # 5. 按日内时段热闹度权重积分（早静/午平/晚黄金档）计算下一次活跃窗口与 ACTIVE_ARMED 状态
    morning_w = float(getattr(energy_cfg, "morning_activity_weight", 0.65) or 0.65)
    evening_w = float(getattr(energy_cfg, "evening_activity_weight", 1.60) or 1.60)

    if current_bout.active or is_sleeping or n_eff <= 0 or rem_month <= 0:
        next_win_at = 0.0
        armed = False
    else:
        if (not recompute_next_window) and stored_next_active_at > 0 and stored_next_active_at <= w_end:
            next_win_at = stored_next_active_at
        else:
            rem_mass = integrate_diurnal_weight(
                eff_plan_start,
                w_end,
                morning_weight=morning_w,
                evening_weight=evening_w,
                hourly_weights=hourly_weights,
            )
            # 在加权时间轴上均匀切分：黄金档权重高 -> 现实钟表间隔自动缩短，早间权重低 -> 间隔自动拉长
            step_mass = rem_mass / (n_eff + 0.65)
            cand_ts = advance_by_diurnal_mass(
                eff_plan_start,
                w_end,
                step_mass * 0.65,
                morning_weight=morning_w,
                evening_weight=evening_w,
                hourly_weights=hourly_weights,
            )
            min_gap_ts = now + HARD_MIN_BOUT_GAP_MIN * 60.0 if completed_bouts_today > 0 else now
            next_win_at = min(w_end - 300.0, max(min_gap_ts, cand_ts))
        armed = now >= next_win_at

    # 6. 生成注入给主模型的自然主观体感（绝不暴露会计报表数字）
    if rem_month <= 0:
        feel = "本月额度已耗尽"
    elif is_sleeping:
        feel = "深夜犯困迷糊中，只想简短应付完接着睡"
    elif current_bout.active:
        rem_m = max(1, int(round(current_bout.remaining_sec(now) / 60.0)))
        prog = current_bout.progress_ratio(now)
        if prog >= 0.78 or rem_m <= 3:
            feel = "这阵子已经水了挺久，接完眼巴前这几句就准备收手机歇会儿"
        elif prog >= 0.45:
            feel = f"正在群里聊在兴头上，大概还能接着泡十来分钟"
        else:
            feel = f"刚闲下来打开手机精神正好，打算在群里多泡一会儿（约 {rem_m} 分钟）"
    elif clamped_budget and n_eff == 0:
        feel = "今天前面聊得挺多有点累了，只在后台省着劲偶尔瞄一眼"
    elif armed:
        feel = "已经歇够了精神不错，看到有意思的热闹话头随时准备留下来多聊会儿"
    else:
        feel = "正在忙自己的事休息中，只是顺手划开屏幕扫一眼；除非话题特别来劲，否则随手接一句或潜水就撤"

    exp_one_bout = _bout_cost(d_eff)
    return RhythmPlanSnapshot(
        awake_day_key=awake_key,
        is_weekend=is_weekend,
        today_weight=today_w,
        weekday_weights=weights_7,
        monthly_effective_budget=monthly_eff,
        used_month=used_month,
        remaining_month=rem_month,
        month_remaining_days=rem_days_raw,
        month_health=month_health,
        today_base_budget=today_base,
        fed_today=int(fed_awake_day),
        today_effective_budget=today_eff,
        used_today=used_awake_day,
        remaining_today=rem_today,
        awake_hours_total=awake_h,
        remaining_awake_hours=rem_awake_h,
        sleep_reserve_tokens=sleep_res,
        reactive_reserve_tokens=reactive_res,
        controllable_budget_tokens=b_ctrl,
        planned_active_budget_tokens=planned_act_cost,
        planned_rest_budget_tokens=planned_rest_cost,
        unallocated_surplus_tokens=unallocated,
        rhythm_style=style_key,
        style_label=style_label,
        requested_bouts=req_n,
        requested_bout_minutes=req_d,
        completed_bouts_today=int(completed_bouts_today),
        remaining_bouts_today=n_eff,
        planned_total_bouts_today=done_plus_ongoing + n_eff,
        effective_bout_minutes=d_eff,
        per_bout_token_budget=b_bout if n_eff > 0 else exp_one_bout,
        expected_bout_cost_tokens=exp_one_bout,
        active_turns_per_min=turns_per_min,
        rest_tick_sec=rest_tick,
        expected_rest_peeks_remaining=exp_peeks,
        rest_wake_prob=p_wake,
        is_sleeping_window=is_sleeping,
        active_armed=armed,
        next_active_window_at=next_win_at,
        current_bout=current_bout,
        static_prefix_tokens=static_prefix_tokens,
        variants=variants,
        clamped_by_budget=clamped_budget,
        clamped_by_hard_limit=clamped_hard,
        warnings=warnings,
        notes=notes,
        subjective_feel=feel,
        effective_weights=dict(effective_weights or {}),
        activity_profile=dict(activity_profile or {}),
    )


class RhythmPlanner:
    """持久化会话后滚动节律规划器（管理今日波次计数、当前活跃波次信封与下一次蓄势窗口）。"""

    _STATE_KEY = "rhythm_planner"

    def __init__(
        self,
        db: KatBotDB,
        *,
        full_cfg: KatBotConfig,
        cost_estimator: VariantCostEstimator | None = None,
    ) -> None:
        self._db = db
        self._cfg = full_cfg
        self.costs = cost_estimator or VariantCostEstimator(db, full_cfg=full_cfg)
        self._last_plan: RhythmPlanSnapshot | None = None
        self._activity_cache_key: tuple[int, int] | None = None
        self._activity_cache_val: dict[str, Any] | None = None

    def set_full_config(
        self,
        full_cfg: KatBotConfig,
        *,
        prompts: PromptManager | None = None,
        broker: ToolBroker | None = None,
    ) -> None:
        self._cfg = full_cfg
        self.costs.bind_runtime(full_cfg=full_cfg, prompts=prompts, broker=broker)
        self._activity_cache_key = None

    def _resolve_activity_weights(
        self, now: float
    ) -> tuple[list[float] | None, list[float] | None, dict[str, Any]]:
        """根据近 N 天 messages 表分布与先验融合生成 24h 与 7 天活跃权重（5 分钟内存缓存）。"""
        e_cfg = self._cfg.energy
        morning_w = float(getattr(e_cfg, "morning_activity_weight", 0.65) or 0.65)
        evening_w = float(getattr(e_cfg, "evening_activity_weight", 1.60) or 1.60)
        auto_enabled = bool(getattr(e_cfg, "auto_activity_weights", True))
        learn_days = max(3, min(60, int(getattr(e_cfg, "activity_learn_days", 14) or 14)))

        if not auto_enabled:
            prior_24 = [
                round(diurnal_hour_weight(h, morning_weight=morning_w, evening_weight=evening_w), 3)
                for h in range(24)
            ]
            return None, None, {
                "auto_enabled": False,
                "source": "prior",
                "learn_days": learn_days,
                "total_messages": 0,
                "distinct_days": 0,
                "hourly_blend": 0.0,
                "weekday_blend": 0.0,
                "hourly_weights": prior_24,
            }

        bucket = int(now // 300.0)
        cache_key = (learn_days, bucket)
        if self._activity_cache_key == cache_key and self._activity_cache_val is not None:
            raw_prof = self._activity_cache_val
        else:
            raw_prof = self._db.get_message_activity_profile(now - learn_days * 86400.0, until_ts=now)
            self._activity_cache_key = cache_key
            self._activity_cache_val = raw_prof

        hourly_w, hr_blend, awake_msgs = learn_diurnal_hourly_weights(
            hourly_counts=raw_prof.get("hourly_counts"),
            rhythm_cfg=self._cfg.rhythm,
            morning_weight=morning_w,
            evening_weight=evening_w,
        )
        weekday_w, wd_blend = learn_weekday_weights(
            energy_cfg=e_cfg,
            weekday_totals=raw_prof.get("weekday_totals"),
            weekday_days=raw_prof.get("weekday_days"),
        )
        source = "learned" if (hr_blend > 0.0 or wd_blend > 0.0) else "prior"
        summary = {
            "auto_enabled": True,
            "source": source,
            "learn_days": learn_days,
            "total_messages": int(raw_prof.get("total_messages") or 0),
            "awake_messages": awake_msgs,
            "distinct_days": int(raw_prof.get("distinct_days") or 0),
            "hourly_blend": hr_blend,
            "weekday_blend": wd_blend,
            "hourly_weights": hourly_w,
            "weekday_weights": weekday_w,
        }
        return (hourly_w if hr_blend > 0.0 else None), (weekday_w if wd_blend > 0.0 else None), summary

    def _load_runtime_state(self, now: float) -> dict[str, Any]:
        awake_key, _, _, _, _ = resolve_awake_day_window(now, self._cfg.rhythm)
        raw = self._db.get_state(self._STATE_KEY)
        if not isinstance(raw, dict):
            raw = {}
        same_day = raw.get("awake_day_key") == awake_key
        return {
            "awake_day_key": awake_key,
            "completed_bouts": max(0, int(raw.get("completed_bouts", 0))) if same_day else 0,
            "last_bout_ended_at": float(raw.get("last_bout_ended_at", 0.0)),
            "last_bout_started_at": float(raw.get("last_bout_started_at", 0.0)),
            "next_active_window_at": float(raw.get("next_active_window_at", 0.0)) if same_day else 0.0,
            "bout_seq": max(0, int(raw.get("bout_seq", 0))),
            "bout": raw["bout"] if isinstance(raw.get("bout"), dict) else {},
            "updated_at": float(raw.get("updated_at", now)),
        }

    def _save_runtime_state(self, st: dict[str, Any]) -> None:
        self._db.set_state(self._STATE_KEY, st)

    @staticmethod
    def _parse_bout(raw: dict[str, Any]) -> ActiveBoutEnvelope:
        if not raw or not raw.get("active"):
            return ActiveBoutEnvelope()
        return ActiveBoutEnvelope(
            bout_id=int(raw.get("bout_id", 0)),
            active=True,
            started_at=float(raw.get("started_at", 0.0)),
            planned_duration_sec=max(60.0, float(raw.get("planned_duration_sec", 1200.0))),
            bout_token_budget=max(2000.0, float(raw.get("bout_token_budget", 80_000.0))),
            tokens_used=max(0.0, float(raw.get("tokens_used", 0.0))),
            turns_count=max(0, int(raw.get("turns_count", 0))),
            messages_sent=max(0, int(raw.get("messages_sent", 0))),
            last_activity_at=float(raw.get("last_activity_at", 0.0)),
            source=str(raw.get("source") or "scheduled"),
        )

    @staticmethod
    def _serialize_bout(b: ActiveBoutEnvelope) -> dict[str, Any]:
        if not b.active:
            return {"active": False}
        return {
            "bout_id": b.bout_id,
            "active": True,
            "started_at": b.started_at,
            "planned_duration_sec": b.planned_duration_sec,
            "bout_token_budget": b.bout_token_budget,
            "tokens_used": b.tokens_used,
            "turns_count": b.turns_count,
            "messages_sent": b.messages_sent,
            "last_activity_at": b.last_activity_at,
            "source": b.source,
        }

    def active_bout_status(
        self, *, active_since: float
    ) -> tuple[ActiveBoutEnvelope | None, bool]:
        """Read the current envelope and whether the in-memory ACTIVE period already ended."""
        raw = self._db.get_state(self._STATE_KEY)
        if not isinstance(raw, dict):
            return None, False
        incumbent = raw.get("bout")
        if isinstance(incumbent, dict) and incumbent.get("active"):
            return self._parse_bout(incumbent), False
        ended = 0 < active_since and (
            float(raw.get("last_bout_started_at", 0.0)) <= active_since <= float(raw.get("last_bout_ended_at", 0.0))
        )
        return None, ended

    def _sleep_consolidation_needed(self, now: float) -> bool:
        m_cfg = self._cfg.memory
        if not m_cfg.enable_background_consolidation or m_cfg.consolidation_schedule != "sleep_nightly":
            return False
        rcfg = self._cfg.rhythm
        sleep_hours = (rcfg.sleep_end_hour - rcfg.sleep_start_hour) % 24
        if sleep_hours == 0:
            return False

        from .energy import is_sleep_hour_at

        _, _, awake_start, awake_end, _ = resolve_awake_day_window(now, rcfg)
        sleep_delta = datetime.timedelta(hours=sleep_hours)
        if is_sleep_hour_at(now, rcfg):
            sleep_start, sleep_end = now, awake_start
        else:
            sleep_start = awake_end
            sleep_end = (datetime.datetime.fromtimestamp(awake_end) + sleep_delta).timestamp()

        meta = self._db.get_state("sleep_consolidation_state") or {}
        last_run_at = float(meta.get("last_run_at") or 0.0)
        last_run_day = str(meta.get("last_run_day") or "")
        interval_hours = m_cfg.sleep_consolidation_min_interval_hours
        candidate = sleep_start
        if last_run_at > 0:
            candidate = max(candidate, last_run_at + max(1.0, interval_hours) * 3600.0)
        status = sleep_consolidation_calendar_status(
            candidate, last_run_at=last_run_at, last_run_day=last_run_day,
            min_interval_hours=interval_hours,
        )
        if status == "already_ran_today":
            local = datetime.datetime.fromtimestamp(candidate)
            next_date = local.date() + datetime.timedelta(days=1)
            candidate = datetime.datetime.combine(next_date, datetime.time()).timestamp()
        return candidate < sleep_end

    def _query_ledger(self, now: float) -> tuple[float, int, float, int]:
        from .energy import local_month_bounds

        m_key, m_start, m_end, _ = local_month_bounds(now)
        _, _, _, awake_end, _ = resolve_awake_day_window(now, self._cfg.rhythm)
        used_m = self._db.sum_effective_tokens_since(m_start, until_ts=m_end)
        fed_m = self._db.sum_month_token_feeds(m_key)

        # The accounting day starts at the preceding bedtime, not at wake-up.
        start = datetime.datetime.fromtimestamp(awake_end) - datetime.timedelta(days=1)
        day_start = max(m_start, start.timestamp())
        day_end = min(m_end, awake_end)
        used_d = self._db.sum_effective_tokens_since(day_start, until_ts=day_end)
        fed_d = self._db.sum_token_feeds_since(day_start, until_ts=day_end)
        return used_m, fed_m, used_d, fed_d

    def evaluate(
        self,
        now: float | None = None,
        *,
        month_offset: float = 0.0,
        recompute_window: bool = False,
        persist_window: bool = False,
    ) -> RhythmPlanSnapshot:
        """评估（或重算）当前时刻的完整节律规划快照。"""
        ts = now if now is not None else time.time()
        st = self._load_runtime_state(ts)
        bout = self._parse_bout(st["bout"])

        used_m, fed_m, used_d, fed_d = self._query_ledger(ts)
        static_tok, variants, rates = self.costs.snapshot_entries()
        w_in, w_cache, w_out, w_src = self.costs.resolve_role_weights("main")
        eff_weights = {
            "prompt": round(w_in, 4),
            "cached": round(w_cache, 4),
            "completion": round(w_out, 4),
            "source": w_src,
        }
        hourly_w, learned_wd_w, act_profile = self._resolve_activity_weights(ts)
        # 从近 24 小时被动直呼样本温和校准 direct_per_hour
        plan = solve_rhythm_plan_stateless(
            now=ts,
            energy_cfg=self._cfg.energy,
            rhythm_cfg=self._cfg.rhythm,
            monthly_base_budget=self._cfg.energy.monthly_effective_budget,
            used_month=used_m,
            fed_month=fed_m,
            month_offset=month_offset,
            used_awake_day=used_d,
            fed_awake_day=fed_d,
            completed_bouts_today=st["completed_bouts"],
            current_bout=bout,
            sleep_consolidation_needed=self._sleep_consolidation_needed(ts),
            static_prefix_tokens=static_tok,
            variants=variants,
            rates=rates,
            stored_next_active_at=st["next_active_window_at"],
            recompute_next_window=recompute_window or (st["next_active_window_at"] <= 0.0),
            effective_weights=eff_weights,
            hourly_weights=hourly_w,
            learned_weekday_weights=learned_wd_w,
            activity_profile=act_profile,
        )
        if (persist_window or st["next_active_window_at"] <= 0.0) and (
            st["next_active_window_at"] != plan.next_active_window_at
        ):
            st["next_active_window_at"] = plan.next_active_window_at
            st["updated_at"] = ts
            self._save_runtime_state(st)
        self._last_plan = plan
        return plan

    def replan(self, now: float | None = None, *, month_offset: float = 0.0) -> RhythmPlanSnapshot:
        """每次 Session 结束、投喂或热改配置后显式重算后续排期并持久化下一活跃窗口。"""
        return self.evaluate(
            now=now,
            month_offset=month_offset,
            recompute_window=True,
            persist_window=True,
        )

    def _finalize_bout_in_state(
        self,
        st: dict[str, Any],
        bout: ActiveBoutEnvelope,
        ts: float,
    ) -> dict[str, Any]:
        dur_min = max(0.0, (ts - bout.started_at) / 60.0)
        self.costs.record_active_bout_rate(duration_min=dur_min, turns_count=bout.turns_count)
        bout_day, _, _, _, _ = resolve_awake_day_window(bout.started_at, self._cfg.rhythm)
        if bout_day == st["awake_day_key"] and bout.is_meaningful(ts):
            st["completed_bouts"] += 1
        st["last_bout_ended_at"] = ts
        st["last_bout_started_at"] = bout.started_at
        st["bout"] = {"active": False}
        st["next_active_window_at"] = 0.0
        st["updated_at"] = ts
        return st

    @staticmethod
    def _hard_bout_block(st: dict[str, Any], ts: float) -> str:
        if st["completed_bouts"] >= HARD_MAX_BOUTS_PER_DAY:
            return "no_remaining_bouts_today"
        last_ended = st["last_bout_ended_at"]
        if last_ended > 0 and ts - last_ended < HARD_MIN_BOUT_GAP_MIN * 60.0:
            return "bout_gap_cooldown"
        return ""

    def start_active_bout(
        self,
        now: float | None = None,
        *,
        source: str = "scheduled",
        month_offset: float = 0.0,
        force: bool = False,
    ) -> ActiveBoutEnvelope | None:
        """Open a bout; an explicit force bypasses cadence limits, never the monthly budget."""
        ts = now if now is not None else time.time()
        st = self._load_runtime_state(ts)
        cur = self._parse_bout(st["bout"])
        if not force and not cur.active and self._hard_bout_block(st, ts):
            return None
        plan = self.evaluate(ts, month_offset=month_offset)
        if plan.remaining_month <= 0.0:
            return None
        if cur.active:
            if ts < cur.planned_end_at:
                return cur
            if not force:
                return None
            plan = self.end_active_bout(ts, month_offset=month_offset)
            st = self._load_runtime_state(ts)
        if not force and plan.remaining_bouts_today <= 0 and plan.controllable_budget_tokens < plan.expected_bout_cost_tokens * 0.6:
            return None

        dur_min = max(HARD_MIN_BOUT_MIN, plan.effective_bout_minutes)
        bout_budget = max(
            plan.variants["active_turn"].estimated_tokens * 1.5,
            plan.per_bout_token_budget,
        )
        seq = int(st.get("bout_seq", 0)) + 1
        new_bout = ActiveBoutEnvelope(
            bout_id=seq,
            active=True,
            started_at=ts,
            planned_duration_sec=dur_min * 60.0,
            bout_token_budget=bout_budget,
            tokens_used=0.0,
            turns_count=0,
            messages_sent=0,
            last_activity_at=ts,
            source=source,
        )
        st["bout_seq"] = seq
        st["bout"] = self._serialize_bout(new_bout)
        st["next_active_window_at"] = 0.0
        st["updated_at"] = ts
        self._save_runtime_state(st)
        return new_bout

    def end_active_bout(self, now: float | None = None, *, month_offset: float = 0.0) -> RhythmPlanSnapshot:
        """结束当前活跃波次信封并立即滚动重规划今日剩余时段。"""
        ts = now if now is not None else time.time()
        st = self._load_runtime_state(ts)
        cur = self._parse_bout(st["bout"])
        if cur.active:
            self._finalize_bout_in_state(st, cur, min(ts, cur.planned_end_at))
            self._save_runtime_state(st)
        return self.replan(ts, month_offset=month_offset)

    def record_bout_turn(
        self,
        *,
        effective_tokens: float,
        sent_count: int,
        now: float | None = None,
    ) -> tuple[ActiveBoutEnvelope, bool]:
        """在活跃波次内累加单轮消耗，返回 `(更新后信封, 是否因波次时长或波次额度耗尽需自动收尾下线)`。"""
        ts = now if now is not None else time.time()
        st = self._load_runtime_state(ts)
        cur = self._parse_bout(st["bout"])
        if not cur.active:
            return cur, False
        cur.tokens_used += max(0.0, float(effective_tokens))
        cur.turns_count += 1
        cur.messages_sent += max(0, int(sent_count))
        cur.last_activity_at = ts
        exhausted = (ts >= cur.planned_end_at) or (cur.tokens_used >= cur.bout_token_budget)
        if exhausted:
            st = self._finalize_bout_in_state(st, cur, ts)
            self._save_runtime_state(st)
            return ActiveBoutEnvelope(), True
        st["bout"] = self._serialize_bout(cur)
        st["updated_at"] = ts
        self._save_runtime_state(st)
        return cur, False

    def should_ignite_active_bout(
        self,
        unreads: list[UnreadSummary],
        now: float | None = None,
        *,
        month_offset: float = 0.0,
    ) -> tuple[bool, str, UnreadSummary | None]:
        """判断当前 RESTING 心跳是否应点火开启一次计划内的 ACTIVE 波次（蓄势到点 或 群热聊提前承接）。"""
        rcfg = self._cfg.rhythm
        if not rcfg.active_cycle_enabled or not unreads:
            return False, "disabled_or_no_unread", None
        ts = now if now is not None else time.time()
        plan = self.evaluate(ts, month_offset=month_offset, persist_window=True)
        if plan.is_sleeping_window or plan.remaining_month <= 0.0:
            return False, "sleeping_or_exhausted", None
        if plan.current_bout.active:
            return False, "already_in_bout", None
        if plan.remaining_bouts_today <= 0:
            return False, "no_remaining_bouts_today", None

        blocked = self._hard_bout_block(self._load_runtime_state(ts), ts)
        if blocked:
            return False, blocked, None

        total_unread = sum(u.unread_count for u in unreads)
        top_u = unreads[0]

        # 通道 1：排期已进入 ACTIVE_ARMED 蓄势待发态，且群里有实质未读话头 -> 立即点火
        min_ignite_unread = max(1, int(rcfg.rest_min_unread or 2))
        if plan.active_armed and total_unread >= min_ignite_unread:
            return (
                True,
                f"armed_ready(波次 {plan.completed_bouts_today + 1}/{plan.planned_total_bouts_today}, {plan.effective_bout_minutes:.0f}m)",
                top_u,
            )

        # 通道 2：单群短时热聊（如 10 分钟内 >= 6 条新消息），直接提前兑换一次今日活跃波次
        hot_win_sec = max(60.0, float(rcfg.active_cycle_hot_window_min) * 60.0)
        hot_counts = self._db.count_recent_unread_in_window(ts - hot_win_sec)
        hot_thresh = max(2, int(rcfg.active_cycle_hot_unread))
        if hot_counts:
            hottest_cid, hottest_cnt = max(hot_counts.items(), key=lambda kv: kv[1])
            if hottest_cnt >= hot_thresh:
                target_u = next((u for u in unreads if u.chat_id == hottest_cid), top_u)
                return (
                    True,
                    f"hot_group({hottest_cnt}msgs/{rcfg.active_cycle_hot_window_min:.0f}m, 兑换波次 {plan.completed_bouts_today + 1}/{plan.planned_total_bouts_today})",
                    target_u,
                )

        return False, "waiting_for_window", None
