"""预期消耗与心情收益性价比系统（ROIStateManager）。

核心思想：
对每一个交互实体（`user:<uid>` 被某人 @ 唤醒；`group:<gid>` 心跳/巡检点进某个群），
用 0 额外 LLM 成本在线统计：
1. 心情增加的条件概率 P(ΔM > 0 | x)（带 Beta 先验平滑与时间遗忘 EMA）；
2. 预期精力/Token 消耗 E[ΔE | x]（相对标准单轮等效 Token 基线 c0）；
3. 性价比 ROI(x) = (p_joy * neg_penalty) / relative_cost；
4. 探索加成（UCB 风格）：防止新群或久未逛的群被永久饿死。

闭环作用：
- 接入个体 @ 概率门控（F_roi 乘子）；
- 接入心跳唤醒预判（低精力时跳过低 ROI 水群，优先响应高 ROI 群）；
- 驱动红点栏智能排序与自然直觉标签（帮模型先点进最好玩的群）。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from ..config import EnergyConfig
from ..store.db import KatBotDB


@dataclass(slots=True)
class ROIEvaluation:
    """单个实体（用户或群聊）的预期收益与消耗评估结果。"""

    entity_key: str
    samples: float  # 有效衰减样本数 eff_n
    p_joy: float  # 心情增加的条件概率 P(ΔM > 0 | x) ∈ (0, 1)
    expected_cost_tokens: float  # 预期单轮等效 Token 消耗
    relative_cost: float  # 相对标准单轮能耗的倍数（1.0 = 标准单轮）
    roi: float  # 心情性价比 = (p_joy * neg_penalty) / relative_cost（基准约 0.50）
    exploration_bonus: float  # 久未访问/样本少的探索加成
    priority_score: float  # ROI + exploration_bonus（用于红点排序与心跳优选）
    at_roi_mult: float  # 注入个体 @ 概率门控的乘子 ∈ [0.50, 1.60]
    ema_mood_delta: float  # 近期平均心情变化
    last_seen_at: float  # 上次交互时间戳
    vibe_tag: str  # 面向模型的去公式化自然直觉标签


class ROIStateManager:
    """用户与群聊共享的预期心情/精力性价比管理器（隶属 katbot.state）。"""

    def __init__(self, db: KatBotDB, cfg: EnergyConfig) -> None:
        self._db = db
        self._cfg = cfg

    def record_outcome(
        self,
        entity_key: str,
        *,
        mood_delta: float,
        effective_tokens: float,
        weight: float = 1.0,
        now: float | None = None,
    ) -> ROIEvaluation:
        """在 Session 结束或后台巩固产出有趣记忆时，登记一次 (心情收益, 实际能耗) 样本。"""
        ts = now if now is not None else time.time()
        w = max(0.1, min(1.0, float(weight)))
        decay = max(0.5, min(0.99, self._cfg.roi_decay))
        # 对按权重缩放的更新使用温和衰减（避免辅助访问冲淡主样本）
        eff_decay = decay ** w

        old = self._db.get_roi_stat(entity_key)
        if old is None:
            eff_n = 0.0
            pos_w = 0.0
            neg_w = 0.0
            ema_mood = 0.0
            ema_cost = float(self._cfg.roi_base_cost_tokens)
        else:
            eff_n = old["eff_n"] * eff_decay
            pos_w = old["pos_weight"] * eff_decay
            neg_w = old["neg_weight"] * eff_decay
            ema_mood = old["ema_mood_delta"]
            ema_cost = old["ema_cost"]

        is_pos = 1.0 if mood_delta > 0 else (0.5 if mood_delta == 0 else 0.0)
        is_neg = 1.0 if mood_delta < 0 else 0.0
        cost = max(0.0, float(effective_tokens))

        new_eff_n = eff_n + w
        new_pos_w = pos_w + w * is_pos
        new_neg_w = neg_w + w * is_neg
        alpha = w / max(1.0, new_eff_n)
        new_ema_mood = (1.0 - alpha) * ema_mood + alpha * float(mood_delta)
        new_ema_cost = (1.0 - alpha) * ema_cost + alpha * (
            cost if cost > 0 else float(self._cfg.roi_base_cost_tokens)
        )

        self._db.upsert_roi_stat(
            {
                "entity_key": entity_key,
                "eff_n": new_eff_n,
                "pos_weight": new_pos_w,
                "neg_weight": new_neg_w,
                "ema_mood_delta": new_ema_mood,
                "ema_cost": new_ema_cost,
                "last_seen_at": ts,
                "updated_at": ts,
            }
        )
        return self.evaluate(entity_key, ts)

    def add_memory_joy_bonus(
        self,
        entity_key: str,
        *,
        mood_bonus: float = 3.0,
        now: float | None = None,
    ) -> None:
        """后台巩固产出有趣高价值记忆时，给对应实体补一笔轻量正向回报（不额外计入能耗）。"""
        ts = now if now is not None else time.time()
        old = self._db.get_roi_stat(entity_key)
        if old is None:
            self._db.upsert_roi_stat(
                {
                    "entity_key": entity_key,
                    "eff_n": 0.5,
                    "pos_weight": 0.5,
                    "neg_weight": 0.0,
                    "ema_mood_delta": mood_bonus,
                    "ema_cost": float(self._cfg.roi_base_cost_tokens),
                    "last_seen_at": ts,
                    "updated_at": ts,
                }
            )
            return
        old["eff_n"] = float(old["eff_n"]) + 0.4
        old["pos_weight"] = float(old["pos_weight"]) + 0.4
        old["ema_mood_delta"] = float(old["ema_mood_delta"]) * 0.8 + mood_bonus * 0.2
        old["updated_at"] = ts
        self._db.upsert_roi_stat(old)

    def evaluate(self, entity_key: str, now: float | None = None) -> ROIEvaluation:
        """实时评估指定实体的条件开心概率、预期能耗、ROI 性价比与探索加成。"""
        stat = self._db.get_roi_stat(entity_key)
        return self.evaluate_from_stat(entity_key, stat, now=now)

    def evaluate_from_stat(
        self,
        entity_key: str,
        stat: dict[str, float | str] | None,
        now: float | None = None,
    ) -> ROIEvaluation:
        """基于预读取的 roi_stats 记录评估指定实体（供批量视图零 N+1 查询使用）。"""
        ts = now if now is not None else time.time()
        base_cost = max(500.0, float(self._cfg.roi_base_cost_tokens))
        alpha0 = max(0.1, float(self._cfg.roi_prior_alpha))
        beta0 = max(0.1, float(self._cfg.roi_prior_beta))

        if stat is None:
            eff_n = 0.0
            pos_w = 0.0
            neg_w = 0.0
            ema_mood = 0.0
            ema_cost = base_cost
            last_seen = 0.0
        else:
            eff_n = float(stat["eff_n"])
            pos_w = float(stat["pos_weight"])
            neg_w = float(stat["neg_weight"])
            ema_mood = float(stat["ema_mood_delta"])
            ema_cost = float(stat["ema_cost"]) if float(stat["ema_cost"]) > 0 else base_cost
            last_seen = float(stat["last_seen_at"])

        p_joy = (pos_w + alpha0) / (eff_n + alpha0 + beta0)
        # 用 2 份先验样本平滑预期能耗，防止单次异常波峰主导
        expected_cost = (ema_cost * eff_n + 2.0 * base_cost) / (eff_n + 2.0)
        relative_cost = max(0.4, expected_cost / base_cost)
        neg_penalty = max(0.60, 1.0 - 0.35 * (neg_w / (eff_n + 2.0)))

        roi = (p_joy * neg_penalty) / relative_cost

        idle_hours = max(0.0, (ts - last_seen) / 3600.0) if last_seen > 0 else 6.0
        exploration = float(self._cfg.roi_exploration_weight) * math.sqrt(
            math.log1p(idle_hours) / (1.0 + eff_n)
        )
        priority_score = roi + exploration

        # 中性 ROI 基准约 0.50 -> 映射为 @ 概率门控的乘子 [0.50, 1.60]
        raw_mult = (max(0.05, roi) / 0.50) ** 0.6
        at_roi_mult = max(0.50, min(1.60, raw_mult))

        vibe_tag = ""
        if eff_n >= 1.5 and roi >= 0.68:
            vibe_tag = "平时挺有意思"
        elif eff_n >= 1.5 and (roi <= 0.30 or ema_mood <= -3.0):
            vibe_tag = "最近多是水群"
        elif last_seen > 0 and idle_hours >= 12.0:
            vibe_tag = "好久没逛了"

        return ROIEvaluation(
            entity_key=entity_key,
            samples=round(eff_n, 2),
            p_joy=round(p_joy, 4),
            expected_cost_tokens=round(expected_cost, 1),
            relative_cost=round(relative_cost, 3),
            roi=round(roi, 4),
            exploration_bonus=round(exploration, 4),
            priority_score=round(priority_score, 4),
            at_roi_mult=round(at_roi_mult, 4),
            ema_mood_delta=round(ema_mood, 2),
            last_seen_at=last_seen,
            vibe_tag=vibe_tag,
        )
