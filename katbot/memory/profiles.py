"""群成员个人印象档案管理器 + 个体 @ 概率忽略与负反馈稳态门控（UserProfileManager）。

核心机制：
1. **按 user_id 持久化人物档案**：记录最新昵称、历史改名/别名、1-2 句口语印象、熟络度与好感系数 `affinity ∈ [-1, 1]`；
2. **硬性概率忽略普通群友 @ + 单用户负反馈稳态**：
   - 开发者（`admin_ids` / `admin_labels`）与特殊私聊用户（`special_private_ids`）永远豁免（忽略概率 `p = 0`）；
   - 普通群友接受概率：
       P_accept(u) = clip(P0 * F_rate(u) * F_spam(u) * exp(beta * affinity(u)), P_min, P_max)
     其中：
     * P0 默认 0.50（约 50% 概率直接忽略 @，0 Token）；
     * F_rate(u) = 1 / (1 + (success_60m / T(u))^2)，将每人成功把 Bot @ 出来的频率稳态收敛到
       T(u) = T_base + min(T_bonus, gamma * ln(1 + normal_msgs_60m(u)))；
     * F_spam(u) 对 15 分钟内频繁纯刷 @ 额外衰减；
     * exp(beta * affinity) 由 Bot 对该群友的喜欢程度动态修正（觉得烦/内容没意思可主动调低）。
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

from ..config import BotIdentityConfig, ProfilesConfig
from ..store.db import KatBotDB
from ..store.models import UserProfile


@dataclass(slots=True)
class AtGateEvaluation:
    """单次普通群友 @ 的个体概率门控计算结果。"""

    user_id: str
    exempt: bool  # True 表示开发者或特殊用户，100% 豁免（忽略概率=0）
    accept_prob: float  # 最终接受唤醒概率 [0, 1]
    ignore_prob: float  # 最终忽略概率 = 1 - accept_prob
    success_60m: int  # 近 60 分钟该用户成功 @ 醒 Bot 的次数
    attempts_15m: int  # 近 15 分钟该用户总 @ 次数（含被忽略的）
    normal_msgs_60m: int  # 近 60 分钟该用户正常发言条数
    target_per_hour: float  # 该用户当前的每小时稳态目标值 T(u)
    affinity: float  # 当前好感修正系数 [-1, 1]


class UserProfileManager:
    """群成员个人印象档案与个体 @ 门控管理器。"""

    _WINDOW_60M = 3600.0
    _WINDOW_15M = 900.0

    def __init__(
        self,
        db: KatBotDB,
        profiles_cfg: ProfilesConfig,
        bot_cfg: BotIdentityConfig,
    ) -> None:
        self._db = db
        self._cfg = profiles_cfg
        self._bot_cfg = bot_cfg

    def is_exempt_user(self, user_id: str) -> bool:
        """开发者与特殊私聊用户享有 0% 忽略概率（100% 豁免）。"""
        uid = str(user_id or "")
        return self._bot_cfg.is_admin(uid) or (uid in self._bot_cfg.special_private_ids)

    def _get_or_create(self, user_id: str, nickname: str = "") -> UserProfile:
        uid = str(user_id)
        prof = self._db.get_user_profile(uid)
        if prof is not None:
            return prof
        fam = "开发者" if self._bot_cfg.is_admin(uid) else "陌生"
        return UserProfile(
            user_id=uid,
            last_nickname=nickname or uid,
            aliases=[nickname] if nickname else [],
            familiarity=fam,
            affinity=0.0,
            updated_at=time.time(),
        )

    def observe_sender(self, user_id: str, nickname: str, *, is_admin: bool = False) -> UserProfile | None:
        """收到消息时 0-Token 轻量刷新发言人最新昵称与历史别名（群友改名也能认出）。"""
        uid = str(user_id or "")
        if not uid or uid in ("system", self._bot_cfg.self_id):
            return None
        nick = (nickname or "").strip()
        prof = self._get_or_create(uid, nick)
        changed = False
        if nick and nick != prof.last_nickname:
            prof.last_nickname = nick
            changed = True
        if nick and nick not in prof.aliases:
            prof.aliases.append(nick)
            prof.aliases = prof.aliases[-12:]
            changed = True
        if is_admin and prof.familiarity != "开发者":
            prof.familiarity = "开发者"
            changed = True
        if changed or self._db.get_user_profile(uid) is None:
            prof.updated_at = time.time()
            self._db.upsert_user_profile(prof)
        return prof

    def evaluate_at_gate(self, user_id: str, now: float | None = None) -> AtGateEvaluation:
        """计算某用户此刻 @Bot 的接受概率与忽略概率（不产生副作用）。"""
        uid = str(user_id)
        ts = now if now is not None else time.time()

        if self.is_exempt_user(uid) or not self._cfg.enabled:
            prof = self._db.get_user_profile(uid)
            return AtGateEvaluation(
                user_id=uid,
                exempt=True,
                accept_prob=1.0,
                ignore_prob=0.0,
                success_60m=0,
                attempts_15m=0,
                normal_msgs_60m=0,
                target_per_hour=999.0,
                affinity=prof.affinity if prof else 0.0,
            )

        prof = self._get_or_create(uid)
        success_60m = sum(1 for t in prof.at_success_ts if (ts - t) <= self._WINDOW_60M)
        attempts_15m = sum(1 for t in prof.at_attempt_ts if (ts - t) <= self._WINDOW_15M)
        normal_msgs_60m = self._db.count_user_normal_messages_since(uid, ts - self._WINDOW_60M)

        # 1. 与该群友正常聊天频率对数相关的个体每小时稳态目标值 T(u)
        bonus = min(
            self._cfg.active_talker_bonus_cap,
            self._cfg.active_talker_log_weight * math.log1p(normal_msgs_60m),
        )
        target_per_hour = max(0.5, self._cfg.target_at_success_per_hour + bonus)

        # 2. 个体成功 @ 频率的平滑二次负反馈因子（收敛到稳态值）
        rate_factor = 1.0 / (1.0 + (success_60m / target_per_hour) ** 2)

        # 3. 15 分钟内纯刷 @ 额外衰减
        spam_factor = 1.0 / (1.0 + 0.5 * max(0, attempts_15m - 2))

        # 4. Bot 对该人的好感修正系数 exp(beta * affinity)
        affinity = max(-1.0, min(1.0, prof.affinity))
        affinity_mult = math.exp(self._cfg.affinity_weight * affinity)

        raw_prob = self._cfg.base_at_accept_prob * rate_factor * spam_factor * affinity_mult
        accept_prob = max(
            self._cfg.min_at_accept_prob,
            min(self._cfg.max_at_accept_prob, raw_prob),
        )
        return AtGateEvaluation(
            user_id=uid,
            exempt=False,
            accept_prob=round(accept_prob, 4),
            ignore_prob=round(1.0 - accept_prob, 4),
            success_60m=success_60m,
            attempts_15m=attempts_15m,
            normal_msgs_60m=normal_msgs_60m,
            target_per_hour=round(target_per_hour, 2),
            affinity=round(affinity, 3),
        )

    def roll_at_acceptance(
        self,
        user_id: str,
        *,
        now: float | None = None,
        rng_value: float | None = None,
    ) -> tuple[bool, AtGateEvaluation]:
        """登记一次 @ 尝试并按个体概率门控决定是否接受唤醒。"""
        ts = now if now is not None else time.time()
        ev = self.evaluate_at_gate(user_id, ts)
        if ev.exempt:
            return True, ev

        # 先记录本次 @ 尝试（滑动保留近 60 分钟记录）
        prof = self._get_or_create(user_id)
        prof.at_attempt_ts = [t for t in prof.at_attempt_ts if (ts - t) <= self._WINDOW_60M]
        prof.at_attempt_ts.append(ts)
        prof.at_success_ts = [t for t in prof.at_success_ts if (ts - t) <= self._WINDOW_60M]
        prof.updated_at = ts
        self._db.upsert_user_profile(prof)

        roll = rng_value if rng_value is not None else random.random()
        return (roll < ev.accept_prob), ev

    def record_at_success(self, user_id: str, now: float | None = None) -> None:
        """当一次 @ 真正成功唤醒或送达当前 Session 时登记，供后续负反馈收敛。"""
        if self.is_exempt_user(user_id):
            return
        ts = now if now is not None else time.time()
        prof = self._get_or_create(user_id)
        prof.at_success_ts = [t for t in prof.at_success_ts if (ts - t) <= self._WINDOW_60M]
        prof.at_success_ts.append(ts)
        prof.updated_at = ts
        self._db.upsert_user_profile(prof)

    def update_impression(
        self,
        name_or_id: str,
        *,
        impression: str | None = None,
        familiarity: str | None = None,
        affinity_delta: float | None = None,
        fallback_nickname: str = "",
    ) -> UserProfile | None:
        """更新某位群成员的个人印象、熟络度或好感修正值（单次调幅限幅防情绪剧烈抖动）。"""
        ref = str(name_or_id or "").strip()
        if not ref:
            return None
        prof = self._db.find_user_profile(ref)
        if prof is None:
            # 仅当传入的是纯数字 QQ 号或显式 ID 时才允许新建，避免拼错名字建脏档案
            if ref.isdigit():
                prof = self._get_or_create(ref, fallback_nickname or ref)
            else:
                return None

        if impression is not None and impression.strip():
            prof.impression = impression.strip()[:120]
        if familiarity in ("陌生", "眼熟", "熟络") and not self._bot_cfg.is_admin(prof.user_id):
            prof.familiarity = familiarity
        if affinity_delta is not None and not self._bot_cfg.is_admin(prof.user_id):
            # 单次调整限幅 [-0.35, +0.25]，避免一次情绪波动直接打满/打穿
            clamped_delta = max(-0.35, min(0.25, float(affinity_delta)))
            prof.affinity = round(max(-1.0, min(1.0, prof.affinity + clamped_delta)), 3)

        prof.updated_at = time.time()
        return self._db.upsert_user_profile(prof)

    def format_briefs_for_speakers(self, sender_ids: list[str]) -> str:
        """为 open_chat 生成极简眼熟提示（仅针对刚发言的 2-4 名已有印象/好感波动的群友）。"""
        if not self._cfg.enabled or self._cfg.open_chat_brief_max_people <= 0:
            return ""
        seen: set[str] = set()
        lines: list[str] = []
        for uid in sender_ids:
            if not uid or uid in seen or uid in ("system", self._bot_cfg.self_id):
                continue
            seen.add(uid)
            prof = self._db.get_user_profile(uid)
            if prof is None:
                continue
            if not prof.impression and abs(prof.affinity) < 0.05 and prof.familiarity == "陌生":
                continue
            aff_tag = ""
            if not self.is_exempt_user(uid) and abs(prof.affinity) >= 0.05:
                aff_tag = f"/好感{prof.affinity:+.2f}"
            short_imp = (prof.impression[:32] + "…") if len(prof.impression) > 32 else prof.impression
            desc = short_imp or "暂无详细印象"
            lines.append(f"- {prof.last_nickname}（{prof.familiarity}{aff_tag}）：{desc}")
            if len(lines) >= self._cfg.open_chat_brief_max_people:
                break
        if not lines:
            return ""
        return "【眼熟的发言人】\n" + "\n".join(lines)

    def format_person_card(self, prof: UserProfile, now: float | None = None) -> str:
        """格式化单个群成员的完整个人档案卡（供 check_person 工具返回）。"""
        ev = self.evaluate_at_gate(prof.user_id, now)
        aliases_str = "、".join(prof.aliases) if prof.aliases else prof.last_nickname
        if ev.exempt:
            at_line = "@响应策略：特别对象/开发者，必然回应（忽略概率 0%）"
        else:
            at_line = (
                f"好感修正：{prof.affinity:+.2f} | 当前 @ 响应概率约 {ev.accept_prob:.0%}（忽略概率 {ev.ignore_prob:.0%}）\n"
                f"近期互动：近15分钟 @ 了 {ev.attempts_15m} 次，近1小时成功 @ 醒 {ev.success_60m} 次（稳态目标约 {ev.target_per_hour:.1f} 次/h），正常发言 {ev.normal_msgs_60m} 条"
            )
        return (
            f"【人物印象档案：{prof.last_nickname}】\n"
            f"曾用昵称/外号：{aliases_str}\n"
            f"熟络度：{prof.familiarity}\n"
            f"个人印象：{prof.impression or '(暂时没什么特别印象)'}\n"
            f"{at_line}"
        )
