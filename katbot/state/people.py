"""[状态域 5] 人物相关印象管理器（PeopleStateManager / UserProfileManager）。

核心机制：
1. **按 user_id 持久化人物档案 + 首次见面硬编码唯一命名**：
   - 首次见到某个 QQ 号时，由程序 0-Token 硬编码分配全局唯一的固定称呼 `canonical_name`
     （优先取群名片/QQ昵称，撞名则依次尝试备用昵称或自动加 `#2/#3` 区分）；
   - 后续即使对方频繁改群名片或与他人撞名，聊天流中仍始终以 `canonical_name` 稳定识别（并附注现名）；
   - 可通过 `rename_person` 工具修改为新的全局唯一称呼/外号；
2. **群成员交流频率统计 + 个体 @ 回复意愿概率门控与负反馈稳态**：
   - 开发者（`admin_ids` / `admin_labels`）与特殊私聊用户（`special_private_ids`）永远豁免（忽略概率 `p = 0`）；
   - 普通群友接受概率：
       P_accept(u) = clip(P0 * F_rate(u) * F_spam(u) * exp(beta * affinity(u)), P_min, P_max)
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

from ..config import BotIdentityConfig, ProfilesConfig
from ..store.db import KatBotDB
from ..store.models import UserProfile
from ..utils import format_relative_time


@dataclass(slots=True)
class AtGateEvaluation:
    """单次普通群友 @ 的个体概率门控与交流频率评估结果（含全部惩罚与 ROI/精力因子拆解）。"""

    user_id: str
    exempt: bool  # True 表示开发者或特殊用户，100% 豁免（忽略概率=0）
    accept_prob: float  # 最终接受唤醒概率 [0, 1]
    ignore_prob: float  # 最终忽略概率 = 1 - accept_prob
    success_60m: int  # 近 60 分钟该用户成功 @ 醒 Bot 的次数
    attempts_15m: int  # 近 15 分钟该用户总 @ 次数（含被忽略的）
    normal_msgs_60m: int  # 近 60 分钟该用户正常发言条数
    target_per_hour: float  # 该用户当前的每小时稳态目标值 T(u)
    affinity: float  # 当前好感修正系数 [-1, 1]
    base_prob: float = 0.7  # 基础响应概率 P0
    familiarity: str = "陌生"  # 当前熟络度（陌生 / 眼熟 / 熟络 / 开发者）
    familiarity_mult: float = 1.0  # F_fam(u): 熟络度微调倍率
    rate_factor: float = 1.0  # F_rate(u): 近 60m 成功 @ 频率负反馈惩罚因子
    spam_factor: float = 1.0  # F_spam(u): 近 15m 刷 @ 惩罚因子
    affinity_mult: float = 1.0  # exp(beta * affinity): 好感度指数修正倍数
    energy_factor: float = 1.0  # F_energy: 当前全局 Token 精力缩放因子 (1.0 / 0.6 / 0.0)
    roi_factor: float = 1.0  # F_roi(u): 该用户历史心情收益/能耗性价比修正因子
    p_joy: float = 0.5  # 该用户历史触发心情增加的条件概率
    expected_cost_tokens: float = 8000.0  # 响应该用户 @ 的预期等效 Token 消耗
    roi: float = 0.5  # 相对性价比比值
    prob_mult: float = 1.0  # 外部叠加乘子（如精力死区意愿乘子 * 私聊权重系数）


class PeopleStateManager:
    """人物相关印象、唯一称呼与个体 @ 回复意愿管理器（隶属 katbot.state）。"""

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

    def _familiarity_multiplier(self, familiarity: str) -> float:
        """根据用户当前熟络度返回 @/私聊 响应概率微调倍率。"""
        fam = (familiarity or "陌生").strip()
        if fam == "熟络":
            return max(0.1, float(getattr(self._cfg, "familiarity_close_mult", 1.15)))
        if fam == "眼熟":
            return max(0.1, float(getattr(self._cfg, "familiarity_acquaintance_mult", 1.00)))
        if fam == "陌生":
            return max(0.1, float(getattr(self._cfg, "familiarity_stranger_mult", 0.85)))
        return 1.0

    def get(self, user_id: str) -> UserProfile | None:
        return self._db.get_user_profile(user_id)

    def find(self, name_or_id: str) -> UserProfile | None:
        return self._db.find_user_profile(name_or_id)

    def list_all(self, limit: int = 100) -> list[UserProfile]:
        return self._db.list_user_profiles(limit=limit)

    def _get_or_create(
        self,
        user_id: str,
        nickname: str = "",
        *,
        extra_candidates: list[str] | None = None,
        allocate_name: bool = False,
        first_seen_chat_id: str = "",
        first_seen_chat_name: str = "",
        first_seen_chat_type: str = "group",
    ) -> UserProfile:
        uid = str(user_id)
        prof = self._db.get_user_profile(uid)
        if prof is not None:
            if allocate_name and not prof.canonical_name:
                candidates = [*(extra_candidates or []), nickname, prof.last_nickname, *prof.aliases]
                prof.canonical_name = self._db.allocate_unique_canonical_name(
                    candidates,
                    uid,
                    exclude_user_id=uid,
                    first_seen_chat_name=first_seen_chat_name or prof.first_seen_chat_name,
                    first_seen_chat_type=first_seen_chat_type,
                )
            if first_seen_chat_id and not prof.first_seen_chat_id:
                prof.first_seen_chat_id = first_seen_chat_id
            if first_seen_chat_name and not prof.first_seen_chat_name:
                prof.first_seen_chat_name = first_seen_chat_name
            return prof
        fam = "开发者" if self._bot_cfg.is_admin(uid) else "陌生"
        canonical = ""
        if allocate_name:
            candidates = [*(extra_candidates or []), nickname]
            canonical = self._db.allocate_unique_canonical_name(
                candidates,
                uid,
                exclude_user_id=uid,
                first_seen_chat_name=first_seen_chat_name,
                first_seen_chat_type=first_seen_chat_type,
            )
        aliases: list[str] = []
        for cand in [canonical, nickname, *(extra_candidates or [])]:
            c = str(cand or "").strip()
            if c and c not in aliases:
                aliases.append(c)
        return UserProfile(
            user_id=uid,
            canonical_name=canonical,
            last_nickname=nickname or canonical or uid,
            aliases=aliases[-12:],
            familiarity=fam,
            affinity=0.0,
            first_seen_chat_id=first_seen_chat_id,
            first_seen_chat_name=first_seen_chat_name,
            updated_at=time.time(),
        )

    def observe_sender(
        self,
        user_id: str,
        nickname: str,
        *,
        card: str = "",
        raw_nickname: str = "",
        chat_id: str = "",
        chat_name: str = "",
        chat_type: str = "",
        is_admin: bool = False,
    ) -> UserProfile | None:
        """收到消息时 0-Token 轻量建档/刷新：
        v1.11.0 唯一称呼初始化优先使用 QQ 个人昵称（而非群名片）；
        若 QQ 昵称发生撞名，则优先在后面标注首次见到该用户的群简称或“(私聊)”。
        """
        uid = str(user_id or "")
        if not uid or uid in ("system", self._bot_cfg.self_id):
            return None
        nick = (nickname or "").strip()
        card_clean = (card or "").strip()
        raw_nick_clean = (raw_nickname or "").strip()
        cid = (chat_id or "").strip()
        ctype = (chat_type or ("private" if cid.startswith("private:") else "group")).strip()
        cname = "私聊" if ctype == "private" else (chat_name or "").strip()

        existing = self._db.get_user_profile(uid)
        # v1.11.0 候选顺序：QQ 个人昵称优先 > 通用显示名 > 群名片
        candidates = [c for c in (raw_nick_clean, nick, card_clean) if c]
        prof = self._get_or_create(
            uid,
            nick or raw_nick_clean or card_clean,
            extra_candidates=candidates,
            allocate_name=True,
            first_seen_chat_id=cid,
            first_seen_chat_name=cname,
            first_seen_chat_type=ctype,
        )

        changed = existing is None or not existing.canonical_name
        if cid and not prof.first_seen_chat_id:
            prof.first_seen_chat_id = cid
            changed = True
        if cname and not prof.first_seen_chat_name:
            prof.first_seen_chat_name = cname
            changed = True
        latest_display = nick or card_clean or raw_nick_clean
        if latest_display and latest_display != prof.last_nickname:
            prof.last_nickname = latest_display
            changed = True
        for name_cand in (prof.canonical_name, raw_nick_clean, nick, card_clean):
            if name_cand and name_cand not in prof.aliases:
                prof.aliases.append(name_cand)
                prof.aliases = prof.aliases[-12:]
                changed = True
        if is_admin and prof.familiarity != "开发者":
            prof.familiarity = "开发者"
            changed = True
        if changed:
            prof.updated_at = time.time()
            self._db.upsert_user_profile(prof)
        return prof

    def resolve_person_names_to_ids(self, refs: list[str] | str | None) -> list[str]:
        """将唯一称呼/昵称/QQ号列表解析为稳定底层 user_id 列表（去重保序）。"""
        if not refs:
            return []
        raw_list = (
            [x.strip() for x in refs.replace("，", ",").split(",") if x.strip()]
            if isinstance(refs, str)
            else [str(x).strip() for x in refs if str(x).strip()]
        )
        out: list[str] = []
        for token in raw_list:
            clean = token.lstrip("@").strip()
            if not clean:
                continue
            prof = self._db.find_user_profile(clean)
            uid = prof.user_id if prof is not None else (clean if clean.isdigit() else "")
            if uid and uid not in out:
                out.append(uid)
        return out

    def resolve_ids_to_canonical_names(self, user_ids: list[str]) -> list[str]:
        """只读映射当前称呼；无档案时显示 ID，不因展示创建档案。"""
        out: list[str] = []
        for uid in user_ids or []:
            u = str(uid or "").strip()
            if not u:
                continue
            name = self._display_name(u)
            if name and name not in out:
                out.append(name)
        return out

    def _display_name(self, user_id: str, fallback: str = "") -> str:
        prof = self._db.get_user_profile(user_id)
        if prof is not None:
            fallback = prof.canonical_name or prof.last_nickname or fallback
        return fallback or user_id

    def get_canonical_name(self, user_id: str, fallback_name: str = "") -> str:
        """获取某 QQ 号的全局唯一固定称呼；若尚未建档则立即按硬编码规则分配并落盘。"""
        uid = str(user_id or "")
        if not uid or uid in ("system", self._bot_cfg.self_id):
            return fallback_name or uid
        prof = self._db.get_user_profile(uid)
        if prof is not None and prof.canonical_name:
            return prof.canonical_name
        created = self.observe_sender(uid, fallback_name, is_admin=self._bot_cfg.is_admin(uid))
        if created is not None and created.canonical_name:
            return created.canonical_name
        return fallback_name or uid

    def format_speaker_label(
        self,
        user_id: str,
        current_name: str = "",
        *,
        show_current_alias: bool = True,
        create_profile: bool = True,
    ) -> str:
        """格式化消息发送者展示名：始终以全局唯一固定称呼为主标识，若近期改名则附注现名。"""
        uid = str(user_id or "")
        cur = (current_name or "").strip()
        if not uid or uid == "system":
            return cur or "系统动态"
        canonical = self.get_canonical_name(uid, cur) if create_profile else self._display_name(uid, cur)
        if self._bot_cfg.is_admin(uid):
            labeled = self._bot_cfg.format_sender_label(uid, canonical)
            if (
                show_current_alias
                and cur
                and cur.casefold() != canonical.casefold()
                and cur.casefold() not in labeled.casefold()
            ):
                return f"{labeled}（现名：{cur}）"
            return labeled
        if show_current_alias and cur and cur.casefold() != canonical.casefold():
            return f"{canonical}（现名：{cur}）"
        return canonical

    def rename_person(
        self,
        name_or_id: str,
        new_name: str,
    ) -> tuple[bool, str, UserProfile | None]:
        """修改某位群友的全局唯一固定称呼（强校验全局唯一）。"""
        ref = str(name_or_id or "").strip()
        if not ref:
            return False, "请指明要改称呼的群友（传当前固定称呼、群名片或 QQ 号）。", None
        prof = self._db.find_user_profile(ref)
        if prof is None:
            return False, f"没找到名为 '{ref}' 的群友档案，无法修改称呼。", None

        cleaned = KatBotDB.sanitize_canonical_name(new_name)
        if not cleaned:
            return False, "新的称呼不能为空，也不能只包含非法控制字符。", None

        if self._db.is_canonical_name_taken(cleaned, exclude_user_id=prof.user_id):
            return (
                False,
                f"称呼「{cleaned}」已经被另一位群友占用了，请换一个更能区分开的名字或外号。",
                None,
            )

        old_name = prof.canonical_name or prof.last_nickname or prof.user_id
        if prof.canonical_name == cleaned:
            return True, f"这位群友的固定称呼本来就是「{cleaned}」，无需修改。", prof

        if old_name and old_name not in prof.aliases:
            prof.aliases.append(old_name)
        if cleaned not in prof.aliases:
            prof.aliases.append(cleaned)
        prof.aliases = prof.aliases[-12:]
        prof.canonical_name = cleaned
        prof.updated_at = time.time()
        self._db.upsert_user_profile(prof)
        return (
            True,
            f"已将该群友的固定称呼从「{old_name}」改为「{cleaned}」"
            f"（原称呼已保留在曾用名中，后续聊天记录都会用「{cleaned}」标识此人）。",
            prof,
        )

    def evaluate_at_gate(
        self,
        user_id: str,
        now: float | None = None,
        *,
        energy_factor: float = 1.0,
        roi_factor: float = 1.0,
        prob_mult: float = 1.0,
        p_joy: float = 0.5,
        expected_cost_tokens: float = 8000.0,
        roi: float = 0.5,
        normal_msgs_60m: int | None = None,
        profile: UserProfile | None = None,
    ) -> AtGateEvaluation:
        """计算某用户此刻 @Bot 的接受概率与忽略概率（支持融合全局精力与预期 ROI 性价比因子）。"""
        uid = str(user_id)
        ts = now if now is not None else time.time()

        if self.is_exempt_user(uid) or not self._cfg.enabled:
            prof = profile if profile is not None else self._db.get_user_profile(uid)
            n_msgs = (
                int(normal_msgs_60m)
                if normal_msgs_60m is not None
                else self._db.count_user_normal_messages_since(uid, ts - self._WINDOW_60M)
            )
            return AtGateEvaluation(
                user_id=uid,
                exempt=True,
                accept_prob=1.0,
                ignore_prob=0.0,
                success_60m=0,
                attempts_15m=0,
                normal_msgs_60m=n_msgs,
                target_per_hour=999.0,
                affinity=prof.affinity if prof else 0.0,
                base_prob=1.0,
                familiarity=(prof.familiarity if prof else ("开发者" if self._bot_cfg.is_admin(uid) else "陌生")),
                familiarity_mult=1.0,
                rate_factor=1.0,
                spam_factor=1.0,
                affinity_mult=1.0,
                energy_factor=1.0,
                roi_factor=1.0,
                p_joy=p_joy,
                expected_cost_tokens=expected_cost_tokens,
                roi=roi,
                prob_mult=1.0,
            )

        prof = profile if profile is not None else self._get_or_create(uid)
        success_60m = sum(1 for t in prof.at_success_ts if (ts - t) <= self._WINDOW_60M)
        attempts_15m = sum(1 for t in prof.at_attempt_ts if (ts - t) <= self._WINDOW_15M)
        n_msgs = (
            int(normal_msgs_60m)
            if normal_msgs_60m is not None
            else self._db.count_user_normal_messages_since(uid, ts - self._WINDOW_60M)
        )

        bonus = min(
            self._cfg.active_talker_bonus_cap,
            self._cfg.active_talker_log_weight * math.log1p(n_msgs),
        )
        target_per_hour = max(0.5, self._cfg.target_at_success_per_hour + bonus)
        rate_factor = 1.0 / (1.0 + (success_60m / target_per_hour) ** 2)
        spam_factor = 1.0 / (1.0 + 0.5 * max(0, attempts_15m - 2))
        fam_label = (prof.familiarity or "陌生").strip()
        fam_mult = self._familiarity_multiplier(fam_label)
        affinity = max(-1.0, min(1.0, prof.affinity))
        affinity_mult = math.exp(self._cfg.affinity_weight * affinity)
        e_fac = max(0.0, float(energy_factor))
        r_fac = max(0.25, float(roi_factor))
        p_mult = max(0.0, float(prob_mult))

        if e_fac <= 0.0 or p_mult <= 0.0:
            # 电量告急（<15%）或乘子归零：直接冻结普通群友 @/私聊（0 Token 保电）
            accept_prob = 0.0
        else:
            raw_prob = (
                self._cfg.base_at_accept_prob
                * fam_mult
                * rate_factor
                * spam_factor
                * affinity_mult
                * e_fac
                * r_fac
                * p_mult
            )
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
            normal_msgs_60m=n_msgs,
            target_per_hour=round(target_per_hour, 2),
            affinity=round(affinity, 3),
            base_prob=round(self._cfg.base_at_accept_prob, 4),
            familiarity=fam_label,
            familiarity_mult=round(fam_mult, 4),
            rate_factor=round(rate_factor, 4),
            spam_factor=round(spam_factor, 4),
            affinity_mult=round(affinity_mult, 4),
            energy_factor=round(e_fac, 4),
            roi_factor=round(r_fac, 4),
            p_joy=round(p_joy, 4),
            expected_cost_tokens=round(expected_cost_tokens, 1),
            roi=round(roi, 4),
            prob_mult=round(p_mult, 4),
        )

    def roll_at_acceptance(
        self,
        user_id: str,
        *,
        now: float | None = None,
        rng_value: float | None = None,
        energy_factor: float = 1.0,
        roi_factor: float = 1.0,
        prob_mult: float = 1.0,
        p_joy: float = 0.5,
        expected_cost_tokens: float = 8000.0,
        roi: float = 0.5,
    ) -> tuple[bool, AtGateEvaluation]:
        """登记一次 @ 或普通私聊尝试并按个体概率门控决定是否接受唤醒。"""
        ts = now if now is not None else time.time()
        ev = self.evaluate_at_gate(
            user_id,
            ts,
            energy_factor=energy_factor,
            roi_factor=roi_factor,
            prob_mult=prob_mult,
            p_joy=p_joy,
            expected_cost_tokens=expected_cost_tokens,
            roi=roi,
        )
        if ev.exempt:
            return True, ev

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
        exact_id: bool = False,
    ) -> UserProfile | None:
        """更新某位群成员的个人印象、熟络度或好感修正值（单次调幅限幅防情绪剧烈抖动）。"""
        ref = str(name_or_id or "").strip()
        if not ref:
            return None
        prof = self._db.get_user_profile(ref) if exact_id else self._db.find_user_profile(ref)
        if prof is None:
            if ref.isdigit():
                prof = self._get_or_create(ref, fallback_nickname or ref, allocate_name=True)
            else:
                return None

        if impression is not None and impression.strip():
            prof.impression = impression.strip()[:120]
        if familiarity in ("陌生", "眼熟", "熟络") and not self._bot_cfg.is_admin(prof.user_id):
            prof.familiarity = familiarity
        if affinity_delta is not None and not self._bot_cfg.is_admin(prof.user_id):
            clamped_delta = max(-0.35, min(0.25, float(affinity_delta)))
            prof.affinity = round(max(-1.0, min(1.0, prof.affinity + clamped_delta)), 3)

        prof.updated_at = time.time()
        return self._db.upsert_user_profile(prof)

    def maybe_auto_promote_familiarity(
        self,
        user_id: str,
        *,
        now: float | None = None,
    ) -> str | None:
        """v1.14.0 0-Token 客观熟络度自动演进：按真实发言/互动次数平滑从「陌生 → 眼熟 → 熟络」，绝不降级。"""
        uid = str(user_id or "").strip()
        if not uid or uid in ("system", self._bot_cfg.self_id) or self._bot_cfg.is_admin(uid):
            return None
        prof = self._db.get_user_profile(uid)
        if prof is None or prof.familiarity in ("开发者", "熟络"):
            return None

        msg_cnt = self._db.count_messages_by_sender(uid)
        has_inter = bool(prof.last_interaction_at > 0 or prof.impression.strip())
        target: str | None = None
        if prof.familiarity == "陌生":
            if msg_cnt >= 8 or has_inter:
                target = "眼熟"
        if (prof.familiarity == "眼熟" or target == "眼熟") and msg_cnt >= 35 and (
            has_inter or prof.affinity >= 0.15
        ):
            target = "熟络"

        if target and target != prof.familiarity:
            prof.familiarity = target
            prof.updated_at = now if now is not None else time.time()
            self._db.upsert_user_profile(prof)
            return target
        return None

    def apply_subjective_notes(
        self,
        people_ops: Any,
        *,
        now: float | None = None,
    ) -> list[str]:
        """v1.14.0 执行主模型在退场 notes.people 中顺手写下的主观人物印象与好感微调（0 额外步数）。"""
        if not people_ops:
            return []
        items = [people_ops] if isinstance(people_ops, dict) else (
            list(people_ops) if isinstance(people_ops, list) else []
        )
        updated_names: list[str] = []
        ts = now if now is not None else time.time()
        for entry in items[:6]:
            if not isinstance(entry, dict):
                continue
            ref = str(
                entry.get("name")
                or entry.get("user")
                or entry.get("user_id")
                or entry.get("id")
                or ""
            ).lstrip("@").strip()
            if not ref:
                continue
            raw_imp = entry.get("imp") if "imp" in entry else entry.get("impression")
            imp = str(raw_imp).strip() if raw_imp is not None and str(raw_imp).strip() else None
            raw_aff = entry.get("aff") if "aff" in entry else entry.get("affinity_delta")
            aff_delta: float | None = None
            if raw_aff is not None and raw_aff != "":
                try:
                    aff_delta = float(raw_aff)
                except (TypeError, ValueError):
                    aff_delta = None
            raw_fam = entry.get("familiarity")
            fam = str(raw_fam).strip() if raw_fam else None
            if imp is None and aff_delta is None and fam is None:
                continue
            prof = self.update_impression(
                ref,
                impression=imp,
                familiarity=fam,
                affinity_delta=aff_delta,
                fallback_nickname=ref,
            )
            if prof is not None:
                self.maybe_auto_promote_familiarity(prof.user_id, now=ts)
                cname = prof.canonical_name or prof.last_nickname or prof.user_id
                if cname not in updated_names:
                    updated_names.append(cname)
        return updated_names

    def format_briefs_for_speakers(
        self,
        sender_ids: list[str],
        *,
        trigger_user_id: str | None = None,
        preview_earliest_ts: float = 0.0,
        preview_earliest_ts_by_uid: dict[str, float] | None = None,
        now: float | None = None,
    ) -> str:
        """为醒来预览 / open_chat 生成极简眼熟提示（v1.8.2：触发人增强 + 非重复最近互动锚点）。"""
        if not self._cfg.enabled or self._cfg.open_chat_brief_max_people <= 0:
            return ""
        current = now if now is not None else time.time()
        trig_uid = str(trigger_user_id or "").strip()
        ordered_ids: list[str] = []
        if trig_uid:
            ordered_ids.append(trig_uid)
        ordered_ids.extend(sender_ids)

        seen: set[str] = set()
        lines: list[str] = []
        for uid in ordered_ids:
            if not uid or uid in seen or uid in ("system", self._bot_cfg.self_id):
                continue
            seen.add(uid)
            prof = self._db.get_user_profile(uid)
            if prof is None:
                continue
            is_trig = bool(trig_uid and uid == trig_uid)
            has_last_inter = bool(prof.last_interaction_summary)
            if (
                not is_trig
                and not prof.impression
                and not has_last_inter
                and abs(prof.affinity) < 0.05
                and prof.familiarity == "陌生"
            ):
                continue
            aff_tag = ""
            if not self.is_exempt_user(uid) and abs(prof.affinity) >= 0.05:
                aff_tag = f"/好感{prof.affinity:+.2f}"
            imp_cap = 60 if is_trig else 32
            short_imp = (
                (prof.impression[:imp_cap] + "…")
                if len(prof.impression) > imp_cap
                else prof.impression
            )
            desc = short_imp or "暂无详细印象"

            # 仅当最近一次互动早于该人所在预览窗口（或超过 10 分钟）时附带，防止与眼前原话重复
            inter_part = ""
            if prof.last_interaction_summary:
                last_at = float(prof.last_interaction_at or 0.0)
                eff_earliest = (
                    preview_earliest_ts_by_uid.get(uid, preview_earliest_ts)
                    if preview_earliest_ts_by_uid is not None
                    else preview_earliest_ts
                )
                not_in_preview = (
                    eff_earliest <= 0.0
                    or last_at <= 0.0
                    or last_at < (eff_earliest - 60.0)
                    or (current - last_at) >= 600.0
                )
                if not_in_preview:
                    rel = format_relative_time(last_at, current) if last_at > 0 else "之前"
                    s_txt = prof.last_interaction_summary
                    if len(s_txt) > 36:
                        s_txt = s_txt[:35].rstrip() + "…"
                    inter_part = f" · 上次互动({rel}): {s_txt}"

            canonical = prof.canonical_name or prof.last_nickname or uid
            cur_tag = (
                f" / 现名:{prof.last_nickname}"
                if prof.last_nickname and prof.last_nickname.casefold() != canonical.casefold()
                else ""
            )
            trig_tag = " · 刚找你" if is_trig else ""
            lines.append(
                f"- {canonical}（{prof.familiarity}{cur_tag}{aff_tag}{trig_tag}）：{desc}{inter_part}"
            )
            if len(lines) >= self._cfg.open_chat_brief_max_people:
                break
        if not lines:
            return ""
        return "【眼熟的发言人】\n" + "\n".join(lines)

    def format_person_card(self, prof: UserProfile, now: float | None = None) -> str:
        """格式化单个群成员的完整个人档案卡（供 check_person 工具返回）。"""
        ev = self.evaluate_at_gate(prof.user_id, now)
        canonical = prof.canonical_name or prof.last_nickname or prof.user_id
        aliases_str = "、".join(prof.aliases) if prof.aliases else canonical
        if ev.exempt:
            at_line = "@响应策略：特别对象/开发者，必然回应（忽略概率 0%）"
        else:
            at_line = (
                f"好感修正：{prof.affinity:+.2f} | 当前 @ 响应概率约 {ev.accept_prob:.0%}（忽略概率 {ev.ignore_prob:.0%}）\n"
                f"近期互动：近15分钟 @ 了 {ev.attempts_15m} 次，近1小时成功 @ 醒 {ev.success_60m} 次（稳态目标约 {ev.target_per_hour:.1f} 次/h），正常发言 {ev.normal_msgs_60m} 条"
            )
        cur_nick = prof.last_nickname or canonical
        first_seen_line = (
            f"\n初识来源：{prof.first_seen_chat_name}"
            if prof.first_seen_chat_name
            else ""
        )
        last_inter_line = ""
        if prof.last_interaction_summary:
            rel = (
                format_relative_time(prof.last_interaction_at, now)
                if prof.last_interaction_at > 0
                else "之前"
            )
            last_inter_line = f"\n上次互动（{rel}）：{prof.last_interaction_summary}"
        return (
            f"【人物印象档案：{canonical}】\n"
            f"固定称呼（唯一识别名）：{canonical}\n"
            f"当前群名片/昵称：{cur_nick}\n"
            f"曾用昵称/外号：{aliases_str}{first_seen_line}\n"
            f"熟络度：{prof.familiarity}\n"
            f"个人印象：{prof.impression or '(暂时没什么特别印象)'}{last_inter_line}\n"
            f"{at_line}"
        )


# 向后兼容别名
UserProfileManager = PeopleStateManager
