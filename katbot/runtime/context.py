"""Wake Context 编排器：严格区分稳定 System Prompt 与动态醒来快照。

核心设计：
1. System Prompt 保持静态稳定（最大化命中 LLM Prefix KV Cache），明确行为去工具化准则；
2. Wake 初始包（第一条 User Observation）统一从 `BotState.build_wake_snapshot()` 获取全部内部状态：
   - 身心状态（节律 + 社交电量）；
   - 上一次唤醒行为 + 短期记忆截断（交接备忘 + 最后 5-10 句原文尾巴）；
   - 当前计划栈 + 非紧急唤醒时的随机联想火花；
   - 极简未读红点栏 + Skill 索引（正文与历史全部由模型按需调 Tool 拉取）。
"""

from __future__ import annotations

import datetime
import time

from ..config import KatBotConfig
from ..prompts.manager import PromptManager
from ..skills.manager import SkillManager
from ..state.manager import BotState
from ..store.db import KatBotDB
from ..store.models import WakeReason, WakeSignal
from ..utils import format_relative_time

_WEEKDAYS_CN = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


class WakeContextBuilder:
    """为每次 Agent Session 构建 System Prompt 与初始 Wake 观测包（内部状态全部经由 BotState 获取）。"""

    def __init__(
        self,
        cfg: KatBotConfig,
        db: KatBotDB,
        state: BotState,
        skills: SkillManager,
        prompts: PromptManager,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._state = state
        self._skills = skills
        self._prompts = prompts

    def build_system_prompt(self) -> str:
        """从配置的提示词包渲染 System Prompt（支持 {other.md} 递归引用、{{bot_name}} 与 {{admins_section}}）。"""
        return self._prompts.render(
            "system",
            {
                "bot_name": self._cfg.bot.name,
                "persona_prompt": self._cfg.bot.persona_prompt.strip(),
                "admins_section": self._cfg.bot.format_admins_section(),
            },
        )

    def build_wake_observation(
        self,
        signal: WakeSignal,
        *,
        extra_blocks: list[str] | None = None,
    ) -> str:
        """组装本次醒来时的脑内初始状态快照，并交由 `wake_observation` 模板渲染。"""
        now = time.time()
        dt = datetime.datetime.fromtimestamp(now)
        weekday = _WEEKDAYS_CN[dt.weekday()]
        time_str = f"{dt.strftime('%Y-%m-%d %H:%M')} ({weekday})"

        # 一次性从统一状态模块采集全部状态快照，并消费待展示的开发者投喂特殊事件
        snap = self._state.build_wake_snapshot(signal, now, consume_feeds=True)

        r_val = snap.psyche.rhythm_state.value
        if r_val == "active":
            heartbeat_desc = (
                "活跃期巡检（当前处于 ACTIVE，单轮允许连续发言约 7-8 条并配合 listen_chat 持续连聊；"
                "这轮聊完可在 close_session 中选 next_mode='rest' 退出活跃期，或选 'active_soon' 歇十几秒再来一轮）"
            )
        elif r_val == "sleeping":
            heartbeat_desc = (
                "深夜休眠期迷迷糊糊瞥一眼手机（当前处于 SLEEPING，只看一眼直接潜水或极简回一句后选 next_mode='sleep'/'rest' 继续睡）"
            )
        else:
            heartbeat_desc = (
                "休息期例行瞥一眼手机（你可以只看一眼直接潜水，也可以随口回一两句后选 next_mode='rest' 保持休息不进活跃期；"
                "仅当真遇到想连续对聊的话题时，才通过 enter_active=true 或 next_mode='active'/'active_soon' 主动进入 ACTIVE）"
            )
        reason_map = {
            WakeReason.HEARTBEAT: heartbeat_desc,
            WakeReason.AT_BOT: (
                "有人发来私聊找你"
                if (signal.meta or {}).get("is_private_dm")
                else "有人在群里直接 @ 了你"
            ),
            WakeReason.ADMIN_MESSAGE: (
                "收到管理员发来的私聊消息"
                if (signal.meta or {}).get("is_private_dm")
                else "管理员在群里 @ 了你"
            ),
            WakeReason.SPECIAL_PRIVATE: (
                "收到特别关注对象的私聊消息"
                if (signal.meta or {}).get("is_private_dm", True)
                else "特别关注对象在群里 @ 了你"
            ),
            WakeReason.PLAN_DUE: "自己之前定下的一个小计划到点了",
            WakeReason.PROACTIVE_TOPIC: (
                "难得有点闲且精力心情不错，突然想主动去群里冒个泡、随口挑个有意思的话头"
                "（千万别强行尬聊、别编造虚假人类生活经历，如果点进去发现实在没啥想说的也可以直接 close_session 潜水）"
            ),
            WakeReason.ACTIVE_CYCLE: (
                "休息够了精力充沛，自然上线刷刷群水一会儿（当前已切入 ACTIVE 活跃模式，可以痛快连聊或串群逛逛；"
                "聊尽兴或群里冷场时在 close_session 选 next_mode='rest' 自然下线蓄电即可）"
            ),
            WakeReason.CUSTOM_HOOK: "外部触发事件唤醒",
        }
        reason_desc = reason_map.get(signal.reason, signal.reason.value)
        if signal.summary:
            reason_desc += f"（{signal.summary}）"

        # 开发者投喂特殊事件 + 源码扩展注入的额外状态块
        cleaned_extras: list[str] = []
        if snap.feeds_section:
            cleaned_extras.append(snap.feeds_section)
        cleaned_extras.extend(b.strip() for b in (extra_blocks or []) if b.strip())
        extra_blocks_section = "\n\n".join(cleaned_extras)

        # 极简未读红点栏（按开发者私聊 > @了你 > 预期心情/精力 ROI 排序，不含正文）
        unreads = self._db.get_unread_summaries()
        if unreads:
            ranked_unreads = self._state.rank_unreads_for_wake(unreads, now)
            unread_lines = []
            for u, roi_ev in ranked_unreads[:12]:
                tags = []
                if u.has_at_bot:
                    tags.append("@了你!")
                if u.chat_type == "private":
                    uid = u.chat_id.split(":", 1)[-1]
                    if self._cfg.bot.is_admin(uid):
                        tags.append("开发者私聊·必回!")
                    elif uid in self._cfg.bot.special_private_ids:
                        tags.append("特别私聊!")
                    else:
                        tags.append("私聊找你!")
                elif roi_ev.vibe_tag:
                    tags.append(roi_ev.vibe_tag)
                tag_str = f" [{' | '.join(tags)}]" if tags else ""
                rel = format_relative_time(u.latest_at, now)
                unread_lines.append(
                    f"- {u.chat_name} ({u.chat_id})：{u.unread_count} 条未读{tag_str} · 最新在 {rel}"
                )
            unread_section = "【QQ 消息列表红点】\n" + "\n".join(unread_lines)
        else:
            unread_section = "【QQ 消息列表红点】\n目前没有未读红点。"

        # Skill 极简一行目录（渐进式披露）
        skill_index = self._skills.format_index()
        skills_section = (
            "【可按需启用的技能目录（需要时调用 load_skill）】\n" + skill_index
            if skill_index
            else ""
        )

        return self._prompts.render(
            "wake_observation",
            {
                "bot_name": self._cfg.bot.name,
                "time_str": time_str,
                "rhythm_state": snap.rhythm_line,
                "wake_reason": reason_desc,
                "handoff_section": snap.handoff_section,
                "plans_section": snap.plans_section,
                "serendipity_section": snap.serendipity_section,
                "extra_blocks_section": extra_blocks_section,
                "unread_section": unread_section,
                "skills_section": skills_section,
            },
        )
