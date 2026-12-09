"""Wake Context 编排器：严格区分稳定 System Prompt 与动态醒来快照。

核心设计：
1. System Prompt 保持静态稳定（最大化命中 LLM Prefix KV Cache），明确行为去工具化准则；
2. Wake 初始包（第一条 User Observation）轻盈注入：
   - 唤醒原因与当前时间节律；
   - 上一世交接备忘 + 自动附带的最后 5-10 句真实原文尾巴（强语感锚点）；
   - 当前计划栈 + 非紧急唤醒时的随机联想火花；
   - 极简未读红点栏 + Skill 索引（正文与历史全部由模型按需调 Tool 拉取）。
"""

from __future__ import annotations

import datetime
import time

from ..config import KatBotConfig
from ..memory.manager import MemoryManager
from ..prompts.manager import PromptManager
from ..skills.manager import SkillManager
from ..store.db import KatBotDB
from ..store.models import WakeReason, WakeSignal
from ..utils import format_clock_time, format_relative_time
from .homeostasis import HomeostasisMonitor
from .rhythm import RhythmEngine

_WEEKDAYS_CN = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


class WakeContextBuilder:
    """为每次 Agent Session 构建 System Prompt 与初始 Wake 观测包（全部走 PromptManager 渲染）。"""

    def __init__(
        self,
        cfg: KatBotConfig,
        db: KatBotDB,
        memory: MemoryManager,
        skills: SkillManager,
        rhythm: RhythmEngine,
        prompts: PromptManager,
        homeostasis: HomeostasisMonitor | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._memory = memory
        self._skills = skills
        self._rhythm = rhythm
        self._prompts = prompts
        self._homeostasis = homeostasis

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

        heartbeat_desc = (
            "休息期例行瞥一眼手机（主要判断有没有真正值得插嘴的话题决定要不要变得活跃；"
            "若只是普通闲聊，看完直接 close_session 继续潜水，不要为了说话而硬接）"
            if self._rhythm.state.value == "resting"
            else "活跃期顺手再看一眼手机（见好就收，聊完随时 close_session 休息）"
        )
        reason_map = {
            WakeReason.HEARTBEAT: heartbeat_desc,
            WakeReason.AT_BOT: "有人在群里直接 @ 了你",
            WakeReason.ADMIN_MESSAGE: "收到管理员发来的消息",
            WakeReason.SPECIAL_PRIVATE: "收到特别关注对象的私聊消息",
            WakeReason.PLAN_DUE: "自己之前定下的一个小计划到点了",
            WakeReason.CUSTOM_HOOK: "外部触发事件唤醒",
        }
        reason_desc = reason_map.get(signal.reason, signal.reason.value)
        if signal.summary:
            reason_desc += f"（{signal.summary}）"

        # 1. 上一世短期交接备忘 + 最后 5-10 句原文直接引用
        handoff = self._memory.load_handoff()
        handoff_lines: list[str] = []
        if handoff.short_term_memo:
            gap = format_relative_time(handoff.updated_at, now)
            handoff_lines.append(
                f"上一阵子（{gap}，心情：{handoff.mood}）：{handoff.short_term_memo}"
            )
        if handoff.verbatim_tail:
            chat_tag = handoff.last_focus_chat_name or handoff.last_focus_chat_id or "上次会话"
            handoff_lines.append(f"当时最后几句原话（{chat_tag}）：")
            for item in handoff.verbatim_tail:
                clock = format_clock_time(float(item.get("created_at", now)))
                handoff_lines.append(
                    f"  [{clock}] {item.get('sender', '?')}: {item.get('content', '')}"
                )
        handoff_section = (
            "【短期记忆交接】\n" + "\n".join(handoff_lines) if handoff_lines else ""
        )

        # 2. 计划栈
        plans = self._db.list_pending_plans(limit=6)
        plans_section = ""
        if plans:
            plan_lines = []
            for p in plans:
                due_tag = ""
                if p.due_at:
                    if p.due_at <= now:
                        due_tag = " [已到点]"
                    else:
                        due_tag = f" [约{int((p.due_at - now) // 60) + 1}分钟后]"
                plan_lines.append(f"- #{p.id} {p.content}{due_tag}")
            plans_section = "【脑子里记着的小计划】\n" + "\n".join(plan_lines)

        # 3. 随机联想火花（仅在非紧急心跳/计划唤醒时抽样，避免打断紧急对话）
        serendipity_section = ""
        if signal.reason in (WakeReason.HEARTBEAT, WakeReason.PLAN_DUE):
            sparks = self._memory.sample_serendipity()
            if sparks:
                spark_lines = [
                    f"- ({format_relative_time(s.created_at, now)}) {s.content}"
                    for s in sparks
                ]
                serendipity_section = (
                    "【脑海里随机飘过的零星联想（纯属走神念头，不必强行使用）】\n"
                    + "\n".join(spark_lines)
                )

        # 4. 源码扩展注入的额外状态块
        cleaned_extras = [b.strip() for b in (extra_blocks or []) if b.strip()]
        extra_blocks_section = "\n\n".join(cleaned_extras)

        # 5. 极简未读红点栏（不含消息正文，引导模型按需调用 open_chat）
        unreads = self._db.get_unread_summaries()
        if unreads:
            unread_lines = []
            for u in unreads[:12]:
                tags = []
                if u.has_at_bot:
                    tags.append("@了你!")
                if u.chat_type == "private":
                    uid = u.chat_id.split(":", 1)[-1]
                    if self._cfg.bot.is_admin(uid):
                        tags.append("开发者私聊·必回!")
                tag_str = f" [{' | '.join(tags)}]" if tags else ""
                rel = format_relative_time(u.latest_at, now)
                unread_lines.append(
                    f"- {u.chat_name} ({u.chat_id})：{u.unread_count} 条未读{tag_str} · 最新在 {rel}"
                )
            unread_section = "【QQ 消息列表红点】\n" + "\n".join(unread_lines)
        else:
            unread_section = "【QQ 消息列表红点】\n目前没有未读红点。"

        # 6. Skill 极简一行目录（渐进式披露）
        skill_index = self._skills.format_index()
        skills_section = (
            "【可按需启用的技能目录（需要时调用 load_skill）】\n" + skill_index
            if skill_index
            else ""
        )

        rhythm_line = self._rhythm.state_label()
        if self._homeostasis is not None:
            snap = self._homeostasis.evaluate(
                now, is_admin_wake=(signal.reason == WakeReason.ADMIN_MESSAGE)
            )
            rhythm_line += f" | 社交电量：{snap.state_label}"

        return self._prompts.render(
            "wake_observation",
            {
                "bot_name": self._cfg.bot.name,
                "time_str": time_str,
                "rhythm_state": rhythm_line,
                "wake_reason": reason_desc,
                "handoff_section": handoff_section,
                "plans_section": plans_section,
                "serendipity_section": serendipity_section,
                "extra_blocks_section": extra_blocks_section,
                "unread_section": unread_section,
                "skills_section": skills_section,
            },
        )
