"""全量场景提示词模拟器（Prompt Scenario Preview Engine）。

设计原则：
1. **严格只读、零副作用**：预览任何场景（含 live 真实数据库快照）绝不推进已读游标、绝不消费开发者投喂/控制台通知、
   绝不修改记忆访问计数、绝不调用外部 LLM 或 Embedding API；
2. **与真实运行 100% 同源**：复用 `SessionPolicy`、`WakeContextBuilder`、`ToolBroker`、`LongTermMemoryState` 的真实拼装逻辑；
3. **支持主模型全场景 + 全部 Subagents + 内存未保存草稿 `draft_overrides` + 双包 Diff 对比**。
"""

from __future__ import annotations

import copy
import datetime
import difflib
import json
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..llm.thinking import resolve_main_thinking, resolve_subtask_thinking
from ..runtime.policy import resolve_session_policy
from ..state.psyche import MoodSnapshot, MoodTracker, PsycheSnapshot, RhythmState
from ..store.models import WakeReason, WakeSignal
from ..tools.builtin_chat import format_messages_verbatim
from ..tools.registry import ToolExecutionContext
from .catalog import estimate_tokens

if TYPE_CHECKING:
    from ..app import KatBotApp

_WEEKDAYS_CN = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

_MOOD_PRESETS: dict[str, float] = {
    "great": 88.0,
    "good": 72.0,
    "neutral": 52.0,
    "boring": 30.0,
    "low": 14.0,
}

_ENERGY_PRESETS: dict[str, dict[str, Any]] = {
    "bout_fresh": {
        "tier": "abundant",
        "energy": 0.90,
        "energy_pct": 90.0,
        "battery_pct": 90.0,
        "window_5h_pct": 90.0,
        "month_health": 1.0,
        "state_label": "刚闲下来打开手机精神正好，打算在群里多泡一会儿（约 20 分钟）",
        "allow_active": True,
        "recharging": False,
        "effective_max_messages_rest": 4,
        "effective_max_messages_active": 10,
        "effective_max_steps_rest": 8,
        "effective_max_steps_active": 18,
    },
    "bout_closing": {
        "tier": "normal",
        "energy": 0.58,
        "energy_pct": 58.0,
        "battery_pct": 58.0,
        "window_5h_pct": 58.0,
        "month_health": 1.0,
        "state_label": "这阵子已经水了挺久，接完眼巴前这几句就准备收手机歇会儿",
        "allow_active": True,
        "recharging": False,
        "effective_max_messages_rest": 4,
        "effective_max_messages_active": 8,
        "effective_max_steps_rest": 8,
        "effective_max_steps_active": 14,
    },
    "rest_patrol": {
        "tier": "abundant",
        "energy": 0.80,
        "energy_pct": 80.0,
        "battery_pct": 80.0,
        "window_5h_pct": 80.0,
        "month_health": 1.0,
        "state_label": "正在忙自己的事休息中，只是顺手划开屏幕扫一眼；除非话题特别来劲，否则随手接一句或潜水就撤",
        "allow_active": True,
        "recharging": False,
        "effective_max_messages_rest": 4,
        "effective_max_messages_active": 10,
        "effective_max_steps_rest": 8,
        "effective_max_steps_active": 18,
    },
    "budget_tight": {
        "tier": "tired",
        "energy": 0.24,
        "energy_pct": 24.0,
        "battery_pct": 24.0,
        "window_5h_pct": 24.0,
        "month_health": 0.85,
        "state_label": "今天前面聊得挺多有点累了，只在后台省着劲偶尔瞄一眼",
        "allow_active": False,
        "recharging": False,
        "effective_max_messages_rest": 2,
        "effective_max_messages_active": 4,
        "effective_max_steps_rest": 6,
        "effective_max_steps_active": 10,
    },
    # 向后兼容旧预设键名
    "abundant": {
        "tier": "abundant",
        "energy": 0.88,
        "energy_pct": 88.0,
        "battery_pct": 88.0,
        "window_5h_pct": 90.0,
        "month_health": 1.0,
        "state_label": "已经歇够了精神不错，看到有意思的热闹话头随时准备留下来多聊会儿",
        "allow_active": True,
        "recharging": False,
        "effective_max_messages_rest": 4,
        "effective_max_messages_active": 10,
        "effective_max_steps_rest": 8,
        "effective_max_steps_active": 18,
    },
    "normal": {
        "tier": "normal",
        "energy": 0.56,
        "energy_pct": 56.0,
        "battery_pct": 56.0,
        "window_5h_pct": 60.0,
        "month_health": 0.95,
        "state_label": "正在忙自己的事休息中，只是顺手划开屏幕扫一眼",
        "allow_active": True,
        "recharging": False,
        "effective_max_messages_rest": 4,
        "effective_max_messages_active": 8,
        "effective_max_steps_rest": 8,
        "effective_max_steps_active": 15,
    },
    "tired": {
        "tier": "tired",
        "energy": 0.24,
        "energy_pct": 24.0,
        "battery_pct": 24.0,
        "window_5h_pct": 25.0,
        "month_health": 0.82,
        "state_label": "今天前面聊得挺多有点累了，只在后台省着劲偶尔瞄一眼",
        "allow_active": False,
        "recharging": False,
        "effective_max_messages_rest": 2,
        "effective_max_messages_active": 4,
        "effective_max_steps_rest": 6,
        "effective_max_steps_active": 10,
    },
    "critical": {
        "tier": "critical",
        "energy": 0.0,
        "energy_pct": 0.0,
        "battery_pct": 0.0,
        "window_5h_pct": 0.0,
        "month_health": 0.0,
        "state_label": "本月额度已耗尽",
        "allow_active": False,
        "recharging": True,
        "effective_max_messages_rest": 0,
        "effective_max_messages_active": 0,
        "effective_max_steps_rest": 4,
        "effective_max_steps_active": 4,
    },
}

_RHYTHM_LABELS = {
    RhythmState.ACTIVE: "活跃期（正在专注聊天，单轮允许连续发言）",
    RhythmState.RESTING: "休息期（偶尔瞥一眼手机，回复消息也不会自动进活跃期）",
    RhythmState.SLEEPING: "深夜休眠（迷迷糊糊）",
}


def _parse_wake_reason(raw: str) -> WakeReason:
    cleaned = (raw or "heartbeat").strip().lower()
    for r in WakeReason:
        if r.value == cleaned:
            return r
    return WakeReason.HEARTBEAT


def _parse_rhythm(raw: str) -> RhythmState:
    cleaned = (raw or "resting").strip().lower()
    for st in RhythmState:
        if st.value == cleaned:
            return st
    return RhythmState.RESTING


def _build_synthetic_psyche(
    app: KatBotApp,
    *,
    rhythm_state: RhythmState,
    energy_preset: str,
    mood_preset: str,
    is_admin_wake: bool,
    now: float,
) -> PsycheSnapshot:
    live_snap = app.state.psyche.evaluate(
        now,
        is_admin_wake=is_admin_wake,
        is_active=(rhythm_state == RhythmState.ACTIVE),
    )
    e_snap = copy.copy(live_snap.energy)
    if energy_preset in _ENERGY_PRESETS:
        ep = _ENERGY_PRESETS[energy_preset]
        is_act = rhythm_state == RhythmState.ACTIVE
        eff_msgs = (
            2
            if (energy_preset == "critical" and is_admin_wake)
            else (ep["effective_max_messages_active"] if is_act else ep["effective_max_messages_rest"])
        )
        eff_steps = (
            5
            if (energy_preset == "critical" and is_admin_wake)
            else (ep["effective_max_steps_active"] if is_act else ep["effective_max_steps_rest"])
        )
        eff_plan = replace(e_snap.plan, subjective_feel=ep["state_label"]) if e_snap.plan is not None else None
        e_snap = replace(
            e_snap,
            tier=ep["tier"],
            energy=ep["energy"],
            energy_pct=ep["energy_pct"],
            battery_pct=ep["battery_pct"],
            window_5h_pct=ep["window_5h_pct"],
            month_health=ep["month_health"],
            state_label=ep["state_label"],
            allow_active=ep["allow_active"],
            recharging=ep["recharging"],
            effective_max_messages=eff_msgs,
            effective_max_steps=eff_steps,
            plan=eff_plan,
        )

    m_snap = live_snap.mood
    if mood_preset in _MOOD_PRESETS:
        score = _MOOD_PRESETS[mood_preset]
        m_snap = MoodSnapshot(
            score=score,
            label=MoodTracker.score_to_label(score),
            last_vibe=mood_preset,
            updated_at=now,
            long_ema=m_snap.long_ema,
            deadband_zone=m_snap.deadband_zone,
            pos_gain=m_snap.pos_gain,
            neg_gain=m_snap.neg_gain,
            delta_bias=m_snap.delta_bias,
        )

    r_label = _RHYTHM_LABELS[rhythm_state]
    return PsycheSnapshot(
        rhythm_state=rhythm_state,
        rhythm_label=r_label,
        energy=e_snap,
        mood=m_snap,
        energy_adaptive=live_snap.energy_adaptive,
        combined_label=(
            f"{r_label} | 精力：{e_snap.state_label} | "
            f"心情：{m_snap.score:.0f}/100（{m_snap.label}）"
        ),
    )


def _mock_main_sections(
    app: KatBotApp,
    *,
    is_private: bool,
    wake_reason: WakeReason,
    now: float,
) -> dict[str, str]:
    bot_name = app.cfg.bot.name
    dt = datetime.datetime.fromtimestamp(now)
    t1 = (dt - datetime.timedelta(minutes=3)).strftime("%H:%M")
    t2 = (dt - datetime.timedelta(minutes=2)).strftime("%H:%M")
    t3 = (dt - datetime.timedelta(minutes=1)).strftime("%H:%M")

    handoff_section = (
        "【短期记忆交接】\n"
        "上次唤醒行为（18分钟前，例行巡检醒来，发了 2 句后主动收尾，主要看了【摸鱼茶水间】）\n"
        "上一阵子备忘（18分钟前，心情：愉快）：刚在摸鱼茶水间吐槽完午饭外卖涨价，顺手给阿明贴了个笑哭。"
    )
    plans_section = (
        "【中期记忆池（2/8 条 · 54/320 字）】\n"
        "- #12 [温热·0.76 | 3h前 | 续×1] @阿明 今晚要发新买的键盘开箱图，刷到记得围观\n"
        "- #15 [微温·0.58 | 1h前] @小林 周末打算去爬山，怕下雨还在纠结"
    )
    serendipity_section = (
        "【脑海里顺带浮现的相关印象】\n"
        "- [@阿明] 记得阿明特别痴迷客制化机械键盘，但每次都说这是最后一把（约 5天前）\n"
        "- 隐约记得群里之前玩过“双人餐一人吃”的自给自足梗（约 2周前）"
    )
    extra_blocks_section = ""

    if is_private:
        unread_section = (
            "【QQ 消息列表红点】\n"
            "- 阿明 (private:10086)：2 条未读 [私聊找你!] · 最新在 1分钟前\n"
            "- 摸鱼茶水间 (group:888001)：5 条未读 [有趣] · 最新在 3分钟前 | 最新: 小林「今晚吃火锅还是烧烤」 / 老王「都要」"
        )
        preview_section = (
            "【醒来自动预览 (1/2)：阿明 (private:10086) · 最新 2 条】\n"
            f"[m1] [{t2}] 阿明: 喂 {bot_name} 在吗\n"
            f"[m2] [{t3}] 阿明: 帮我看看我刚下单那把键盘是不是又冲动消费了\n\n"
            "【醒来自动预览 (2/2)：摸鱼茶水间 (group:888001) · 最新 3 条】\n"
            f"[m3] [{t1}] 小林: 今晚吃火锅还是烧烤啊纠结死了\n"
            f"[m4] [{t2}] 老王: 小孩子才做选择\n"
            f"[m5] [{t3}] 小林: 钱包替我做了选择\n\n"
            "【眼熟的发言人】\n"
            "- 阿明（熟络/好感+0.40 · 刚找你）：话多爱折腾键盘的老熟人 · 上次互动(18分钟前): 吐槽外卖涨价\n"
            "- 小林（眼熟/好感+0.15）：每天都在纠结晚饭吃什么"
        )
    else:
        at_tag = " [提及了你]" if wake_reason in (WakeReason.AT_BOT, WakeReason.ADMIN_MESSAGE) else ""
        unread_section = (
            "【QQ 消息列表红点】\n"
            f"- 摸鱼茶水间 (group:888001)：4 条未读 {'[@了你!]' if at_tag else '[有趣]'} · 最新在 1分钟前\n"
            "- 游戏开黑群 (group:888002)：3 条未读 · 最新在 4分钟前 | 最新: 老周「今晚有人打怪猎吗」 / 阿杰「9点准时」"
        )
        preview_section = (
            "【醒来自动预览 (1/2)：摸鱼茶水间 (group:888001) · 最新 4 条】\n"
            f"[m1] [{t1}] 小林: 刚点了个双人餐准备一个人干完\n"
            f"[m2] [{t2}] 老王: 你这也太能吃了\n"
            f"[m3] [{t2}] 阿明{at_tag}: @{bot_name} 你评评理，一个人点双人餐算浪费吗\n"
            f"[m4] [{t3}] 小林: 那叫给明天的自己留早饭！\n\n"
            "【醒来自动预览 (2/2)：游戏开黑群 (group:888002) · 最新 2 条】\n"
            f"[m5] [{t1}] 老周: 今晚有人打怪猎吗，缺个输出\n"
            f"[m6] [{t3}] 阿杰: 9点准时上线\n\n"
            "【眼熟的发言人】\n"
            "- 阿明（熟络/好感+0.40）：话多爱折腾键盘的老熟人，经常拉人评理\n"
            "- 小林（眼熟/好感+0.15）：每天都在研究吃什么"
        )

    skill_index = app.skills.format_index()
    skills_section = (
        "【可按需启用的技能目录（需要时调用 load_skill）】\n" + skill_index
        if skill_index
        else ""
    )
    return {
        "handoff_section": handoff_section,
        "plans_section": plans_section,
        "serendipity_section": serendipity_section,
        "extra_blocks_section": extra_blocks_section,
        "unread_section": unread_section,
        "preview_section": preview_section,
        "skills_section": skills_section,
    }


def _live_main_sections(
    app: KatBotApp,
    *,
    signal: WakeSignal,
    psyche: PsycheSnapshot,
    policy: Any,
    pack: str,
    draft_overrides: dict[str, str] | None,
    now: float,
) -> dict[str, str]:
    """严格只读地从真实数据库采集 Wake 各个上下文区块（绝不推进游标、不消费 feeds、不调用远程 Embedding）。"""
    cb = app.context_builder
    snap = app.state.build_wake_snapshot(
        signal, now, consume_feeds=False, policy=policy
    )
    unreads = app.db.get_unread_summaries()
    ranked_unreads = app.state.rank_unreads_for_wake(unreads, now) if unreads else []

    # 使用临时只读 ToolExecutionContext，不触碰任何持久化游标
    preview_ctx = ToolExecutionContext(session_id="preview_readonly", started_at=now)
    preview_ctx.policy = policy
    preview_section, _rag_queries, present_speakers, previewed_ids = cb._build_wake_preview(
        signal=signal,
        ranked_unreads=[u for u, _ in ranked_unreads],
        now=now,
        ctx=preview_ctx,
        policy=policy,
        on_chats_selected=None,
    )

    if ranked_unreads:
        unread_lines = []
        show_tail = bool(app.cfg.horizon.wake_preview_enabled)
        for u, roi_ev in ranked_unreads[:12]:
            tags = []
            if u.has_at_bot:
                tags.append("@了你!")
            if u.chat_type == "private":
                uid = u.chat_id.split(":", 1)[-1]
                if app.cfg.bot.is_admin(uid):
                    tags.append("开发者私聊·必回!")
                elif uid in app.cfg.bot.special_private_ids:
                    tags.append("特别私聊!")
                else:
                    tags.append("私聊找你!")
            elif getattr(roi_ev, "vibe_tag", ""):
                tags.append(roi_ev.vibe_tag)
            tag_str = f" [{' | '.join(tags)}]" if tags else ""
            tail_snip = (
                cb._format_chat_tail_snippet(u.chat_id, max_msgs=2)
                if (show_tail and u.chat_id not in previewed_ids)
                else ""
            )
            from ..utils import format_relative_time

            rel = format_relative_time(u.latest_at, now)
            unread_lines.append(
                f"- {u.chat_name} ({u.chat_id})：{u.unread_count} 条未读{tag_str} · 最新在 {rel}{tail_snip}"
            )
        unread_section = "【QQ 消息列表红点】\n" + "\n".join(unread_lines)
    else:
        unread_section = "【QQ 消息列表红点】\n目前没有未读红点。"

    # 仅做 0-Embedding 人物标签直查（不发远程向量请求）
    person_items = []
    person_limit = max(0, int(app.cfg.memory.wake_person_tag_max_items or 0))
    if present_speakers and person_limit > 0:
        person_items = app.state.long_term.recall_by_persons(
            present_speakers, limit_per_person=2, total_limit=person_limit
        )
    midterm_texts = [p.content for p in snap.pending_plans]
    if person_items:
        impressions_section = app.state.long_term.format_wake_impressions_section(
            person_items, snap.serendipity_sparks, now=now, midterm_texts=midterm_texts
        )
    else:
        impressions_section = snap.serendipity_section

    if previewed_ids and snap.handoff.last_focus_chat_id in previewed_ids:
        handoff_section = app.state.short_term.format_wake_section(
            snap.handoff, snap.last_wake, now, skip_tail_chat_ids=previewed_ids
        )
    else:
        handoff_section = snap.handoff_section

    if not snap.pending_plans:
        plans_section = app.prompts.render(
            "midterm_empty",
            {
                "max_items": app.state.plans.max_items,
                "max_total_chars": app.state.plans.max_total_chars,
            },
            pack=pack,
            draft_overrides=draft_overrides,
        )
    else:
        plans_section = snap.plans_section

    skill_index = app.skills.format_index()
    skills_section = (
        "【可按需启用的技能目录（需要时调用 load_skill）】\n" + skill_index
        if skill_index
        else ""
    )
    return {
        "handoff_section": handoff_section,
        "plans_section": plans_section,
        "serendipity_section": impressions_section,
        "extra_blocks_section": snap.feeds_section or "",
        "unread_section": unread_section,
        "preview_section": preview_section,
        "skills_section": skills_section,
    }


_TURN_STAGES: tuple[str, ...] = (
    "step1",
    "multi_turn_compact",
    "multi_turn_soft_limit",
    "no_tool_reminder",
)


def _build_multi_turn_messages(
    app: KatBotApp,
    *,
    turn_stage: str,
    is_private: bool,
    pack: str,
    draft_overrides: dict[str, str] | None,
    now: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    """构造 Step 2+ 多轮运行时真实注入的 assistant / tool / user 样板消息（严格复刻 session.py）。"""
    if turn_stage == "step1":
        return [], []

    dt = datetime.datetime.fromtimestamp(now)
    t_prev = (dt - datetime.timedelta(minutes=5)).strftime("%H:%M")
    t_now = dt.strftime("%H:%M")
    chat_id = "private:10086" if is_private else "group:888001"
    chat_label = "阿明" if is_private else "摸鱼茶水间"
    extra_warnings: list[str] = []

    if turn_stage == "no_tool_reminder":
        rem_trace = app.prompts.render_with_trace(
            "no_tool_reminder", {}, pack=pack, draft_overrides=draft_overrides
        )
        extra_warnings.extend(rem_trace.get("warnings") or [])
        return (
            [
                {
                    "role": "assistant",
                    "content": "（内心OS：阿明又冲动买键盘了，感觉可以调侃他一句“上个月也说最后一把”。）",
                },
                {
                    "role": "user",
                    "content": rem_trace["rendered"],
                },
            ],
            extra_warnings,
        )

    # multi_turn_compact / multi_turn_soft_limit：严格按 session.py 滚动 Compact 定长 4 消息格式
    if is_private:
        tool_args = {"chat_id": chat_id, "action": "up", "page": 1, "memo": "阿明私聊问新键盘，先翻前几句确认买的是哪款"}
        tool_result = (
            f"=== 向上翻屏：{chat_label} ({chat_id}) · 更早 3 条 ===\n"
            f"[m7] [{t_prev}] 阿明: 刚刷到一把 75% 铝坨坨现货，带旋钮的\n"
            f"[m8] [{t_prev}] 阿明: 只要 599 感觉很值啊\n"
            f"[m9] [{t_now}] 阿明: 已下单，现在开始自我怀疑了"
        )
        compact_content = (
            "【滚动工作记忆】\n"
            "阿明私聊问新键盘，先翻前几句确认买的是哪款\n\n"
            "【近期动作账本】\n"
            f"S1: read_chat(up,{chat_id}) -> === 向上翻屏：{chat_label} ({chat_id})…"
        )
    else:
        tool_args = {"chat_id": chat_id, "action": "up", "page": 1, "memo": "摸鱼茶水间阿明拉我评理双人餐，往上翻几句看前情"}
        tool_result = (
            f"=== 向上翻屏：{chat_label} ({chat_id}) · 更早 3 条 ===\n"
            f"[m7] [{t_prev}] 小林: 外卖凑满减实在凑不齐，双人餐反而更便宜\n"
            f"[m8] [{t_prev}] 老王: 商家就喜欢你这种算账天才\n"
            f"[m9] [{t_now}] 阿明: 所以吃不完明天热一下真不算浪费？\n\n"
            "[旁路新动态]\n"
            "- [游戏开黑群] 老周 刚发了新消息：9点怪猎还差 1 人，谁来？"
        )
        compact_content = (
            "【滚动工作记忆】\n"
            "摸鱼茶水间阿明拉我评理双人餐，往上翻几句看前情\n\n"
            "【近期动作账本】\n"
            f"S1: read_chat(up,{chat_id}) -> === 向上翻屏：{chat_label} ({chat_id})…"
        )

    if turn_stage == "multi_turn_soft_limit":
        soft_trace = app.prompts.render_with_trace(
            "soft_limit_hint", {}, pack=pack, draft_overrides=draft_overrides
        )
        extra_warnings.extend(soft_trace.get("warnings") or [])
        tool_result = tool_result + "\n\n" + soft_trace["rendered"]
        compact_content = (
            "【滚动工作记忆】\n"
            f"已在{chat_label}聊了几个来回，准备再接最后一句就收尾下线\n\n"
            "【近期动作账本】\n"
            f"S1: read_chat(up,{chat_id}) -> === 向上翻屏：{chat_label}…\n"
            f"S2: send_message({chat_id},凑满减能便宜那叫精打细算) -> 已发送\n"
            f"S3: listen_chat({chat_id}) -> 收到新消息（1 条）"
        )

    call_id = "call_preview_s1"
    return (
        [
            {
                "role": "assistant",
                "content": compact_content,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "read_chat",
                            "arguments": json.dumps(tool_args, ensure_ascii=False),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": tool_result,
            },
        ],
        extra_warnings,
    )


def _preview_main_scenario(
    app: KatBotApp,
    *,
    pack: str,
    rhythm: str,
    wake_reason: str,
    is_private: bool,
    data_source: str,
    energy_tier: str,
    mood_preset: str,
    unlocked_skills: list[str],
    turn_stage: str,
    draft_overrides: dict[str, str] | None,
    now: float,
) -> dict[str, Any]:
    rhythm_state = _parse_rhythm(rhythm)
    reason_enum = _parse_wake_reason(wake_reason)
    is_admin_wake = reason_enum == WakeReason.ADMIN_MESSAGE
    stage = turn_stage if turn_stage in _TURN_STAGES else "step1"

    signal = WakeSignal(
        reason=reason_enum,
        chat_id=("private:10086" if is_private else None),
        summary="",
        meta={"is_private_dm": is_private},
    )
    psyche = _build_synthetic_psyche(
        app,
        rhythm_state=rhythm_state,
        energy_preset=energy_tier,
        mood_preset=mood_preset,
        is_admin_wake=is_admin_wake,
        now=now,
    )
    policy = resolve_session_policy(signal=signal, psyche=psyche, cfg=app.cfg)

    dt = datetime.datetime.fromtimestamp(now)
    time_str = f"{dt.strftime('%Y-%m-%d %H:%M')} ({_WEEKDAYS_CN[dt.weekday()]})"

    # 1. System Prompt（带来源溯源）
    sys_vars = app.context_builder.build_system_vars()
    sys_trace = app.prompts.render_with_trace(
        "system", sys_vars, pack=pack, draft_overrides=draft_overrides
    )

    # 2. State Block & Wake Guidance（均走真实模板渲染）
    state_block, wake_guidance, state_vars, guidance_vars = app.context_builder.render_state_and_guidance(
        time_str=time_str,
        psyche=psyche,
        policy=policy,
        pack=pack,
        draft_overrides=draft_overrides,
    )
    guidance_key = (
        "wake_active"
        if policy.mode == "active"
        else ("wake_sleeping" if policy.mode == "sleeping" else "wake_resting")
    )
    state_trace = app.prompts.render_with_trace(
        "state_psyche", state_vars, pack=pack, draft_overrides=draft_overrides
    )
    guidance_trace = app.prompts.render_with_trace(
        guidance_key, guidance_vars, pack=pack, draft_overrides=draft_overrides
    )

    # 3. Context 数据区块（live 只读快照 OR mock 示例）
    if data_source == "live":
        sections = _live_main_sections(
            app,
            signal=signal,
            psyche=psyche,
            policy=policy,
            pack=pack,
            draft_overrides=draft_overrides,
            now=now,
        )
    else:
        sections = _mock_main_sections(
            app, is_private=is_private, wake_reason=reason_enum, now=now
        )

    wake_vars: dict[str, Any] = {
        "bot_name": app.cfg.bot.name,
        "state_block": state_block,
        "time_str": time_str,
        "rhythm_state": psyche.combined_label,
        "wake_reason": policy.wake_reason_text,
        "wake_fact": policy.wake_fact,
        **sections,
        "wake_guidance": wake_guidance,
    }
    user_trace = app.prompts.render_with_trace(
        "wake_observation", wake_vars, pack=pack, draft_overrides=draft_overrides
    )

    # 4. Tools Schema（应用目标包与草稿的 tools/overrides.toml）
    sim_ctx = ToolExecutionContext(session_id="preview_tools", started_at=now)
    for sk_name in unlocked_skills or []:
        sk = app.skills.get(sk_name)
        if sk is not None:
            for tn in sk.tools:
                if app.broker.has_tool(tn):
                    sim_ctx.active_dynamic_tools.add(tn)
    tools_schema = app.broker.get_openai_tools(
        sim_ctx, pack=pack, draft_overrides=draft_overrides
    )
    tools_json = json.dumps(tools_schema, ensure_ascii=False)

    # 5. User 分区块统计
    user_section_defs = [
        ("state_block", "4. 身心状态 (state/psyche_block.md)", "state", state_block),
        ("handoff_section", "5. 短期记忆交接", "context", sections["handoff_section"]),
        ("plans_section", "5. 中期记忆池", "context", sections["plans_section"]),
        ("serendipity_section", "5. 浮现印象与随机联想", "context", sections["serendipity_section"]),
        ("extra_blocks_section", "5. 投喂与控制台动态", "context", sections["extra_blocks_section"]),
        ("unread_section", "5. QQ 未读红点栏", "context", sections["unread_section"]),
        ("preview_section", "5. 多群自动预览与发言人", "context", sections["preview_section"]),
        ("skills_section", "3. 技能目录索引", "tools", sections["skills_section"]),
        ("wake_guidance", f"2. 醒来行动参考 (harness/{guidance_key}.md)", "harness", wake_guidance),
    ]
    user_sections_out = [
        {
            "key": k,
            "label": lbl,
            "layer": ly,
            "chars": len(txt),
            "est_tokens": estimate_tokens(txt),
            "empty": not bool(txt.strip()),
            "text": txt,
        }
        for k, lbl, ly, txt in user_section_defs
    ]

    sys_chars = len(sys_trace["rendered"])
    sys_tokens = estimate_tokens(sys_trace["rendered"])
    usr_chars = len(user_trace["rendered"])
    usr_tokens = estimate_tokens(user_trace["rendered"])
    tools_chars = len(tools_json)
    tools_tokens = estimate_tokens(tools_json)

    # 汇总各层 Token 占比（System 各层 + User 各区 + Tools Schema）
    by_layer: dict[str, dict[str, int]] = {}
    for ly, vals in (sys_trace.get("by_layer") or {}).items():
        by_layer.setdefault(ly, {"chars": 0, "est_tokens": 0})
        by_layer[ly]["chars"] += int(vals["chars"])
        by_layer[ly]["est_tokens"] += int(vals["est_tokens"])
    for sec in user_sections_out:
        if sec["empty"]:
            continue
        ly = sec["layer"]
        by_layer.setdefault(ly, {"chars": 0, "est_tokens": 0})
        by_layer[ly]["chars"] += sec["chars"]
        by_layer[ly]["est_tokens"] += sec["est_tokens"]
    by_layer.setdefault("tools", {"chars": 0, "est_tokens": 0})
    by_layer["tools"]["chars"] += tools_chars
    by_layer["tools"]["est_tokens"] += tools_tokens

    extra_msgs, extra_stage_warnings = _build_multi_turn_messages(
        app,
        turn_stage=stage,
        is_private=is_private,
        pack=pack,
        draft_overrides=draft_overrides,
        now=now,
    )
    all_messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_trace["rendered"]},
        {"role": "user", "content": user_trace["rendered"]},
        *extra_msgs,
    ]
    extra_turns_json = json.dumps(extra_msgs, ensure_ascii=False) if extra_msgs else ""
    extra_turns_chars = len(extra_turns_json)
    extra_turns_tokens = estimate_tokens(extra_turns_json) if extra_msgs else 0

    warnings = list(
        dict.fromkeys(
            [
                *(sys_trace.get("warnings") or []),
                *(state_trace.get("warnings") or []),
                *(guidance_trace.get("warnings") or []),
                *(user_trace.get("warnings") or []),
                *extra_stage_warnings,
            ]
        )
    )

    main_route = app.cfg.llm.route("main")
    sim_step_index = 1 if stage == "step1" else (4 if stage == "multi_turn_soft_limit" else 2)
    sim_chat_count = 2 if not is_private else 1
    thinking_level, thinking_scene = resolve_main_thinking(
        app.cfg.thinking,
        wake_reason=reason_enum,
        is_admin_wake=is_admin_wake,
        is_active=(policy.mode == "active"),
        chat_count=sim_chat_count,
        step_index=sim_step_index,
    )
    request_payload: dict[str, Any] = {
        "model": main_route.model,
        "temperature": main_route.temperature,
        "max_tokens": main_route.max_tokens,
        "thinking_level": thinking_level,
        "thinking_scene": thinking_scene,
        "tools": tools_schema,
        "messages": all_messages,
    }
    return {
        "target": "main",
        "pack": pack,
        "pack_chain": app.prompts.get_pack_chain(pack),
        "scenario": {
            "rhythm": rhythm_state.value,
            "wake_reason": reason_enum.value,
            "is_private": is_private,
            "data_source": data_source,
            "energy_tier": energy_tier,
            "mood_preset": mood_preset,
            "unlocked_skills": list(unlocked_skills or []),
            "turn_stage": stage,
        },
        "model": {
            "role": "main",
            "model": main_route.model,
            "temperature": main_route.temperature,
            "max_tokens": main_route.max_tokens,
            "thinking_level": thinking_level,
            "thinking_scene": thinking_scene,
        },
        "policy": {
            "mode": policy.mode,
            "per_chat_max_messages": policy.per_chat_max_messages,
            "total_max_messages": policy.total_max_messages,
            "max_steps": policy.max_steps,
            "preview_max_chats": policy.preview_max_chats,
            "preview_msgs_per_chat": policy.preview_msgs_per_chat,
            "default_next_mode": policy.default_next_mode,
            "wake_fact": policy.wake_fact,
        },
        "payload_layout_note": (
            "OpenAI 兼容接口中，tools 与 messages 是同级顶层字段；服务端渲染时通常将 tools 拼入静态 system 前缀（位于首条 user 消息之前），"
            "因此 tools + system 共同组成静态 Prefix KV Cache。多轮开启滚动 Compact 时，messages 始终定长为 4 条（[system, user(wake), assistant(compact+tool_calls), tool]）。"
        ),
        "messages": all_messages,
        "tools": tools_schema,
        "request_payload": request_payload,
        "system_segments": sys_trace["segments"],
        "system_by_file": sys_trace["by_file"],
        "user_sections": user_sections_out,
        "metrics": {
            "system_chars": sys_chars,
            "system_est_tokens": sys_tokens,
            "user_chars": usr_chars,
            "user_est_tokens": usr_tokens,
            "tools_chars": tools_chars,
            "tools_est_tokens": tools_tokens,
            "extra_turns_chars": extra_turns_chars,
            "extra_turns_est_tokens": extra_turns_tokens,
            "total_chars": sys_chars + usr_chars + tools_chars + extra_turns_chars,
            "total_est_tokens": sys_tokens + usr_tokens + tools_tokens + extra_turns_tokens,
            "by_layer": by_layer,
        },
        "warnings": warnings,
    }


def _mock_subagent_user_prompt(app: KatBotApp, subagent_id: str) -> str:
    bot_name = app.cfg.bot.name
    if subagent_id == "skim_chat":
        return (
            "以下是【摸鱼茶水间】的一段历史聊天记录（共 12 条）：\n\n"
            "[14:02] 小林: 你们公司今年发月饼了吗\n"
            "[14:03] 老王: 发了个巨抽象的榴莲流心\n"
            "[14:05] 阿明: 榴莲月饼我直接炫两盒\n"
            "[14:08] 小林: 顺便问一下有人玩过最近新出的独立肉鸽吗\n"
            "[14:11] 老王: 玩了，前期上头后期有点数值崩\n"
            "[14:15] 阿明: 等周末联机试试"
        )
    if subagent_id == "sleep_consolidate":
        return (
            "【今日交接备忘汇总】\n"
            "在摸鱼茶水间吐槽了外卖涨价 | 围观阿明拆新键盘\n\n"
            "【中期记忆池】\n"
            "- #12 [温热·0.76 | 3h前] @阿明 今晚要发新买的键盘开箱图\n"
            "（说明：以上中期记忆池里的 1–3 天短期热事已在自动衰减，请勿重复提取为低质长期记忆）\n\n"
            "【今日新增长期记忆与相关旧记忆（请检查重叠合并 UPDATE 或作废过时 INVALIDATE）】\n"
            "- id=101 [今日新增] [user:10086/preference imp=0.65] @阿明 喜欢折腾客制化机械键盘\n"
            "- id=42 [已有旧记忆] [user:10086/preference imp=0.70] @阿明 经常买各种机械键盘，总说下一把退烧\n\n"
            "【今日活跃群友档案（请延续我自己的主观口吻增量融合，尊重白天已写的印象）】\n"
            "- 阿明(id=10086) [熟络 | 好感 +0.40]: 话多爱折腾键盘的老熟人\n\n"
            "【今日亲眼看过的聊天片段精选】\n"
            "=== 会话: 摸鱼茶水间 (group:888001, 类型=group) ===\n"
            "[阿明(id=10086)]: 我发誓这把铝坨坨是今年最后一把键盘\n"
            f"[我({bot_name})]: 这话你上个月也说过"
        )
    if subagent_id == "memory_extract":
        return (
            "【本轮交接备忘】\n在摸鱼茶水间跟阿明聊了新键盘。\n\n"
            "【本轮发言人已有印象档案（如更新 profile_updates.impression 请在原有印象上增量融合，勿丢失重要旧特征）】\n"
            "- 阿明(id=10086) [熟络 | 好感 +0.40]: 话多爱折腾键盘的老熟人\n\n"
            "【本轮亲眼看过的聊天片段】\n"
            "=== 会话: 摸鱼茶水间 (group:888001, 类型=group) ===\n"
            "[阿明(id=10086)]: 我最近迷上喝冰美式了，以前一点苦都不沾的\n"
            f"[我({bot_name})]: 社畜进化路线属于是"
        )
    return (
        '候选 #1: {"scope_type": "user", "scope_id": "10086", "people": ["阿明"], "category": "preference", '
        '"content": "阿明最近迷上了喝冰美式", "keywords": "阿明 冰美式 咖啡", "importance": 0.65, "confidence": 0.85, "ttl_days": null}\n'
        "匹配到的旧记忆：\n"
        "  - id=38 [user:10086/preference] 阿明以前不爱喝苦咖啡，只喝奶茶 (kw=阿明 咖啡 奶茶)"
    )


def _live_subagent_user_prompt(app: KatBotApp, subagent_id: str, now: float) -> str:
    if subagent_id == "sleep_consolidate":
        plans_txt = app.state.plans.format_wake_section(now=now)
        payload = app.state.long_term.build_sleep_consolidation_payload(
            plans_text=plans_txt, now=now
        )
        return str(payload["user_prompt"])

    if subagent_id == "skim_chat":
        chats = app.db.list_chats(include_left=False, limit=10)
        for ch in chats:
            msgs = app.db.get_latest_messages(ch.chat_id, 20)
            if msgs:
                raw_transcript = format_messages_verbatim(
                    msgs,
                    bot_cfg=app.cfg.bot,
                    state=app.state,
                    profiles=app.state.people,
                    now=now,
                )
                return f"以下是【{ch.name}】的一段历史聊天记录（共 {len(msgs)} 条）：\n\n{raw_transcript}"
        return _mock_subagent_user_prompt(app, subagent_id)

    if subagent_id == "memory_extract":
        chats = app.db.list_chats(include_left=False, limit=5)
        for ch in chats:
            msgs = app.db.get_latest_messages(ch.chat_id, 12)
            if msgs:
                lines = [f"=== 会话: {ch.name} ({ch.chat_id}, 类型={ch.chat_type}) ==="]
                for m in msgs:
                    sp = (
                        f"我({app.cfg.bot.name})"
                        if m.is_self
                        else f"{app.state.format_speaker_label(m.sender_id, m.sender_name)}(id={m.sender_id})"
                    )
                    lines.append(f"[{sp}]: {m.content}")
                ho = app.state.short_term.load_handoff()
                memo = ho.short_term_memo or "(无)"
                return f"【本轮交接备忘】\n{memo}\n\n【本轮亲眼看过的聊天片段】\n" + "\n".join(lines)
        return _mock_subagent_user_prompt(app, subagent_id)

    # memory_dedup：尝试取一条活跃长期记忆与近似 FTS 匹配项演示
    mems = app.db.list_active_memories(limit=5)
    if mems:
        sample = mems[0]
        hits = [m for m, _ in app.db.search_memories_fts(sample.content, limit=4) if m.id != sample.id][:3]
        cand_json = json.dumps(
            {
                "scope_type": sample.scope_type,
                "scope_id": sample.scope_id,
                "category": sample.category,
                "content": sample.content,
                "keywords": sample.keywords,
                "importance": sample.importance,
                "confidence": sample.confidence,
                "ttl_days": None,
            },
            ensure_ascii=False,
        )
        old_lines = (
            "\n".join(
                f"  - id={m.id} [{m.scope_type}:{m.scope_id}/{m.category}] {m.content} (kw={m.keywords})"
                for m in hits
            )
            if hits
            else "  - (无相关旧记忆，可直接 ADD)"
        )
        return f"候选 #1: {cand_json}\n匹配到的旧记忆：\n{old_lines}"
    return _mock_subagent_user_prompt(app, subagent_id)


def _preview_subagent_scenario(
    app: KatBotApp,
    *,
    subagent_id: str,
    pack: str,
    data_source: str,
    draft_overrides: dict[str, str] | None,
    now: float,
) -> dict[str, Any]:
    spec = app.subagents.get(subagent_id)
    if spec is None:
        raise ValueError(f"未知的 Subagent: {subagent_id}")

    vars_map = {
        "bot_name": app.cfg.bot.name,
        "admins_list": app.cfg.bot.format_admins_list(),
        "admins_section": app.cfg.bot.format_admins_section(),
    }
    sys_trace = app.prompts.render_with_trace(
        spec.prompt_key, vars_map, pack=pack, draft_overrides=draft_overrides
    )
    user_prompt = (
        _live_subagent_user_prompt(app, spec.id, now)
        if data_source == "live"
        else _mock_subagent_user_prompt(app, spec.id)
    )
    route = app.cfg.llm.route(spec.llm_role)
    enabled, status_note = app.subagents.is_enabled(spec, app.cfg)
    subtask_key = (
        "sleep_consolidate"
        if spec.id == "sleep_consolidate"
        else ("skim" if spec.id == "skim_chat" else "memory_consolidate")
    )
    thinking_level, thinking_scene = resolve_subtask_thinking(app.cfg.thinking, subtask_key)

    sys_chars = len(sys_trace["rendered"])
    sys_tokens = estimate_tokens(sys_trace["rendered"])
    usr_chars = len(user_prompt)
    usr_tokens = estimate_tokens(user_prompt)
    sub_messages = [
        {"role": "system", "content": sys_trace["rendered"]},
        {"role": "user", "content": user_prompt},
    ]

    return {
        "target": f"subagent:{spec.id}",
        "pack": pack,
        "pack_chain": app.prompts.get_pack_chain(pack),
        "scenario": {
            "subagent_id": spec.id,
            "data_source": data_source,
        },
        "subagent": {
            "id": spec.id,
            "name": spec.name,
            "description": spec.description,
            "prompt_key": spec.prompt_key,
            "trigger_desc": spec.trigger_desc,
            "user_payload_desc": spec.user_payload_desc,
            "output_format": spec.output_format,
            "output_schema_hint": spec.output_schema_hint,
            "enabled": enabled,
            "status_note": status_note,
        },
        "model": {
            "role": spec.llm_role,
            "model": route.model,
            "temperature": spec.default_temperature,
            "max_tokens": spec.default_max_tokens,
            "thinking_level": thinking_level,
            "thinking_scene": thinking_scene,
        },
        "payload_layout_note": "后台 Subagent 单轮无工具调用，仅发送 [system, user] 两条消息并期望直接返回结构化结果。",
        "messages": sub_messages,
        "tools": [],
        "request_payload": {
            "model": route.model,
            "temperature": spec.default_temperature,
            "max_tokens": spec.default_max_tokens,
            "thinking_level": thinking_level,
            "thinking_scene": thinking_scene,
            "messages": sub_messages,
        },
        "system_segments": sys_trace["segments"],
        "system_by_file": sys_trace["by_file"],
        "user_sections": [
            {
                "key": "subagent_user_payload",
                "label": f"Subagent 输入上下文 ({spec.name})",
                "layer": "subagents",
                "chars": usr_chars,
                "est_tokens": usr_tokens,
                "empty": not bool(user_prompt.strip()),
                "text": user_prompt,
            }
        ],
        "metrics": {
            "system_chars": sys_chars,
            "system_est_tokens": sys_tokens,
            "user_chars": usr_chars,
            "user_est_tokens": usr_tokens,
            "tools_chars": 0,
            "tools_est_tokens": 0,
            "extra_turns_chars": 0,
            "extra_turns_est_tokens": 0,
            "total_chars": sys_chars + usr_chars,
            "total_est_tokens": sys_tokens + usr_tokens,
            "by_layer": sys_trace.get("by_layer") or {},
        },
        "warnings": list(sys_trace.get("warnings") or []),
    }


def _build_unified_diff(label_a: str, text_a: str, label_b: str, text_b: str) -> str:
    diff_lines = list(
        difflib.unified_diff(
            (text_a or "").splitlines(keepends=True),
            (text_b or "").splitlines(keepends=True),
            fromfile=label_a,
            tofile=label_b,
            n=2,
        )
    )
    return "".join(diff_lines)


def build_scenario_preview(
    app: KatBotApp,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """统一场景预览入口（供 WebUI POST /api/prompt-studio/preview 与离线测试共用）。"""
    req = payload or {}
    now = time.time()
    target = str(req.get("target") or "main").strip()
    pack = str(req.get("pack") or app.cfg.prompts.pack or "Basic").strip()
    data_source = str(req.get("data_source") or "mock").strip().lower()
    if data_source not in ("live", "mock"):
        data_source = "mock"
    raw_drafts = req.get("draft_overrides")
    draft_overrides: dict[str, str] | None = (
        {str(k): str(v) for k, v in raw_drafts.items()}
        if isinstance(raw_drafts, dict) and raw_drafts
        else None
    )

    def _run_one(target_pack: str, drafts: dict[str, str] | None) -> dict[str, Any]:
        if target.startswith("subagent:"):
            sub_id = target.split(":", 1)[1].strip()
            return _preview_subagent_scenario(
                app,
                subagent_id=sub_id,
                pack=target_pack,
                data_source=data_source,
                draft_overrides=drafts,
                now=now,
            )
        rhythm = str(req.get("rhythm") or "resting")
        wake_reason = str(req.get("wake_reason") or "heartbeat")
        is_private = bool(req.get("is_private", False))
        energy_tier = str(req.get("energy_tier") or "abundant").strip().lower()
        mood_preset = str(req.get("mood_preset") or "neutral").strip().lower()
        raw_skills = req.get("unlocked_skills") or []
        unlocked = [str(s).strip() for s in raw_skills if str(s).strip()] if isinstance(raw_skills, list) else []
        turn_stage = str(req.get("turn_stage") or "step1").strip().lower()
        return _preview_main_scenario(
            app,
            pack=target_pack,
            rhythm=rhythm,
            wake_reason=wake_reason,
            is_private=is_private,
            data_source=data_source,
            energy_tier=energy_tier,
            mood_preset=mood_preset,
            unlocked_skills=unlocked,
            turn_stage=turn_stage,
            draft_overrides=drafts,
            now=now,
        )

    result = _run_one(pack, draft_overrides)
    compare_pack = str(req.get("compare_pack") or "").strip()
    if compare_pack:
        base_res = _run_one(compare_pack, None)
        sys_a = base_res["messages"][0]["content"]
        sys_b = result["messages"][0]["content"]
        usr_a = base_res["messages"][1]["content"]
        usr_b = result["messages"][1]["content"]
        result["compare"] = {
            "base_pack": compare_pack,
            "target_pack": pack,
            "system_diff": _build_unified_diff(f"{compare_pack}:system", sys_a, f"{pack}:system", sys_b),
            "user_diff": _build_unified_diff(f"{compare_pack}:user", usr_a, f"{pack}:user", usr_b),
            "token_delta": result["metrics"]["total_est_tokens"] - base_res["metrics"]["total_est_tokens"],
            "base_metrics": base_res["metrics"],
        }
    return result
