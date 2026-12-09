"""内置核心聊天、三层视野分辨率（Near/Mid/Far）、Skim Subagent 与连续专注对话工具。

核心设计亮点：
1. 相对坐标与隐式视口（Viewport）：绝不向模型暴露冰冷的数据库 msg_id；
2. 进群默认只看底部最新 5-10 条原文，避免高频大群冲垮注意力；
3. 三层视野衰减：近景高清原文 -> 中景 Skim Subagent 模糊口语印象(+缓存) -> 远景硬截断“翻不到”；
4. `listen_chat` 将“连续专注收发对话”统一为工具调用，无缝复用当前 Session 与 KV Cache；
5. `send_message` 内置发消息上限与“过时检测（Stale Check）”。
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import TYPE_CHECKING, Any

from ..bus import AsyncEventBus
from ..config import KatBotConfig
from ..llm.base import BaseLLMClient
from ..store.db import KatBotDB
from ..store.models import Message
from ..transport.base import BaseTransport
from ..utils import format_clock_time, format_relative_time, parse_relative_time_anchor
from .registry import ChatViewport, ToolBroker, ToolExecutionContext, ToolSpec

if TYPE_CHECKING:
    from ..prompts.manager import PromptManager
    from ..state.manager import BotState
    from ..state.people import PeopleStateManager

_SKIM_SUBAGENT_PROMPT = """你是一个刚快速划过一段 QQ 聊天记录的普通群友。
请用 2 到 4 句极自然、口语化的中文，描述你快速扫完这段记录后脑子里留下的模糊印象：
- 大概是谁在聊什么话题、群里气氛怎么样；
- 有没有提到什么有意思的梗、事或没聊完的话头。
严格要求：
1. 像人随口复述印象，绝不要写成“1. 2. 3.”式的会议纪要或客服总结；
2. 不要编造记录里没有出现过的内容。
"""

_FAR_HORIZON_REPLY = "太往前了，划了半天翻不到，也想不起来当时具体说过啥了。"


def _format_messages_verbatim(
    messages: list[Message],
    *,
    bot_cfg: Any | None = None,
    state: BotState | None = None,
    profiles: PeopleStateManager | None = None,
    now: float | None = None,
) -> str:
    """将消息格式化为贴近真实 QQ 屏幕阅读感的原文行（不暴露内部 ID，使用全局唯一固定称呼，并对开发者自动加注身份）。"""
    current = now if now is not None else time.time()
    lines: list[str] = []
    for m in messages:
        if m.is_self:
            speaker = "你"
        elif state is not None:
            speaker = state.format_speaker_label(m.sender_id, m.sender_name)
        elif profiles is not None:
            speaker = profiles.format_speaker_label(m.sender_id, m.sender_name)
        elif bot_cfg is not None:
            speaker = bot_cfg.format_sender_label(m.sender_id, m.sender_name)
        else:
            speaker = m.sender_name
        clock = format_clock_time(m.created_at)
        age_hint = ""
        if current - m.created_at > 3600:
            age_hint = f"/{format_relative_time(m.created_at, current)}"
        at_tag = " [提及了你]" if m.is_at_bot else ""
        lines.append(f"[{clock}{age_hint}] {speaker}{at_tag}: {m.content}")
    return "\n".join(lines)


def register_chat_tools(
    broker: ToolBroker,
    *,
    cfg: KatBotConfig,
    db: KatBotDB,
    transport: BaseTransport,
    llm: BaseLLMClient,
    bus: AsyncEventBus,
    prompts: PromptManager | None = None,
    state: BotState | None = None,
    profiles: PeopleStateManager | None = None,
) -> None:
    """向中间层注册全部聊天、视野、连聊与会话退场核心工具。"""
    people_mgr = state.people if state is not None else profiles

    def _resolve_chat_or_error(chat_ref: str) -> tuple[str | None, str | None]:
        resolved = db.resolve_chat_id(chat_ref)
        if not resolved:
            return None, f"消息列表里没找到叫 '{chat_ref}' 的群聊或私聊。"
        return resolved, None

    def _compute_effective_horizon(
        chat_id: str, ctx: ToolExecutionContext, now: float
    ) -> tuple[int, float, int, float]:
        """根据本次进群未读数与距上一次唤醒间隔，动态计算 (near_msgs, near_age, mid_msgs, mid_age)。"""
        h = cfg.horizon
        base_near_msgs = h.near_max_messages
        base_near_age = float(h.near_max_age_sec)
        base_mid_msgs = h.mid_max_messages
        base_mid_age = float(h.mid_max_age_sec)

        if h.dynamic_unread_near_ratio <= 0:
            return base_near_msgs, base_near_age, base_mid_msgs, base_mid_age

        vp = ctx.viewports.get(chat_id)
        if vp is not None:
            unread_cnt = vp.initial_unread_count
        else:
            unread_cnt = db.count_messages_after(
                chat_id, db.get_read_cursor(chat_id), exclude_self=True
            )

        since_last_wake = 0.0
        if state is not None:
            lw = state.short_term.load_last_wake()
            if lw is not None and lw.ended_at > 0:
                since_last_wake = max(0.0, now - lw.ended_at)
            else:
                ho = state.short_term.load_handoff()
                if ho.short_term_memo and ho.updated_at > 0:
                    since_last_wake = max(0.0, now - ho.updated_at)

        # 未读条数硬关联：尽量保证能高清翻完本轮全部未读 + 1 屏前情，同时受天花板约束
        near_msgs_cap = max(base_near_msgs, int(round(base_near_msgs * h.dynamic_near_max_mult)))
        unread_driven_near = int(round(unread_cnt * h.dynamic_unread_near_ratio)) + h.open_chat_latest_count + h.scroll_page_size
        eff_near_msgs = min(near_msgs_cap, max(base_near_msgs, unread_driven_near))

        # 上次唤醒间隔硬关联：睡了一觉或久未上线，允许高清翻回到上次唤醒之前 30 分钟
        near_age_cap = max(base_near_age, base_near_age * h.dynamic_near_age_max_mult)
        wake_driven_near_age = since_last_wake + 1800.0 if since_last_wake > 0 else 0.0
        eff_near_age = min(near_age_cap, max(base_near_age, wake_driven_near_age))

        # 中景上限同步联动，且保证中景永远严格宽于近景
        mid_msgs_cap = max(base_mid_msgs, int(round(base_mid_msgs * h.dynamic_mid_max_mult)))
        eff_mid_msgs = min(
            mid_msgs_cap,
            max(base_mid_msgs, eff_near_msgs + h.scroll_page_size, unread_cnt * 2 + 120),
        )
        mid_age_cap = max(base_mid_age, base_mid_age * h.dynamic_mid_max_mult)
        wake_driven_mid_age = since_last_wake * 2.0 + 3600.0 if since_last_wake > 0 else 0.0
        eff_mid_age = min(mid_age_cap, max(base_mid_age, eff_near_age, wake_driven_mid_age))

        return eff_near_msgs, eff_near_age, eff_mid_msgs, eff_mid_age

    def _maybe_elevate_active(ctx: ToolExecutionContext, requested: bool) -> str:
        """若模型显式请求 enter_active=true 且当前尚非 ACTIVE，则尝试切入活跃连聊并升级本轮配额。"""
        if not requested or ctx.session_active_mode or state is None:
            return ""
        upgraded = state.elevate_session_to_active(is_admin_wake=ctx.is_admin_wake)
        if upgraded is None:
            return "（当前 Token 精力告急，暂不允许切入 ACTIVE 连聊，请简短收尾或直接潜水）"
        ctx.session_active_mode = True
        ctx.max_messages_override = upgraded.max_messages
        ctx.max_steps_override = upgraded.max_steps
        ctx.max_duration_override = upgraded.max_duration
        return f"（已主动进入 ACTIVE 活跃连聊模式，本轮连续发言上限升级为 {upgraded.max_messages} 条）"

    async def _skim_messages_with_subagent(
        chat_id: str, chat_name: str, msgs: list[Message]
    ) -> str:
        """调用独立轻量 Skim Subagent 生成模糊印象，并按 (chat_id, start_seq, end_seq) 缓存。"""
        if not msgs:
            return "那段时间内好像没什么聊天记录。"
        start_seq, end_seq = msgs[0].seq, msgs[-1].seq
        cached = db.get_skim_cache(chat_id, start_seq, end_seq)
        if cached:
            return cached
        if state is not None and not state.allow_skim_llm():
            return "现在精力实在不太够，懒得细扫前面那一大堆记录了，等缓过来再看吧。"

        raw_transcript = _format_messages_verbatim(msgs, bot_cfg=cfg.bot, state=state, profiles=people_mgr)
        skim_system = (
            prompts.render("skim_subagent", {"bot_name": cfg.bot.name})
            if prompts is not None
            else _SKIM_SUBAGENT_PROMPT
        )
        resp = await llm.chat(
            [
                {"role": "system", "content": skim_system},
                {
                    "role": "user",
                    "content": f"以下是【{chat_name}】的一段历史聊天记录（共 {len(msgs)} 条）：\n\n{raw_transcript}",
                },
            ],
            role="skim",
            temperature=0.4,
            max_tokens=300,
        )
        impression = (resp.content or "").strip() or "扫了一眼，大概就是些日常闲聊，没留下太深印象。"
        db.set_skim_cache(chat_id, start_seq, end_seq, impression)
        return impression

    # ------------------------------------------------------------------
    # Tool 1: open_chat —— 进入群聊/私聊，默认只看底部最新 5-10 条原文
    # ------------------------------------------------------------------
    async def handle_open_chat(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        chat_ref = str(args.get("chat_id") or "").strip()
        if not chat_ref:
            return "请指明想点开哪个群聊或私聊（填 chat_id 或名字）。"
        chat_id, err = _resolve_chat_or_error(chat_ref)
        if err or not chat_id:
            return err or "未找到该会话。"

        chat_info = db.get_chat(chat_id)
        chat_name = chat_info.name if chat_info else chat_id
        chat_type = chat_info.chat_type if chat_info else ("group" if chat_id.startswith("group:") else "private")

        prev_cursor = db.get_read_cursor(chat_id)
        latest_msgs = db.get_latest_messages(chat_id, cfg.horizon.open_chat_latest_count)
        if not latest_msgs:
            ctx.focus_chat_id = chat_id
            ctx.focus_chat_type = chat_type
            return f"打开了【{chat_name}】，里面目前还没有任何消息。"

        top_seq = latest_msgs[0].seq
        bottom_seq = latest_msgs[-1].seq

        # 计算被跳过的“更早的未读消息”区间（不含刚刚展示的最新几条）
        earlier_start = 0
        earlier_end = 0
        earlier_unread_cnt = 0
        if prev_cursor < top_seq - 1:
            skipped = db.get_messages_range(
                chat_id, prev_cursor + 1, top_seq - 1, limit=500, newest=True
            )
            skipped_non_self = [m for m in skipped if not m.is_self]
            earlier_unread_cnt = len(skipped_non_self)
            if skipped:
                earlier_start = skipped[0].seq
                earlier_end = skipped[-1].seq

        total_unread_at_open = db.count_messages_after(chat_id, prev_cursor, exclude_self=True)

        # 模拟真人点进聊天窗口：红点随即清零
        db.advance_read_cursor(chat_id, bottom_seq)

        # 建立/刷新当前 Session 的屏幕视口指针，并登记“已实际看到的区间”
        ctx.viewports[chat_id] = ChatViewport(
            chat_id=chat_id,
            chat_type=chat_type,
            top_seq=top_seq,
            bottom_seq=bottom_seq,
            earlier_unread_start_seq=earlier_start,
            earlier_unread_end_seq=earlier_end,
            initial_unread_count=total_unread_at_open,
        )
        ctx.record_observed(chat_id, chat_type, top_seq, bottom_seq, mode="verbatim")
        ctx.focus_chat_id = chat_id
        ctx.focus_chat_type = chat_type
        if chat_id not in ctx.visited_chat_ids:
            ctx.visited_chat_ids.append(chat_id)
        if state is not None and chat_type == "group":
            state.record_chat_visit(chat_id)

        header = f"【{chat_name} ({chat_id})】"
        if earlier_unread_cnt > 0:
            header += (
                f"\n(上面还有约 {earlier_unread_cnt} 条更早的未读消息未展开。"
                "若好奇前情，可用 scroll_up 往上翻一屏，或用 skim_chat 扫一眼大概印象)"
            )
        body = _format_messages_verbatim(latest_msgs, bot_cfg=cfg.bot, state=state, profiles=people_mgr)
        briefs = ""
        if people_mgr is not None:
            speaker_ids = [m.sender_id for m in reversed(latest_msgs) if not m.is_self]
            brief_txt = people_mgr.format_briefs_for_speakers(speaker_ids)
            if brief_txt:
                briefs = f"\n\n{brief_txt}"
        return f"{header}\n最新 {len(latest_msgs)} 条消息：\n{body}{briefs}"

    # ------------------------------------------------------------------
    # Tool 2: scroll_up —— 相对当前视口向上翻屏（近景原文 / 中景提示速览 / 远景翻不到）
    # ------------------------------------------------------------------
    async def handle_scroll_up(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        chat_ref = str(args.get("chat_id") or ctx.focus_chat_id or "").strip()
        if not chat_ref:
            return "请先用 open_chat 打开一个会话再往上翻。"
        chat_id, err = _resolve_chat_or_error(chat_ref)
        if err or not chat_id:
            return err or "未找到该会话。"

        vp = ctx.viewports.get(chat_id)
        if vp is None:
            return f"你还没打开【{chat_id}】，请先调用 open_chat。"

        steps = max(1, min(5, int(args.get("steps") or 1)))
        fetch_count = steps * cfg.horizon.scroll_page_size
        older = db.get_messages_before(chat_id, vp.top_seq, fetch_count)
        if not older:
            return "已经滑到最顶上了，没有更早的消息了。"

        now = time.time()
        eff_near_msgs, eff_near_age, eff_mid_msgs, eff_mid_age = _compute_effective_horizon(
            chat_id, ctx, now
        )
        oldest_candidate = older[0]
        distance_from_latest = db.count_messages_after(chat_id, oldest_candidate.seq)
        age_sec = now - oldest_candidate.created_at

        # 远景界：直接截断，模拟真人翻不到/想不起来
        if distance_from_latest > eff_mid_msgs or age_sec > eff_mid_age:
            return _FAR_HORIZON_REPLY

        # 中景层：不把超长原文直接塞进主大脑，引导使用 Skim Subagent 速览
        if distance_from_latest > eff_near_msgs or age_sec > eff_near_age:
            return (
                f"再往上翻大概是 {format_relative_time(oldest_candidate.created_at, now)} 左右的记录，"
                "消息太长懒得逐条看。如果真想知道那会儿聊了啥，请调用 skim_chat 扫一眼大概印象。"
            )

        # 近景层：返回清晰原文，向上推进视口指针
        vp.top_seq = older[0].seq
        ctx.record_observed(chat_id, vp.chat_type, older[0].seq, older[-1].seq, mode="verbatim")
        return f"往上翻了一屏（{len(older)} 条更早消息）：\n{_format_messages_verbatim(older, bot_cfg=cfg.bot, state=state, profiles=people_mgr, now=now)}"

    # ------------------------------------------------------------------
    # Tool 3: skim_chat —— Skim Subagent 模糊速览（积压未读 或 相对时间锚点）
    # ------------------------------------------------------------------
    async def handle_skim_chat(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        chat_ref = str(args.get("chat_id") or ctx.focus_chat_id or "").strip()
        if not chat_ref:
            return "请指明要速览哪个会话。"
        chat_id, err = _resolve_chat_or_error(chat_ref)
        if err or not chat_id:
            return err or "未找到该会话。"

        chat_info = db.get_chat(chat_id)
        chat_name = chat_info.name if chat_info else chat_id
        chat_type = chat_info.chat_type if chat_info else "group"
        target = str(args.get("target") or "earlier_unread").strip()
        now = time.time()
        _near_m, _near_a, eff_mid_msgs, eff_mid_age = _compute_effective_horizon(
            chat_id, ctx, now
        )

        msgs: list[Message] = []
        if target in ("earlier_unread", "unread", "前面未读", "更早未读"):
            vp = ctx.viewports.get(chat_id)
            if vp is None:
                return f"请先调用 open_chat 打开【{chat_name}】，再决定要不要速览前面未读。"
            if vp.earlier_unread_start_seq <= 0 or vp.earlier_unread_end_seq < vp.earlier_unread_start_seq:
                return "前面已经没有跳过的积压未读消息了。"
            msgs = db.get_messages_range(
                chat_id, vp.earlier_unread_start_seq, vp.earlier_unread_end_seq, limit=200, newest=True
            )
            # 裁剪掉超出远景界的部分，只保留中景以内
            msgs = [m for m in msgs if (now - m.created_at) <= eff_mid_age]
            if not msgs:
                return _FAR_HORIZON_REPLY
            # 清空待速览标记，避免重复提示
            vp.earlier_unread_start_seq = 0
            vp.earlier_unread_end_seq = 0
        else:
            anchor_ts = parse_relative_time_anchor(target, now)
            if anchor_ts is None:
                return f"不太理解时间描述 '{target}'，可以试试比如 '30分钟前'、'2小时前'、'昨晚' 或 'earlier_unread'。"
            if (now - anchor_ts) > eff_mid_age:
                return _FAR_HORIZON_REPLY
            msgs = db.get_messages_around_time(chat_id, anchor_ts, window_sec=2400.0, limit=50)
            if not msgs:
                return f"翻了下【{chat_name}】大约 {target} 那会儿，好像没什么动静。"
            distance = db.count_messages_after(chat_id, msgs[0].seq)
            if distance > eff_mid_msgs:
                return _FAR_HORIZON_REPLY

        impression = await _skim_messages_with_subagent(chat_id, chat_name, msgs)
        ctx.record_observed(chat_id, chat_type, msgs[0].seq, msgs[-1].seq, mode="skim")
        span_time = format_relative_time(msgs[0].created_at, now)
        return f"【快速扫过 {chat_name} ({span_time} 附近，约 {len(msgs)} 条) 的大概印象】\n{impression}"

    # ------------------------------------------------------------------
    # Tool 4: glance_keyword —— 仅在近/中景边界内搜索最近提及
    # ------------------------------------------------------------------
    async def handle_glance_keyword(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        chat_ref = str(args.get("chat_id") or ctx.focus_chat_id or "").strip()
        keyword = str(args.get("keyword") or "").strip()
        if not chat_ref or not keyword:
            return "需要提供 chat_id 和要找的关键词。"
        chat_id, err = _resolve_chat_or_error(chat_ref)
        if err or not chat_id:
            return err or "未找到该会话。"

        now = time.time()
        _near_m, _near_a, eff_mid_msgs, eff_mid_age = _compute_effective_horizon(
            chat_id, ctx, now
        )
        min_ts = now - eff_mid_age
        min_seq = db.get_seq_offset_from_latest(chat_id, eff_mid_msgs)
        hits = db.search_recent_messages(chat_id, keyword, min_seq=min_seq, min_ts=min_ts, limit=8)
        if not hits:
            return f"最近这阵子的聊天里没翻到关于 '{keyword}' 的消息，更早的也翻不到了。"
        return f"在最近聊天里扫到几条带 '{keyword}' 的片段：\n{_format_messages_verbatim(hits, bot_cfg=cfg.bot, state=state, profiles=people_mgr, now=now)}"

    # ------------------------------------------------------------------
    # Tool 5: send_message —— 发消息动作（内含发信上限与过时检测护栏）
    # ------------------------------------------------------------------
    async def handle_send_message(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        chat_ref = str(args.get("chat_id") or ctx.focus_chat_id or "").strip()
        text = str(args.get("text") or "").strip()
        if not chat_ref or not text:
            return "发消息需要指定 chat_id 和非空文本 text。"
        chat_id, err = _resolve_chat_or_error(chat_ref)
        if err or not chat_id:
            return err or "未找到该会话。"

        elevated_note = _maybe_elevate_active(ctx, bool(args.get("enter_active", False)))

        max_msgs = (
            ctx.max_messages_override
            if ctx.max_messages_override is not None
            else (
                cfg.session.active_max_messages_sent
                if ctx.session_active_mode
                else cfg.session.max_messages_sent
            )
        )
        if max_msgs <= 0:
            return "最近说话太密、社交电量已耗尽，本轮进入静默冷却，请直接调用 close_session 潜水。"
        if ctx.messages_sent_count >= max_msgs:
            if ctx.session_active_mode:
                return (
                    f"本轮活跃连聊已发满 {max_msgs} 条消息配额，请调用 close_session 收尾"
                    "（可设 next_mode='rest' 退出活跃期，或设 next_mode='active_soon' 歇十几秒再来一轮）。"
                )
            return (
                f"非活跃态本轮已发满 {max_msgs} 条消息配额。若打算收手请调用 close_session(next_mode='rest')；"
                "若真想进入活跃连聊多说几句，可在 send_message 或 listen_chat 时带 enter_active=true。"
            )

        chat_info_pre = db.get_chat(chat_id)
        if chat_info_pre is not None and chat_info_pre.status == "left":
            return f"你已经不在群【{chat_info_pre.name}】里了，没法发消息。"

        # 过时检查（Stale Check）：防止深度思考期间群聊刷屏导致答非所问
        vp = ctx.viewports.get(chat_id)
        force = bool(args.get("force", False))
        if vp is not None and not force:
            new_cnt = db.count_messages_after(chat_id, vp.bottom_seq, exclude_self=True)
            if new_cnt >= cfg.session.stale_check_threshold:
                latest_fresh = db.get_latest_messages(chat_id, 6)
                vp.bottom_seq = latest_fresh[-1].seq
                db.advance_read_cursor(chat_id, vp.bottom_seq)
                ctx.record_observed(
                    chat_id, vp.chat_type, latest_fresh[0].seq, latest_fresh[-1].seq, mode="verbatim"
                )
                return (
                    f"刚刚想发消息前，群里又突然刷了 {new_cnt} 条新消息，话题可能变了。"
                    f"先看看最新几句再决定要不要发（若确定仍要发可带 force=true）：\n"
                    f"{_format_messages_verbatim(latest_fresh, bot_cfg=cfg.bot, state=state, profiles=people_mgr)}"
                )

        # 连发多条短句时模拟真人打字停顿
        if ctx.last_send_ts > 0 and cfg.transport.send_interval_max_sec > 0:
            elapsed = time.time() - ctx.last_send_ts
            target_gap = random.uniform(
                cfg.transport.send_interval_min_sec, cfg.transport.send_interval_max_sec
            )
            if elapsed < target_gap:
                await asyncio.sleep(target_gap - elapsed)

        reply_pid: str | None = None
        if args.get("reply_to_latest"):
            recent = db.get_latest_messages(chat_id, 5)
            non_self = [m for m in recent if not m.is_self and m.platform_msg_id]
            if non_self:
                reply_pid = non_self[-1].platform_msg_id

        platform_msg_id = await transport.send_message(
            chat_id, text, reply_platform_msg_id=reply_pid
        )
        chat_info = db.get_chat(chat_id)
        chat_type = chat_info.chat_type if chat_info else ("group" if chat_id.startswith("group:") else "private")
        chat_name = chat_info.name if chat_info else chat_id

        out_msg = Message(
            chat_id=chat_id,
            chat_type=chat_type,
            sender_id=cfg.bot.self_id,
            sender_name=cfg.bot.name,
            content=text,
            platform_msg_id=platform_msg_id,
            is_self=True,
            created_at=time.time(),
        )
        db.append_message(out_msg, chat_name=chat_name)

        ctx.messages_sent_count += 1
        ctx.last_send_ts = out_msg.created_at
        ctx.sent_messages.append(out_msg)
        ctx.focus_chat_id = chat_id
        ctx.focus_chat_type = chat_type
        if vp is not None:
            vp.bottom_seq = max(vp.bottom_seq, out_msg.seq)
        ctx.record_observed(chat_id, chat_type, out_msg.seq, out_msg.seq, mode="verbatim")

        if ctx.session_active_mode:
            tail_hint = "可继续 listen_chat 连聊，或聊完调用 close_session（可选 rest 退出活跃 / active_soon 歇十几秒再来一轮）。"
        else:
            tail_hint = "当前为非活跃态（发消息不会自动进入 ACTIVE）；若回完这句就撤，可直接 close_session(next_mode='rest')。"
        return (
            f"已发送给【{chat_name}】（本轮已发 {ctx.messages_sent_count}/{max_msgs} 条）。"
            f"{elevated_note}{tail_hint}"
        )

    # ------------------------------------------------------------------
    # Tool 6: react_or_poke —— 轻量非文字互动（贴表情 / 戳一戳）
    # ------------------------------------------------------------------
    async def handle_react_or_poke(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        chat_ref = str(args.get("chat_id") or ctx.focus_chat_id or "").strip()
        action = str(args.get("action") or "poke").strip().lower()
        if not chat_ref:
            return "请指定 chat_id。"
        chat_id, err = _resolve_chat_or_error(chat_ref)
        if err or not chat_id:
            return err or "未找到该会话。"

        recent = [m for m in db.get_latest_messages(chat_id, 10) if not m.is_self]
        if not recent:
            return "最近没人发言，暂时没对象可以互动。"

        if action == "react":
            emoji_id = str(args.get("emoji_id") or "128077")
            target = recent[-1]
            ok = await transport.react_emoji(target.platform_msg_id, emoji_id)
            return "已经给最新那条消息贴了个表情。" if ok else "贴表情没成功，可能当前平台不支持。"

        target_name = str(args.get("target_name") or "").strip()
        target_msg = recent[-1]
        if target_name:
            for m in reversed(recent):
                canonical = (
                    people_mgr.get_canonical_name(m.sender_id, m.sender_name)
                    if people_mgr is not None
                    else m.sender_name
                )
                if target_name in m.sender_name or target_name in canonical:
                    target_msg = m
                    break
        ok = await transport.send_poke(chat_id, target_msg.sender_id)
        target_label = (
            people_mgr.get_canonical_name(target_msg.sender_id, target_msg.sender_name)
            if people_mgr is not None
            else target_msg.sender_name
        )
        return (
            f"已经轻轻戳了一下 {target_label}。"
            if ok
            else "戳一戳没成功，可能当前环境不支持。"
        )

    # ------------------------------------------------------------------
    # Tool 7: listen_chat —— 进入连续专注对话（在同一 Session 内挂起等对方回复）
    # ------------------------------------------------------------------
    async def handle_listen_chat(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        chat_ref = str(args.get("chat_id") or ctx.focus_chat_id or "").strip()
        if not chat_ref:
            return "请指定要继续盯着聊的 chat_id。"
        chat_id, err = _resolve_chat_or_error(chat_ref)
        if err or not chat_id:
            return err or "未找到该会话。"

        elevated_note = _maybe_elevate_active(ctx, bool(args.get("enter_active", False)))
        raw_wait = float(args.get("max_wait_sec") or cfg.session.default_listen_wait_sec)
        wait_sec = max(3.0, min(cfg.session.max_listen_wait_sec, raw_wait))

        vp = ctx.viewports.get(chat_id)
        after_seq = vp.bottom_seq if vp is not None else db.get_read_cursor(chat_id)
        chat_info = db.get_chat(chat_id)
        chat_type = chat_info.chat_type if chat_info else "group"
        chat_name = chat_info.name if chat_info else chat_id

        # 若在调用 listen_chat 前瞬间就已经有新消息进来，立刻返回
        already_new = [m for m in db.get_messages_after(chat_id, after_seq, limit=20) if not m.is_self]
        if already_new:
            new_bottom = already_new[-1].seq
            db.advance_read_cursor(chat_id, new_bottom)
            if vp is not None:
                vp.bottom_seq = max(vp.bottom_seq, new_bottom)
            ctx.record_observed(chat_id, chat_type, already_new[0].seq, new_bottom, mode="verbatim")
            return f"【{chat_name}】刚进来 {len(already_new)} 条新消息：{elevated_note}\n{_format_messages_verbatim(already_new, bot_cfg=cfg.bot, state=state, profiles=people_mgr)}"

        # 挂起等待新消息或高优先级旁路打断
        outcome = await bus.wait_for_chat_or_interrupt(chat_id, timeout=wait_sec)
        if outcome == "interrupt":
            return f"正盯着【{chat_name}】等消息时，收到了别处的紧急提醒（见下方旁路通知）。{elevated_note}你可以决定切过去看还是继续留在这。"
        if outcome == "timeout":
            return f"在【{chat_name}】等了大概 {int(wait_sec)} 秒，暂时没人回话。{elevated_note}你可以切去看看别的群，或调用 close_session 收尾。"

        # 收到首条消息后等待一个短防抖窗口，聚拢对方连发的 2-3 句短话
        if cfg.session.listen_debounce_sec > 0:
            await asyncio.sleep(cfg.session.listen_debounce_sec)

        fresh = [m for m in db.get_messages_after(chat_id, after_seq, limit=25) if not m.is_self]
        if not fresh:
            return f"【{chat_name}】刚才好像闪了一下，但没看到新的有效文字消息。{elevated_note}"

        new_bottom = fresh[-1].seq
        db.advance_read_cursor(chat_id, new_bottom)
        if vp is not None:
            vp.bottom_seq = max(vp.bottom_seq, new_bottom)
        else:
            ctx.viewports[chat_id] = ChatViewport(
                chat_id=chat_id,
                chat_type=chat_type,
                top_seq=fresh[0].seq,
                bottom_seq=new_bottom,
            )
        ctx.record_observed(chat_id, chat_type, fresh[0].seq, new_bottom, mode="verbatim")
        ctx.focus_chat_id = chat_id
        ctx.focus_chat_type = chat_type
        return f"【{chat_name}】收到 {len(fresh)} 条新消息：{elevated_note}\n{_format_messages_verbatim(fresh, bot_cfg=cfg.bot, state=state, profiles=people_mgr)}"

    # ------------------------------------------------------------------
    # Tool 8: close_session —— 主动退出本次清醒周期并自主决定是否进入/保留 ACTIVE
    # ------------------------------------------------------------------
    async def handle_close_session(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        ctx.should_close = True
        ctx.close_payload = {
            "short_term_memo": str(args.get("short_term_memo") or "").strip(),
            "mood": str(args.get("mood") or "平静").strip(),
            "session_vibe": str(args.get("session_vibe") or "neutral").strip().lower(),
            "next_mode": str(args.get("next_mode") or "").strip(),
            "next_wake_hint": str(args.get("next_wake_hint") or "").strip(),
        }
        return "本次清醒周期已收尾，状态已交接，准备按你指定的节律进入下一阶段。"

    # ------------------------------------------------------------------
    # Tool 9: list_chats —— 翻看自己当前所在的活跃群聊与最近私聊通讯录
    # ------------------------------------------------------------------
    async def handle_list_chats(args: dict[str, Any], _ctx: ToolExecutionContext) -> str:
        limit = max(1, min(50, int(args.get("limit") or 20)))
        chats = db.list_chats(include_left=False, limit=limit)
        if not chats:
            return "目前通讯录里还没有活跃的群聊或私聊记录。"
        unread_map = {u.chat_id: u.unread_count for u in db.get_unread_summaries()}
        now = time.time()
        lines = []
        for c in chats:
            kind = "群聊" if c.chat_type == "group" else "私聊"
            unread = unread_map.get(c.chat_id, 0)
            u_tag = f" | {unread} 条未读" if unread > 0 else ""
            lines.append(
                f"- [{kind}] {c.name} ({c.chat_id}){u_tag} · 最近活跃 {format_relative_time(c.last_active_at, now)}"
            )
        return "当前所在的活跃会话列表：\n" + "\n".join(lines)

    broker.register_many(
        [
            ToolSpec(
                name="open_chat",
                description=(
                    "点开一个群聊或私聊，查看最底部的最新几条消息原话（不会一口气展开所有积压未读）。"
                    "点开后该会话的未读红点会清零。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {
                            "type": "string",
                            "description": "会话标识（如 group:1001、private:2002，或会话名称）",
                        }
                    },
                    "required": ["chat_id"],
                },
                handler=handle_open_chat,
                core=True,
            ),
            ToolSpec(
                name="scroll_up",
                description=(
                    "相对当前已经看到的屏幕位置，继续往上翻一两屏查看更早的原文。"
                    "不需要提供消息编号；太远的历史会自动受限于人类记忆边界。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string", "description": "会话标识，默认当前会话"},
                        "steps": {
                            "type": "integer",
                            "description": "向上翻的屏数（1~5，默认 1）",
                        },
                    },
                },
                handler=handle_scroll_up,
                core=True,
            ),
            ToolSpec(
                name="skim_chat",
                description=(
                    "快速扫一眼较早积压的未读消息，或按相对时间（如 '30分钟前'、'昨晚'）查看某段历史的大致模糊印象。"
                    "适合未读太多懒得逐条看时使用；过于久远的记录会返回翻不到。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string", "description": "会话标识，默认当前会话"},
                        "target": {
                            "type": "string",
                            "description": "'earlier_unread'（前面跳过的未读）或相对时间如 '半小时前'、'昨晚'",
                        },
                    },
                },
                handler=handle_skim_chat,
                core=True,
            ),
            ToolSpec(
                name="glance_keyword",
                description="在某个会话最近这阵子的消息里粗略找一下带某关键词的片段（太久远的找不到）。",
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string", "description": "会话标识，默认当前会话"},
                        "keyword": {"type": "string", "description": "要查找的简短关键词"},
                    },
                    "required": ["keyword"],
                },
                handler=handle_glance_keyword,
                core=True,
            ),
            ToolSpec(
                name="send_message",
                description=(
                    "向指定群聊或私聊发送一条真实消息。普通文本思考不会发出去，只有调用此工具才会发言。"
                    "回复消息本身不会自动进入 ACTIVE；若想进入 ACTIVE 活跃连聊（解锁本轮 7-8 条连续发言上限），可设 enter_active=true。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string", "description": "目标会话标识"},
                        "text": {"type": "string", "description": "要发送的口语化简短文本"},
                        "reply_to_latest": {
                            "type": "boolean",
                            "description": "是否引用回复对方最新一条消息（默认 false）",
                        },
                        "force": {
                            "type": "boolean",
                            "description": "遇到群聊刷屏过时提醒后仍确认发送时设为 true",
                        },
                        "enter_active": {
                            "type": "boolean",
                            "description": "是否顺便主动进入 ACTIVE 活跃连聊模式（默认 false）",
                        },
                    },
                    "required": ["chat_id", "text"],
                },
                handler=handle_send_message,
                core=True,
            ),
            ToolSpec(
                name="react_or_poke",
                description="不想打字时，给最新消息贴个表情回应，或者戳一戳刚才发言的某人。",
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string", "description": "目标会话标识"},
                        "action": {
                            "type": "string",
                            "enum": ["poke", "react"],
                            "description": "poke=戳一戳, react=贴表情",
                        },
                        "target_name": {"type": "string", "description": "poke 时可选指定对方昵称"},
                        "emoji_id": {"type": "string", "description": "react 时的表情 ID"},
                    },
                    "required": ["action"],
                },
                handler=handle_react_or_poke,
                core=True,
            ),
            ToolSpec(
                name="listen_chat",
                description=(
                    "进入连续专注对话模式：先不结束本次清醒周期，停留在当前群聊/私聊等待对方接下来的回复。"
                    "若当前在休息期且打算进入 ACTIVE 活跃连聊（本轮允许连续发言 7-8 条），可传 enter_active=true。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string", "description": "要盯着等待回复的会话标识"},
                        "max_wait_sec": {
                            "type": "number",
                            "description": "最多等多少秒（默认 18，上限由配置决定）",
                        },
                        "enter_active": {
                            "type": "boolean",
                            "description": "是否主动切入 ACTIVE 活跃连聊模式以解锁连续多轮发言上限（默认 false）",
                        },
                    },
                },
                handler=handle_listen_chat,
                core=True,
            ),
            ToolSpec(
                name="list_chats",
                description="翻看自己目前所在的活跃群聊与最近私聊列表（已退出的群不会出现在这里），适合想主动串群看看时调用。",
                parameters={
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "description": "最多列出多少个会话（默认 20）"}
                    },
                },
                handler=handle_list_chats,
                core=True,
            ),
            ToolSpec(
                name="close_session",
                description=(
                    "结束本次刷手机/清醒周期，留下简短交接备忘并自主决定下一步是否进入/保留 ACTIVE 活跃状态。"
                    "回复消息与是否进 ACTIVE 相互独立：可回完一句直接选 next_mode='rest' 保持休息；"
                    "在 ACTIVE 聊完一轮后，可选 'rest' 退出活跃、'active_soon' 歇十几秒再来一轮、或 'active' 按约 30 秒心跳继续留意。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "short_term_memo": {
                            "type": "string",
                            "description": "50~100字第一人称简短备忘：刚做了什么、还在意什么（最后几句原文系统会自动附带，无需复述原话）",
                        },
                        "mood": {"type": "string", "description": "此刻的一两个字心情标签"},
                        "session_vibe": {
                            "type": "string",
                            "enum": ["great", "good", "neutral", "boring", "annoying"],
                            "description": (
                                "本轮互动整体感受（用于更新心情条与后续群/人优先级）："
                                "great=聊得超开心或群友很捧场/产出有趣梗, good=愉快满意, "
                                "neutral=平淡逛一圈(默认), boring=纯水群或无聊浪费精力, annoying=刷@烦人"
                            ),
                        },
                        "next_mode": {
                            "type": "string",
                            "enum": ["rest", "active_soon", "active", "sleep"],
                            "description": (
                                "rest=不进/退出ACTIVE回休息(默认), "
                                "active_soon=保持/进入ACTIVE并歇十几秒后再聊一轮, "
                                "active=保持/进入ACTIVE按约30s心跳继续巡检, "
                                "sleep=明确撤退休息/睡眠"
                            ),
                        },
                    },
                    "required": ["short_term_memo"],
                },
                handler=handle_close_session,
                core=True,
            ),
        ]
    )
