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
from ..transport.outbox import OutboxItem, PacedOutbox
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


_QUICK_EMOJI_ALIASES: dict[str, str] = {
    "赞": "128077",
    "点赞": "128077",
    "👍": "128077",
    "ok": "128076",
    "👌": "128076",
    "笑哭": "128514",
    "😂": "128514",
    "爱心": "10084",
    "心": "10084",
    "❤️": "10084",
    "❤": "10084",
    "火": "128293",
    "🔥": "128293",
    "狗头": "128054",
    "doge": "128054",
    "汗": "128517",
    "😅": "128517",
    "鼓掌": "128079",
    "👏": "128079",
    "吃瓜": "127817",
    "🍉": "127817",
}


def _resolve_quick_emoji_id(raw: str) -> str:
    """将常见表情别名、单个 Emoji 字符或数字 ID 解析为 OneBot emoji_id。"""
    cleaned = (raw or "").strip()
    if not cleaned:
        return "128077"
    if cleaned.isdigit():
        return cleaned
    mapped = _QUICK_EMOJI_ALIASES.get(cleaned.lower()) or _QUICK_EMOJI_ALIASES.get(cleaned)
    if mapped:
        return mapped
    first_cp = ord(cleaned[0])
    if first_cp >= 0x2600:
        return str(first_cp)
    return "128077"


def format_messages_verbatim(
    messages: list[Message],
    *,
    bot_cfg: Any | None = None,
    state: BotState | None = None,
    profiles: PeopleStateManager | None = None,
    db: KatBotDB | None = None,
    ctx: ToolExecutionContext | None = None,
    highlight_seq: int | None = None,
    now: float | None = None,
    include_msg_handles: bool = False,
) -> str:
    """将消息格式化为贴近真实 QQ 屏幕阅读感的原文行（不暴露内部 ID，支持引用预览与合并转发句柄）。"""
    current = now if now is not None else time.time()

    def _speaker_label(m: Message) -> str:
        if m.is_self:
            return "你"
        if state is not None:
            return state.format_speaker_label(m.sender_id, m.sender_name)
        if profiles is not None:
            return profiles.format_speaker_label(m.sender_id, m.sender_name)
        if bot_cfg is not None:
            return bot_cfg.format_sender_label(m.sender_id, m.sender_name)
        return m.sender_name

    lines: list[str] = []
    for m in messages:
        speaker = _speaker_label(m)
        clock = format_clock_time(m.created_at)
        age_hint = ""
        if current - m.created_at > 3600:
            age_hint = f"/{format_relative_time(m.created_at, current)}"
        at_tag = " [提及了你]" if m.is_at_bot else ""
        meta = m.raw.get("_katbot_meta") if isinstance(m.raw, dict) else None
        meta = meta if isinstance(meta, dict) else {}

        # 1. 回复引用标注（非贴表情通知时展示 [回复 某人:"..." | #r1]）
        reply_prefix = ""
        is_emoji_like = meta.get("notice_kind") == "emoji_like"
        reply_pid = str(meta.get("reply_to_pid") or "").strip()
        if not is_emoji_like and (m.reply_to_seq is not None or reply_pid):
            quoted: Message | None = None
            if db is not None:
                if m.reply_to_seq is not None:
                    quoted = db.get_message_by_seq(m.chat_id, m.reply_to_seq)
                elif reply_pid:
                    quoted = db.get_message_by_platform_id(m.chat_id, reply_pid)
            handle_part = ""
            if ctx is not None:
                dedup = f"{m.chat_id}:{m.reply_to_seq or reply_pid}"
                h = ctx.register_ref(
                    "reply",
                    dedup,
                    {
                        "chat_id": m.chat_id,
                        "chat_type": m.chat_type,
                        "target_seq": quoted.seq if quoted is not None else m.reply_to_seq,
                        "target_pid": reply_pid or (quoted.platform_msg_id if quoted else ""),
                    },
                )
                handle_part = f" | #{h}"
            if quoted is not None:
                q_speaker = _speaker_label(quoted)
                q_snip = quoted.content.replace("\n", " ").strip()
                if len(q_snip) > 22:
                    q_snip = q_snip[:22] + "…"
                reply_prefix = f'[回复 {q_speaker}:"{q_snip}"{handle_part}] '
            else:
                reply_prefix = f"[回复更早消息{handle_part}] "

        # 2. 合并转发句柄（保留 [合并转发(N条)] 展示并附加可查看句柄 #f1）
        content_txt = m.content
        forwards = meta.get("forwards")
        if isinstance(forwards, list) and forwards and ctx is not None:
            for idx, f_entry in enumerate(forwards):
                if not isinstance(f_entry, dict):
                    continue
                fid = str(f_entry.get("forward_id") or "")
                items = f_entry.get("items") if isinstance(f_entry.get("items"), list) else []
                cnt = int(f_entry.get("count") or len(items) or 0)
                h = ctx.register_ref(
                    "forward",
                    f"{m.chat_id}:{m.seq}:{idx}:{fid}",
                    {
                        "chat_id": m.chat_id,
                        "chat_type": m.chat_type,
                        "msg_seq": m.seq,
                        "forward_id": fid,
                        "items": items,
                    },
                )
                target_tag = f"[合并转发({cnt}条)]" if cnt > 0 else "[合并转发]"
                tagged = f"[合并转发({cnt}条) | #{h}]" if cnt > 0 else f"[合并转发 | #{h}]"
                if target_tag in content_txt:
                    content_txt = content_txt.replace(target_tag, tagged, 1)
                elif "[合并转发]" in content_txt:
                    content_txt = content_txt.replace("[合并转发]", tagged, 1)
                else:
                    content_txt = f"{content_txt} {tagged}".strip()

        msg_handle_tag = ""
        if include_msg_handles and ctx is not None and not m.is_self:
            mh = ctx.register_ref(
                "msg",
                f"{m.chat_id}:{m.seq}",
                {
                    "chat_id": m.chat_id,
                    "chat_type": m.chat_type,
                    "seq": m.seq,
                    "platform_msg_id": m.platform_msg_id,
                    "sender_id": m.sender_id,
                    "sender_name": m.sender_name,
                    "content": m.content,
                },
            )
            msg_handle_tag = f"[{mh}] "

        mark = ">>> " if (highlight_seq is not None and m.seq == highlight_seq) else ""
        lines.append(f"{mark}{msg_handle_tag}[{clock}{age_hint}] {speaker}{at_tag}: {reply_prefix}{content_txt}")
    return "\n".join(lines)


_format_messages_verbatim = format_messages_verbatim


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
    outbox: PacedOutbox | None = None,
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
        resp = await llm.chat_safe(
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

        # v1.9.0 新 Session 点开某群时，取消该群尚未发出的旧 Outbox 草稿（避免新旧回合交叉错乱）
        if outbox is not None:
            outbox.cancel_chat(chat_id, reason="superseded")

        existing_vp = ctx.viewports.get(chat_id)
        prev_cursor = (
            existing_vp.prev_read_cursor
            if (existing_vp is not None and existing_vp.wake_previewed)
            else db.get_read_cursor(chat_id)
        )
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
                "若好奇前情，可用 read_chat(action='up') 往上翻屏，或 read_chat(action='skim') 扫一眼大概印象)"
            )
        body = _format_messages_verbatim(
            latest_msgs,
            bot_cfg=cfg.bot,
            state=state,
            profiles=people_mgr,
            db=db,
            ctx=ctx,
            include_msg_handles=True,
        )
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
            return "请先用 read_chat(action='open', chat_id=...) 打开一个会话再往上翻。"
        chat_id, err = _resolve_chat_or_error(chat_ref)
        if err or not chat_id:
            return err or "未找到该会话。"

        vp = ctx.viewports.get(chat_id)
        if vp is None:
            return f"你还没打开【{chat_id}】，请先调用 read_chat(action='open', chat_id='{chat_id}')。"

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
                "消息太长懒得逐条看。如果真想知道那会儿聊了啥，请调用 read_chat(action='skim') 扫一眼大概印象。"
            )

        # 近景层：返回清晰原文，向上推进视口指针
        vp.top_seq = older[0].seq
        vp.wake_previewed = False
        ctx.record_observed(chat_id, vp.chat_type, older[0].seq, older[-1].seq, mode="verbatim")
        return f"往上翻了一屏（{len(older)} 条更早消息）：\n{_format_messages_verbatim(older, bot_cfg=cfg.bot, state=state, profiles=people_mgr, db=db, ctx=ctx, now=now, include_msg_handles=True)}"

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
            vp.wake_previewed = False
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
    # Tool 5: send_message —— 单条或跨群/跨支线批量发消息（支持 #m 精确引用、PacedOutbox 延时错峰与 and_close）
    # ------------------------------------------------------------------
    def _check_reply_handle_mismatch(
        chat_id: str, reply_to: str, ctx: ToolExecutionContext
    ) -> str | None:
        ref_key = (reply_to or "").strip().lstrip("#")
        if not ref_key or ref_key.lower() == "latest":
            return None
        entry = ctx.ref_handles.get(ref_key)
        if isinstance(entry, dict) and entry.get("chat_id") and entry["chat_id"] != chat_id:
            return f"引用句柄 #{ref_key} 属于其他会话（{entry['chat_id']}），与目标会话不匹配"
        return None

    def _resolve_reply_handle(
        chat_id: str,
        reply_to: str,
        reply_to_latest: bool,
        ctx: ToolExecutionContext,
    ) -> tuple[str | None, str, str, str]:
        """解析引用目标，返回 (platform_msg_id, target_uid, target_name, target_snippet)。"""
        ref_key = (reply_to or "").strip().lstrip("#")
        if ref_key and ref_key.lower() != "latest":
            entry = ctx.ref_handles.get(ref_key)
            if isinstance(entry, dict) and (
                not entry.get("chat_id") or entry.get("chat_id") == chat_id
            ):
                pid = str(entry.get("platform_msg_id") or entry.get("target_pid") or "").strip() or None
                t_uid = str(entry.get("sender_id") or "").strip()
                t_name = str(entry.get("sender_name") or "").strip()
                t_snip = str(entry.get("content") or "").strip()
                return pid, t_uid, t_name, t_snip
        if reply_to_latest or ref_key.lower() == "latest":
            recent = db.get_latest_messages(chat_id, 8)
            non_self = [m for m in recent if not m.is_self and m.sender_id != "system" and m.platform_msg_id]
            if non_self:
                m = non_self[-1]
                return m.platform_msg_id, m.sender_id, m.sender_name, m.content
        return None, "", "", ""

    def _apply_send_and_close(
        args: dict[str, Any],
        ctx: ToolExecutionContext,
        default_memo: str,
    ) -> str:
        vibe = str(args.get("session_vibe") or "neutral").strip().lower()
        if vibe not in ("great", "good", "neutral", "boring", "annoying"):
            vibe = "neutral"
        vibe_mood_map = {
            "great": "开心",
            "good": "愉快",
            "boring": "无聊",
            "annoying": "烦躁",
        }
        mood_word = str(args.get("mood") or "").strip() or vibe_mood_map.get(vibe, "")
        req_next_mode = str(args.get("next_mode") or "").strip()
        if not req_next_mode:
            req_next_mode = "active" if bool(args.get("enter_active", False)) else "rest"
        close_memo = (
            str(args.get("short_term_memo") or "").strip()
            or str(ctx.rolling_memo or "").strip()
            or default_memo
        )
        ctx.should_close = True
        ctx.close_payload = {
            "short_term_memo": close_memo,
            "mood": mood_word,
            "session_vibe": vibe,
            "next_mode": req_next_mode,
            "next_wake_hint": str(args.get("next_wake_hint") or "").strip(),
        }
        return req_next_mode

    async def handle_send_message(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        raw_batch = args.get("messages")
        if isinstance(raw_batch, list) and len(raw_batch) > 0:
            return await _handle_send_message_batch(args, raw_batch, ctx)

        chat_ref = str(args.get("chat_id") or "").strip()
        reply_to_arg = str(args.get("reply_to") or "").strip()
        if not chat_ref and reply_to_arg:
            ref_entry = ctx.ref_handles.get(reply_to_arg.lstrip("#"))
            if isinstance(ref_entry, dict) and ref_entry.get("chat_id"):
                chat_ref = str(ref_entry["chat_id"])
        if not chat_ref:
            chat_ref = str(ctx.focus_chat_id or "").strip()
        text = str(args.get("text") or "").strip()
        if not chat_ref or not text:
            return "发消息需要指定 chat_id 和非空文本 text（或传入 messages 批量数组）。"
        chat_id, err = _resolve_chat_or_error(chat_ref)
        if err or not chat_id:
            return err or "未找到该会话。"

        mismatch_err = _check_reply_handle_mismatch(chat_id, reply_to_arg, ctx)
        if mismatch_err:
            return f"发送取消：{mismatch_err}。请检查 chat_id 与 reply_to 是否对应同一个群。"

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
                    f"{_format_messages_verbatim(latest_fresh, bot_cfg=cfg.bot, state=state, profiles=people_mgr, db=db, ctx=ctx, include_msg_handles=True)}"
                )

        # 连发多条短句时模拟真人打字停顿
        if ctx.last_send_ts > 0 and cfg.transport.send_interval_max_sec > 0:
            elapsed = time.time() - ctx.last_send_ts
            target_gap = random.uniform(
                cfg.transport.send_interval_min_sec, cfg.transport.send_interval_max_sec
            )
            if elapsed < target_gap:
                await asyncio.sleep(target_gap - elapsed)

        reply_pid, _, _, _ = _resolve_reply_handle(
            chat_id, reply_to_arg, bool(args.get("reply_to_latest")), ctx
        )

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
        ctx.sent_count_by_chat[chat_id] = ctx.sent_count_by_chat.get(chat_id, 0) + 1
        ctx.last_send_ts = out_msg.created_at
        ctx.sent_messages.append(out_msg)
        ctx.focus_chat_id = chat_id
        ctx.focus_chat_type = chat_type
        if chat_id not in ctx.visited_chat_ids:
            ctx.visited_chat_ids.append(chat_id)
        if vp is not None:
            vp.bottom_seq = max(vp.bottom_seq, out_msg.seq)
        ctx.record_observed(chat_id, chat_type, out_msg.seq, out_msg.seq, mode="verbatim")

        notes_note = ""
        if args.get("notes") and state is not None:
            mut = await state.apply_midterm_notes_async(args.get("notes"), chat_id=chat_id)
            if mut.has_changes:
                notes_note = f"（中期记忆池：{mut.format_brief()}）"

        # v1.8.1 支持发完即单步合并收尾（省去额外一次 close_session 往返）
        if bool(args.get("and_close", False)):
            req_next_mode = _apply_send_and_close(
                args, ctx, f"在【{chat_name}】回复了「{text[:40]}」后自然收尾。"
            )
            return (
                f"已发送给【{chat_name}】（本轮已发 {ctx.messages_sent_count}/{max_msgs} 条），"
                f"并已同步收尾（next_mode={req_next_mode}）。{elevated_note}{notes_note}"
            )

        if ctx.session_active_mode:
            tail_hint = "可继续 listen_chat 连聊，或聊完调用 close_session（可选 rest 退出活跃 / active_soon 歇十几秒再来一轮）。"
        else:
            tail_hint = "当前为非活跃态（发消息不会自动进入 ACTIVE）；若回完这句就撤，可直接 close_session(next_mode='rest')。"
        return (
            f"已发送给【{chat_name}】（本轮已发 {ctx.messages_sent_count}/{max_msgs} 条）。"
            f"{elevated_note}{notes_note}{tail_hint}"
        )

    async def _handle_send_message_batch(
        args: dict[str, Any],
        raw_batch: list[Any],
        ctx: ToolExecutionContext,
    ) -> str:
        """v1.9.0 跨群/跨支线批量发信包：支持 text / react / #m 精确引用，交由 Plane 1 PacedOutbox 错峰发射。"""
        elevated_note = _maybe_elevate_active(ctx, bool(args.get("enter_active", False)))
        default_rest_cap = int(cfg.session.max_messages_sent)
        base_per_chat = (
            ctx.max_messages_override
            if ctx.max_messages_override is not None
            else (
                cfg.session.active_max_messages_sent
                if ctx.session_active_mode
                else default_rest_cap
            )
        )
        if base_per_chat <= 0:
            return "最近说话太密、社交电量已耗尽，本轮进入静默冷却，请直接调用 close_session 潜水。"

        if ctx.session_active_mode:
            total_cap = base_per_chat
            per_chat_cap = base_per_chat
        else:
            per_chat_cap = base_per_chat
            # 若疲惫/防话痨刹车/低电量已将本轮配额压低至低于默认 max_messages_sent，严格服从刹车上限
            if ctx.max_messages_override is not None and ctx.max_messages_override < default_rest_cap:
                total_cap = base_per_chat
            else:
                total_cap = max(per_chat_cap, int(cfg.session.rest_batch_max_messages or per_chat_cap))

        default_chat_ref = str(args.get("chat_id") or ctx.focus_chat_id or "").strip()
        force = bool(args.get("force", False))
        # 每项保存 (OutboxItem, reply_to_str, reply_to_latest_bool) 避免单条回退误索引 raw_batch[0]
        planned_entries: list[tuple[OutboxItem, str, bool]] = []
        skipped_notes: list[str] = []
        planned_per_chat: dict[str, int] = dict(ctx.sent_count_by_chat)
        planned_text_total = ctx.messages_sent_count
        planned_light_total = 0
        max_light_per_batch = 3
        total_cap_warned = False
        checked_chats: set[str] = set()
        stale_chats: set[str] = set()

        for entry in raw_batch:
            if not isinstance(entry, dict):
                continue
            reply_to = str(entry.get("reply_to") or "").strip()
            reply_to_latest = bool(entry.get("reply_to_latest", False))
            c_ref = str(entry.get("chat_id") or "").strip()
            if not c_ref and reply_to:
                rh = ctx.ref_handles.get(reply_to.lstrip("#"))
                if isinstance(rh, dict) and rh.get("chat_id"):
                    c_ref = str(rh["chat_id"])
            if not c_ref:
                c_ref = default_chat_ref
            chat_id, err = _resolve_chat_or_error(c_ref)
            if err or not chat_id:
                skipped_notes.append(f"跳过无效会话 '{c_ref}'")
                continue

            mismatch_err = _check_reply_handle_mismatch(chat_id, reply_to, ctx)
            if mismatch_err:
                skipped_notes.append(f"{mismatch_err}，已跳过该条")
                continue

            chat_info = db.get_chat(chat_id)
            if chat_info is not None and chat_info.status == "left":
                skipped_notes.append(f"已不在【{chat_info.name}】跳过")
                continue
            chat_name = chat_info.name if chat_info else chat_id
            chat_type = (
                chat_info.chat_type
                if chat_info
                else ("group" if chat_id.startswith("group:") else "private")
            )
            vp = ctx.viewports.get(chat_id)

            # 入队前轻量过时检查：防止思考期间目标群突然刷屏导致答非所问
            if not force and chat_id not in checked_chats:
                checked_chats.add(chat_id)
                if vp is not None:
                    new_cnt = db.count_messages_after(chat_id, vp.bottom_seq, exclude_self=True)
                    if new_cnt >= cfg.session.stale_check_threshold:
                        stale_chats.add(chat_id)
                        skipped_notes.append(
                            f"【{chat_name}】刚新刷 {new_cnt} 条消息已跳过（可重看或带 force=true）"
                        )
            if chat_id in stale_chats:
                continue

            base_seq = vp.bottom_seq if vp is not None else db.get_latest_seq(chat_id)

            raw_react = str(entry.get("react") or "").strip()
            text = str(entry.get("text") or "").strip()
            if raw_react and not text:
                if planned_light_total >= max_light_per_batch:
                    skipped_notes.append(f"轻互动达到单批上限({max_light_per_batch}次)跳过")
                    continue
                lower_r = raw_react.lower()
                if lower_r == "poke" or raw_react == "戳" or lower_r.startswith("poke:") or raw_react.startswith("戳:"):
                    t_name = raw_react.split(":", 1)[1].strip() if ":" in raw_react else ""
                    target_uid = ""
                    target_label = ""
                    if reply_to:
                        _, r_uid, r_uname, _ = _resolve_reply_handle(chat_id, reply_to, False, ctx)
                        if r_uid and r_uid != "system":
                            target_uid = r_uid
                            target_label = (
                                people_mgr.get_canonical_name(r_uid, r_uname)
                                if people_mgr is not None
                                else r_uname
                            )
                    if not target_uid:
                        recent = [
                            m
                            for m in db.get_latest_messages(chat_id, 10)
                            if not m.is_self and m.sender_id != "system"
                        ]
                        if not recent:
                            skipped_notes.append(f"【{chat_name}】近期无人发言，跳过戳一戳")
                            continue
                        t_msg: Message | None = None
                        if t_name:
                            for m in reversed(recent):
                                can = (
                                    people_mgr.get_canonical_name(m.sender_id, m.sender_name)
                                    if people_mgr is not None
                                    else m.sender_name
                                )
                                if t_name in m.sender_name or t_name in can:
                                    t_msg = m
                                    break
                            if t_msg is None:
                                skipped_notes.append(f"【{chat_name}】未找到 '{t_name}'，跳过戳一戳")
                                continue
                        else:
                            t_msg = recent[-1]
                        target_uid = t_msg.sender_id
                        target_label = (
                            people_mgr.get_canonical_name(t_msg.sender_id, t_msg.sender_name)
                            if people_mgr is not None
                            else t_msg.sender_name
                        )
                    planned_entries.append(
                        (
                            OutboxItem(
                                chat_id=chat_id,
                                chat_type=chat_type,
                                chat_name=chat_name,
                                kind="poke",
                                target_user_id=target_uid,
                                target_user_name=target_label,
                                base_seq=base_seq,
                                session_id=ctx.session_id,
                            ),
                            reply_to,
                            reply_to_latest,
                        )
                    )
                    planned_light_total += 1
                else:
                    r_pid, t_uid, t_name, t_snip = _resolve_reply_handle(
                        chat_id, reply_to, reply_to_latest=(not reply_to), ctx=ctx
                    )
                    if not r_pid:
                        skipped_notes.append(f"【{chat_name}】未找到可贴表情的消息，跳过")
                        continue
                    planned_entries.append(
                        (
                            OutboxItem(
                                chat_id=chat_id,
                                chat_type=chat_type,
                                chat_name=chat_name,
                                kind="react",
                                reply_platform_msg_id=r_pid,
                                target_user_id=t_uid,
                                target_user_name=t_name,
                                target_snippet=t_snip,
                                emoji_id=_resolve_quick_emoji_id(raw_react),
                                base_seq=base_seq,
                                session_id=ctx.session_id,
                            ),
                            reply_to,
                            reply_to_latest,
                        )
                    )
                    planned_light_total += 1
                continue

            if not text:
                continue
            if planned_text_total >= total_cap:
                if not total_cap_warned:
                    skipped_notes.append(f"达到本轮总配额({total_cap}条)截断后续消息")
                    total_cap_warned = True
                continue
            if planned_per_chat.get(chat_id, 0) >= per_chat_cap:
                skipped_notes.append(f"【{chat_name}】达到单群上限({per_chat_cap}条)截断")
                continue

            r_pid, t_uid, t_name, t_snip = _resolve_reply_handle(
                chat_id, reply_to, reply_to_latest, ctx
            )
            if not t_uid:
                recent = [
                    m
                    for m in db.get_latest_messages(chat_id, 5)
                    if not m.is_self and m.sender_id != "system"
                ]
                if recent:
                    t_uid = recent[-1].sender_id
                    t_name = recent[-1].sender_name
                    t_snip = recent[-1].content
            planned_entries.append(
                (
                    OutboxItem(
                        chat_id=chat_id,
                        chat_type=chat_type,
                        chat_name=chat_name,
                        kind="message",
                        text=text,
                        reply_platform_msg_id=r_pid,
                        target_user_id=t_uid,
                        target_user_name=t_name,
                        target_snippet=t_snip,
                        base_seq=base_seq,
                        session_id=ctx.session_id,
                    ),
                    reply_to,
                    reply_to_latest,
                )
            )
            planned_text_total += 1
            planned_per_chat[chat_id] = planned_per_chat.get(chat_id, 0) + 1

        planned_items = [it for it, _, _ in planned_entries]
        if not planned_items:
            detail = "；".join(skipped_notes) if skipped_notes else "批量包里没有可执行的有效消息或轻互动。"
            return f"未发送任何消息：{detail}"

        # 若批量包实际仅含 1 条文本消息且无 Outbox，走即时发送保零延迟
        if len(planned_entries) == 1 and planned_entries[0][0].kind == "message" and outbox is None:
            single, single_reply_to, single_reply_latest = planned_entries[0]
            return await handle_send_message(
                {
                    "chat_id": single.chat_id,
                    "text": single.text,
                    "reply_to": single_reply_to,
                    "reply_to_latest": single_reply_latest,
                    "force": force,
                    "and_close": bool(args.get("and_close", False)),
                    "next_mode": args.get("next_mode"),
                    "session_vibe": args.get("session_vibe"),
                    "mood": args.get("mood"),
                    "short_term_memo": args.get("short_term_memo"),
                    "enter_active": bool(args.get("enter_active", False)),
                    "notes": args.get("notes"),
                },
                ctx,
            )

        # 有 PacedOutbox 且 >=2 条：交由 Plane 1 异步拟人错峰发射；否则同步即时执行
        if outbox is not None and len(planned_items) >= 2:
            enqueued = outbox.enqueue_batch(planned_items)
            text_items = [it for it in planned_items if it.kind == "message"]
            ctx.messages_sent_count += len(text_items)
            ctx.outbox_scheduled_count += enqueued
            for it in text_items:
                ctx.sent_count_by_chat[it.chat_id] = ctx.sent_count_by_chat.get(it.chat_id, 0) + 1
            for it in planned_items:
                if it.chat_id not in ctx.visited_chat_ids:
                    ctx.visited_chat_ids.append(it.chat_id)
            focus_item = text_items[-1] if text_items else planned_items[-1]
            ctx.focus_chat_id = focus_item.chat_id
            ctx.focus_chat_type = focus_item.chat_type
            chats_hit = list(dict.fromkeys(it.chat_name for it in planned_items))
            summary_txt = (
                f"已将 {enqueued} 条跨支线/跨群动作排入拟人延时队列（覆盖：{'、'.join(chats_hit)}，"
                f"本轮总发言配额 {ctx.messages_sent_count}/{total_cap}）。"
            )
        else:
            delivered_names: list[str] = []
            succeeded_items: list[OutboxItem] = []
            for it in planned_items:
                if it.kind == "react" and it.reply_platform_msg_id:
                    ok = await transport.react_emoji(it.reply_platform_msg_id, it.emoji_id or "128077")
                    if ok:
                        ctx.light_interactions.append(
                            {
                                "chat_id": it.chat_id,
                                "target_user_id": it.target_user_id,
                                "kind": "react",
                                "summary": f"给「{it.target_snippet[:16]}」贴了个表情",
                            }
                        )
                        delivered_names.append(f"{it.chat_name}(贴表情)")
                        succeeded_items.append(it)
                elif it.kind == "poke" and it.target_user_id:
                    ok = await transport.send_poke(it.chat_id, it.target_user_id)
                    if ok:
                        ctx.light_interactions.append(
                            {
                                "chat_id": it.chat_id,
                                "target_user_id": it.target_user_id,
                                "kind": "poke",
                                "summary": f"轻轻戳了一下 {it.target_user_name or it.target_user_id}",
                            }
                        )
                        delivered_names.append(f"{it.chat_name}(戳)")
                        succeeded_items.append(it)
                elif it.kind == "message":
                    pid = await transport.send_message(
                        it.chat_id, it.text, reply_platform_msg_id=it.reply_platform_msg_id
                    )
                    out_msg = Message(
                        chat_id=it.chat_id,
                        chat_type=it.chat_type,
                        sender_id=cfg.bot.self_id,
                        sender_name=cfg.bot.name,
                        content=it.text,
                        platform_msg_id=pid,
                        is_self=True,
                        created_at=time.time(),
                    )
                    db.append_message(out_msg, chat_name=it.chat_name)
                    ctx.messages_sent_count += 1
                    ctx.sent_count_by_chat[it.chat_id] = ctx.sent_count_by_chat.get(it.chat_id, 0) + 1
                    ctx.sent_messages.append(out_msg)
                    ctx.last_send_ts = out_msg.created_at
                    vp = ctx.viewports.get(it.chat_id)
                    if vp is not None:
                        vp.bottom_seq = max(vp.bottom_seq, out_msg.seq)
                    ctx.record_observed(it.chat_id, it.chat_type, out_msg.seq, out_msg.seq, mode="verbatim")
                    delivered_names.append(it.chat_name)
                    succeeded_items.append(it)

            if not succeeded_items:
                detail = f"（注：{'；'.join(skipped_notes)}）" if skipped_notes else ""
                return f"本批动作均未执行成功（可能平台暂不支持该轻互动或目标无效）。{detail}"

            for it in succeeded_items:
                if it.chat_id not in ctx.visited_chat_ids:
                    ctx.visited_chat_ids.append(it.chat_id)
            succ_text_items = [it for it in succeeded_items if it.kind == "message"]
            focus_item = succ_text_items[-1] if succ_text_items else succeeded_items[-1]
            ctx.focus_chat_id = focus_item.chat_id
            ctx.focus_chat_type = focus_item.chat_type
            summary_txt = f"已同步发送 {len(succeeded_items)} 条动作（{'、'.join(dict.fromkeys(delivered_names))}）。"

        if skipped_notes:
            summary_txt += f"（注：{'；'.join(skipped_notes)}）"

        notes_note = ""
        if args.get("notes") and state is not None:
            mut = await state.apply_midterm_notes_async(args.get("notes"), chat_id=ctx.focus_chat_id)
            if mut.has_changes:
                notes_note = f"（中期记忆池：{mut.format_brief()}）"

        if bool(args.get("and_close", False)):
            chats_desc = "、".join(dict.fromkeys(it.chat_name for it in planned_items))
            req_next_mode = _apply_send_and_close(
                args, ctx, f"批量回复了【{chats_desc}】共 {len(planned_items)} 条动作后自然收尾。"
            )
            return f"{summary_txt}并已同步收尾（next_mode={req_next_mode}）。{elevated_note}{notes_note}"
        return f"{summary_txt}{elevated_note}{notes_note}若已处理完毕可直接 close_session。"

    # ------------------------------------------------------------------
    # Tool 6: react_or_poke —— 轻量非文字互动（贴表情 / 戳一戳）
    # ------------------------------------------------------------------
    async def handle_react_or_poke(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        reply_to = str(args.get("reply_to") or "").strip()
        chat_ref = str(args.get("chat_id") or "").strip()
        if not chat_ref and reply_to:
            rh = ctx.ref_handles.get(reply_to.lstrip("#"))
            if isinstance(rh, dict) and rh.get("chat_id"):
                chat_ref = str(rh["chat_id"])
        if not chat_ref:
            chat_ref = str(ctx.focus_chat_id or "").strip()
        action = str(args.get("action") or "poke").strip().lower()
        if not chat_ref:
            return "请指定 chat_id。"
        chat_id, err = _resolve_chat_or_error(chat_ref)
        if err or not chat_id:
            return err or "未找到该会话。"

        mismatch_err = _check_reply_handle_mismatch(chat_id, reply_to, ctx)
        if mismatch_err:
            return f"互动取消：{mismatch_err}。"

        recent = [
            m
            for m in db.get_latest_messages(chat_id, 10)
            if not m.is_self and m.sender_id != "system"
        ]

        if action == "react":
            emoji_id = _resolve_quick_emoji_id(str(args.get("emoji_id") or "128077"))
            target_pid = ""
            target_uid = ""
            target_snippet = ""
            if reply_to:
                r_pid, t_uid, _, t_snip = _resolve_reply_handle(chat_id, reply_to, False, ctx)
                if r_pid:
                    target_pid, target_uid, target_snippet = r_pid, t_uid, t_snip
            if not target_pid:
                with_pid = [m for m in recent if m.platform_msg_id]
                if not with_pid:
                    return "最近没有可贴表情的有效消息。"
                target = with_pid[-1]
                target_pid, target_uid, target_snippet = (
                    target.platform_msg_id,
                    target.sender_id,
                    target.content,
                )
            ok = await transport.react_emoji(target_pid, emoji_id)
            if ok:
                ctx.light_interactions.append(
                    {
                        "chat_id": chat_id,
                        "target_user_id": target_uid,
                        "kind": "react",
                        "summary": f"给「{target_snippet[:16]}」贴了个表情",
                    }
                )
            return "已经给那条消息贴了个表情。" if ok else "贴表情没成功，可能当前平台不支持。"

        target_name = str(args.get("target_name") or "").strip()
        target_uid = ""
        target_label = ""
        if reply_to:
            _, r_uid, r_uname, _ = _resolve_reply_handle(chat_id, reply_to, False, ctx)
            if r_uid and r_uid != "system":
                target_uid = r_uid
                target_label = (
                    people_mgr.get_canonical_name(r_uid, r_uname)
                    if people_mgr is not None
                    else r_uname
                )
        if not target_uid:
            if not recent:
                return "最近没人发言，暂时没对象可以互动。"
            target_msg: Message | None = None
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
                if target_msg is None:
                    return f"最近消息里没找到叫 '{target_name}' 的人，没法戳。"
            else:
                target_msg = recent[-1]
            target_uid = target_msg.sender_id
            target_label = (
                people_mgr.get_canonical_name(target_msg.sender_id, target_msg.sender_name)
                if people_mgr is not None
                else target_msg.sender_name
            )
        ok = await transport.send_poke(chat_id, target_uid)
        if ok:
            ctx.light_interactions.append(
                {
                    "chat_id": chat_id,
                    "target_user_id": target_uid,
                    "kind": "poke",
                    "summary": f"轻轻戳了一下 {target_label}",
                }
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

        # v1.9.0 副轨防退化硬限次：群聊与私聊分轨独立计数；开发者唤醒豁免硬限次
        chat_info_pre = db.get_chat(chat_id)
        is_private = (
            chat_id.startswith("private:")
            or (chat_info_pre is not None and chat_info_pre.chat_type == "private")
        )
        if not ctx.is_admin_wake:
            listen_limit = (
                int(cfg.session.max_listen_calls_private)
                if is_private
                else int(cfg.session.max_listen_calls_group)
            )
            cur_calls = ctx.listen_calls_private if is_private else ctx.listen_calls_group
            if listen_limit >= 0 and cur_calls >= listen_limit:
                return (
                    f"本轮 listen_chat 盯屏已达上限（{listen_limit} 次，避免退化为逐条轮询）。"
                    "请直接用 send_message(..., and_close=true) 或 close_session 退场，等下一波攒够消息再聊。"
                )

        def _charge_listen_call() -> None:
            if is_private:
                ctx.listen_calls_private += 1
            else:
                ctx.listen_calls_group += 1
            ctx.listen_calls_count = ctx.listen_calls_group + ctx.listen_calls_private

        elevated_note = _maybe_elevate_active(ctx, bool(args.get("enter_active", False)))
        raw_wait = float(args.get("max_wait_sec") or cfg.session.default_listen_wait_sec)
        wait_sec = max(3.0, min(cfg.session.max_listen_wait_sec, raw_wait))

        vp = ctx.viewports.get(chat_id)
        after_seq = vp.bottom_seq if vp is not None else db.get_read_cursor(chat_id)
        chat_info = db.get_chat(chat_id)
        chat_type = chat_info.chat_type if chat_info else "group"
        chat_name = chat_info.name if chat_info else chat_id

        # 若在调用 listen_chat 前瞬间就已经有新消息进来，立刻返回（仍计入本轨一次防逐条轮询退化）
        already_new = [m for m in db.get_messages_after(chat_id, after_seq, limit=20) if not m.is_self]
        if already_new:
            _charge_listen_call()
            new_bottom = already_new[-1].seq
            db.advance_read_cursor(chat_id, new_bottom)
            if vp is not None:
                vp.bottom_seq = max(vp.bottom_seq, new_bottom)
            ctx.record_observed(chat_id, chat_type, already_new[0].seq, new_bottom, mode="verbatim")
            return f"【{chat_name}】刚进来 {len(already_new)} 条新消息：{elevated_note}\n{_format_messages_verbatim(already_new, bot_cfg=cfg.bot, state=state, profiles=people_mgr, db=db, ctx=ctx, include_msg_handles=True)}"

        # 挂起等待新消息或高优先级旁路打断（被旁路打断时不白扣本轨盯屏次数）
        outcome = await bus.wait_for_chat_or_interrupt(chat_id, timeout=wait_sec)
        if outcome == "interrupt":
            return f"正盯着【{chat_name}】等消息时，收到了别处的紧急提醒（见下方旁路通知）。{elevated_note}你可以决定切过去看还是继续留在这。"
        _charge_listen_call()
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
        return f"【{chat_name}】收到 {len(fresh)} 条新消息：{elevated_note}\n{_format_messages_verbatim(fresh, bot_cfg=cfg.bot, state=state, profiles=people_mgr, db=db, ctx=ctx, include_msg_handles=True)}"

    # ------------------------------------------------------------------
    # Tool 8: close_session —— 主动退出本次清醒周期（v1.8.2：备忘可选 + 支持 1 步顺手贴表情/回戳）
    # ------------------------------------------------------------------
    async def handle_close_session(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        react_note = ""
        raw_react = str(args.get("react") or "").strip()
        if raw_react:
            reply_to = str(args.get("reply_to") or "").strip()
            target_chat_ref = str(args.get("chat_id") or "").strip()
            if not target_chat_ref and reply_to:
                rh = ctx.ref_handles.get(reply_to.lstrip("#"))
                if isinstance(rh, dict) and rh.get("chat_id"):
                    target_chat_ref = str(rh["chat_id"])
            if not target_chat_ref:
                target_chat_ref = str(ctx.focus_chat_id or "").strip()
            if target_chat_ref:
                lower_r = raw_react.lower()
                if lower_r == "poke" or raw_react == "戳" or lower_r.startswith("poke:") or raw_react.startswith("戳:"):
                    t_name = raw_react.split(":", 1)[1].strip() if ":" in raw_react else ""
                    r_msg = await handle_react_or_poke(
                        {
                            "chat_id": target_chat_ref,
                            "action": "poke",
                            "target_name": t_name,
                            "reply_to": reply_to,
                        },
                        ctx,
                    )
                else:
                    r_msg = await handle_react_or_poke(
                        {
                            "chat_id": target_chat_ref,
                            "action": "react",
                            "emoji_id": raw_react,
                            "reply_to": reply_to,
                        },
                        ctx,
                    )
                react_note = f"（顺手轻互动：{r_msg}）"

        notes_note = ""
        if args.get("notes") and state is not None:
            mut = await state.apply_midterm_notes_async(args.get("notes"), chat_id=ctx.focus_chat_id)
            if mut.has_changes:
                notes_note = f"（中期记忆池：{mut.format_brief()}）"

        ctx.should_close = True
        ctx.close_payload = {
            "short_term_memo": str(args.get("short_term_memo") or "").strip(),
            "mood": str(args.get("mood") or "").strip(),
            "session_vibe": str(args.get("session_vibe") or "neutral").strip().lower(),
            "next_mode": str(args.get("next_mode") or "").strip(),
            "next_wake_hint": str(args.get("next_wake_hint") or "").strip(),
        }
        return f"本次清醒周期已收尾，状态已交接，准备按你指定的节律进入下一阶段。{react_note}{notes_note}"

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

    # ------------------------------------------------------------------
    # Tool 10: inspect_ref —— 按需查看合并转发记录（翻页/速览）或跳转引用原话上下文（查看/速览）
    # ------------------------------------------------------------------
    async def handle_inspect_ref(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        raw_ref = str(args.get("ref") or "").strip().lstrip("#")
        if not raw_ref:
            return "请提供要查看的引用/合并转发编号（例如 f1 或 r1）。"
        entry = ctx.ref_handles.get(raw_ref)
        if entry is None:
            avail = ", ".join(f"#{k}" for k in list(ctx.ref_handles.keys())[-8:]) or "(当前屏幕暂无可点开的引用/转发)"
            return f"未找到编号 #{raw_ref}。当前可用：{avail}"

        mode = str(args.get("mode") or "browse").strip().lower()
        if mode not in ("browse", "skim"):
            mode = "browse"
        kind = entry.get("kind")
        chat_id = str(entry.get("chat_id") or ctx.focus_chat_id or "")
        chat_info = db.get_chat(chat_id) if chat_id else None
        chat_name = chat_info.name if chat_info else (chat_id or "当前会话")
        now = time.time()

        if kind == "forward":
            items: list[dict[str, Any]] = list(entry.get("items") or [])
            fid = str(entry.get("forward_id") or "")
            if not items and fid:
                items = await transport.get_forward_messages(fid)
                if items:
                    entry["items"] = items
            if not items:
                return f"点开了合并转发 #{raw_ref}，但暂时没拉取到里面的内容（可能已过期或平台不支持）。"

            total = len(items)
            if mode == "skim":
                if state is not None and not state.allow_skim_llm():
                    return f"现在精力不太够，懒得让子模型概括这份 {total} 条的合并转发了，可以直接用 mode='browse' 翻几条看看。"
                lines_for_skim = [
                    f"[{format_clock_time(float(it.get('time') or now))}] {it.get('sender_name', '某人')}: {it.get('content', '')}"
                    for it in items[:80]
                ]
                skim_system = (
                    prompts.render("skim_subagent", {"bot_name": cfg.bot.name})
                    if prompts is not None
                    else _SKIM_SUBAGENT_PROMPT
                )
                resp = await llm.chat_safe(
                    [
                        {"role": "system", "content": skim_system},
                        {
                            "role": "user",
                            "content": f"以下是【{chat_name}】里的一份合并转发记录（共 {total} 条，以下截取前 {len(lines_for_skim)} 条）：\n\n"
                            + "\n".join(lines_for_skim),
                        },
                    ],
                    role="skim",
                    temperature=0.4,
                    max_tokens=300,
                    usage_meta={"session_id": ctx.session_id},
                )
                summary = (resp.content or "").strip() or "扫了一眼合并转发，大概就是些日常聊天。"
                return f"【合并转发 #{raw_ref}（共 {total} 条）速览印象】\n{summary}"

            page_size = 8
            total_pages = max(1, (total + page_size - 1) // page_size)
            page = max(1, min(total_pages, int(args.get("page") or 1)))
            start_i = (page - 1) * page_size
            chunk = items[start_i : start_i + page_size]
            body_lines = []
            for idx_in_all, it in enumerate(chunk, start=start_i + 1):
                t_val = float(it.get("time") or 0.0)
                t_tag = f"[{format_clock_time(t_val)}] " if t_val > 0 else ""
                body_lines.append(f"{idx_in_all}. {t_tag}{it.get('sender_name', '某人')}: {it.get('content', '')}")
            nav_hint = (
                f"\n（还有更多，可传 page={page + 1} 继续翻，或传 mode='skim' 让子模型快速概括）"
                if page < total_pages
                else ""
            )
            return f"【合并转发 #{raw_ref} · 第 {page}/{total_pages} 页（共 {total} 条）】\n" + "\n".join(body_lines) + nav_hint

        if kind == "reply":
            target_seq = entry.get("target_seq")
            target_pid = str(entry.get("target_pid") or "")
            quoted_msg: Message | None = None
            if target_seq is not None:
                quoted_msg = db.get_message_by_seq(chat_id, int(target_seq))
            if quoted_msg is None and target_pid:
                quoted_msg = db.get_message_by_platform_id(chat_id, target_pid)

            if quoted_msg is None and target_pid:
                remote = await transport.get_message_by_id(target_pid)
                if remote is not None:
                    return (
                        f"【被引用原话 #{raw_ref}（来自平台更早记录，不在本地最近消息流）】\n"
                        f"{remote.get('sender_name', '某人')}: {remote.get('content', '')}"
                    )
                return f"这条被引用的原话（#{raw_ref}）太早了，本地和平台都翻不到了。"

            if quoted_msg is None:
                return f"没能定位到被引用的原话（#{raw_ref}）。"

            _nm, _na, eff_mid_msgs, eff_mid_age = _compute_effective_horizon(chat_id, ctx, now)
            dist = db.count_messages_after(chat_id, quoted_msg.seq)
            if dist > eff_mid_msgs or (now - quoted_msg.created_at) > eff_mid_age:
                return _FAR_HORIZON_REPLY

            if mode == "skim":
                around = db.get_messages_around_seq(chat_id, quoted_msg.seq, before=12, after=12)
                impression = await _skim_messages_with_subagent(chat_id, chat_name, around)
                if around:
                    ctx.record_observed(chat_id, quoted_msg.chat_type, around[0].seq, around[-1].seq, mode="skim")
                return f"【引用原话 #{raw_ref} 前后文速览（{format_relative_time(quoted_msg.created_at, now)}，共 {len(around)} 条）】\n{impression}"

            around = db.get_messages_around_seq(chat_id, quoted_msg.seq, before=5, after=5)
            if around:
                ctx.record_observed(chat_id, quoted_msg.chat_type, around[0].seq, around[-1].seq, mode="verbatim")
            rendered = _format_messages_verbatim(
                around,
                bot_cfg=cfg.bot,
                state=state,
                profiles=people_mgr,
                db=db,
                ctx=ctx,
                highlight_seq=quoted_msg.seq,
                now=now,
            )
            return f"【跳转查看引用原话 #{raw_ref} 前后文（>>> 为被引用句）】\n{rendered}"

        return f"不支持的引用类型: {kind}"

    # ------------------------------------------------------------------
    # Unified Core Tool: read_chat —— 合并 open_chat / scroll_up / skim_chat / inspect_ref / list_chats
    # ------------------------------------------------------------------
    async def handle_read_chat(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        action = str(args.get("action") or "open").strip().lower()
        if action in ("open", "view", "enter"):
            return await handle_open_chat(args, ctx)
        if action in ("up", "scroll_up", "scroll"):
            raw_steps = args.get("page") if args.get("page") is not None else args.get("steps")
            if raw_steps is None and str(args.get("target") or "").strip().isdigit():
                raw_steps = int(str(args["target"]).strip())
            return await handle_scroll_up(
                {"chat_id": args.get("chat_id"), "steps": raw_steps or 1},
                ctx,
            )
        if action == "skim":
            return await handle_skim_chat(
                {
                    "chat_id": args.get("chat_id"),
                    "target": args.get("target") or "earlier_unread",
                },
                ctx,
            )
        if action in ("ref", "inspect", "inspect_ref"):
            return await handle_inspect_ref(
                {
                    "ref": args.get("target") or args.get("ref") or "",
                    "mode": args.get("mode") or "browse",
                    "page": args.get("page") or 1,
                },
                ctx,
            )
        if action in ("list", "chats"):
            return await handle_list_chats(
                {"limit": args.get("page") or args.get("limit") or 20},
                ctx,
            )
        return f"不支持的 read_chat action: {action}（可选 open/up/skim/ref/list）。"

    broker.register_many(
        [
            ToolSpec(
                name="read_chat",
                description="读聊天(首群已自动预览免重复open): open切群/up翻屏/skim速览/ref看#f1#r1/list列表。",
                parameters={
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["open", "up", "skim", "ref", "list"]},
                        "chat_id": {"type": "string", "description": "会话ID/名"},
                        "target": {"type": "string", "description": "skim时间或f1/r1"},
                        "mode": {"type": "string", "enum": ["browse", "skim"]},
                        "page": {"type": "integer", "description": "屏数/页码/条数"},
                        "memo": {"type": "string"},
                        "think_next": {"type": "boolean"},
                    },
                    "required": ["action"],
                },
                handler=handle_read_chat,
                core=True,
            ),
            ToolSpec(
                name="glance_keyword",
                description="在会话最近消息里搜带关键词的片段。",
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string", "description": "默认当前会话"},
                        "keyword": {"type": "string", "description": "关键词"},
                    },
                    "required": ["keyword"],
                },
                handler=handle_glance_keyword,
                core=False,  # 下沉至 chat_extras 按需加载
            ),
            ToolSpec(
                name="send_message",
                description="单条或批量发消息(messages支持跨群/跨支线错峰发;回完带and_close=true)。",
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string"},
                        "text": {"type": "string"},
                        "reply_to": {"type": "string", "description": "引用mN或latest"},
                        "messages": {
                            "type": "array",
                            "description": "批量包:[{chat_id,text,reply_to,react}]",
                            "items": {"type": "object"},
                        },
                        "force": {"type": "boolean"},
                        "enter_active": {"type": "boolean"},
                        "and_close": {"type": "boolean", "description": "发完收尾"},
                        "next_mode": {"type": "string"},
                        "session_vibe": {"type": "string"},
                        "notes": {"type": "object", "description": "同close_session.notes"},
                        "memo": {"type": "string"},
                        "think_next": {"type": "boolean"},
                    },
                },
                handler=handle_send_message,
                core=True,
            ),
            ToolSpec(
                name="react_or_poke",
                description="给最新消息贴表情或戳一戳某人。",
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string", "description": "目标会话"},
                        "action": {"type": "string", "enum": ["poke", "react"]},
                        "target_name": {"type": "string", "description": "poke 目标昵称"},
                        "emoji_id": {"type": "string", "description": "react 表情ID"},
                    },
                    "required": ["action"],
                },
                handler=handle_react_or_poke,
                core=False,  # 下沉至 chat_extras 按需加载
            ),
            ToolSpec(
                name="listen_chat",
                description="仅私聊1v1或群内明确追问时停在原地等回复(普通群聊优先send_message批量发完收尾)。",
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string"},
                        "max_wait_sec": {"type": "number"},
                        "enter_active": {"type": "boolean"},
                        "memo": {"type": "string"},
                        "think_next": {"type": "boolean"},
                    },
                },
                handler=handle_listen_chat,
                core=True,
            ),
            ToolSpec(
                name="close_session",
                description="结束本轮(纯潜水memo可留空;react贴表情/poke;notes可顺手维护中期记忆池)。",
                parameters={
                    "type": "object",
                    "properties": {
                        "short_term_memo": {"type": "string", "description": "可选简短备忘"},
                        "mood": {"type": "string"},
                        "session_vibe": {
                            "type": "string",
                            "enum": ["great", "good", "neutral", "boring", "annoying"],
                        },
                        "next_mode": {
                            "type": "string",
                            "enum": ["rest", "active_soon", "active", "sleep"],
                        },
                        "react": {"type": "string", "description": "贴表情(赞/笑哭/ID)或poke"},
                        "notes": {
                            "type": "object",
                            "description": "中期池:{add:[{text,priority(low/mid/high),people,delay_minutes,replace}],boost:[id],drop:[id]}",
                        },
                    },
                },
                handler=handle_close_session,
                core=True,
            ),
        ]
    )
    # 零 Schema 成本兼容旧工具名，确保旧习惯与全部测试平滑执行
    broker.register_compat_handler("open_chat", handle_open_chat)
    broker.register_compat_handler("scroll_up", handle_scroll_up)
    broker.register_compat_handler("skim_chat", handle_skim_chat)
    broker.register_compat_handler("inspect_ref", handle_inspect_ref)
    broker.register_compat_handler("list_chats", handle_list_chats)
