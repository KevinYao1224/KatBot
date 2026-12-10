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
import unicodedata
from typing import TYPE_CHECKING, Any

from ..bus import AsyncEventBus
from ..config import HorizonConfig, KatBotConfig
from ..llm.base import BaseLLMClient
from ..llm.thinking import resolve_subtask_thinking
from ..store.db import KatBotDB
from ..store.models import Message
from ..transport.base import BaseTransport
from ..transport.outbox import OutboxItem, PacedOutbox
from ..transport.qq_faces import resolve_qq_face_id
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
_SKIM_REFUSED = "现在精力实在不太够，懒得细扫前面那一大堆记录了，等缓过来再看吧。"
_SKIM_FAILED = "这次速览没能生成印象，可以稍后再试。"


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


def _resolve_quick_emoji_id(raw: str) -> str | None:
    """将常见表情别名、240+ QQ 系统小黄脸中文名、单个 Emoji 字符或数字 ID 解析为 OneBot emoji_id。"""
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    # 兼容模型偶发写成 "加油:昵称" 或 "[表情:捂脸]"
    if ":" in cleaned and not cleaned.lower().startswith(("[表情:", "表情:")):
        cleaned = cleaned.split(":", 1)[0].strip()
    if cleaned.isascii() and cleaned.isdecimal():
        return cleaned
    mapped = _QUICK_EMOJI_ALIASES.get(cleaned.lower())
    if mapped:
        return mapped
    face_id = resolve_qq_face_id(cleaned)
    if face_id is not None:
        return str(face_id)
    emoji = cleaned.removesuffix("\ufe0f")
    if len(emoji) == 1 and ord(emoji) >= 0x2600 and unicodedata.category(emoji) in ("So", "Sk"):
        return str(ord(emoji))
    return None


def _get_local_quote(db: KatBotDB, source: Message) -> Message | None:
    """仅接受能在同一会话消息流中定位、且确实早于回复的引用。"""
    meta = source.raw.get("_katbot_meta") if isinstance(source.raw, dict) else None
    pid = str(meta.get("reply_to_pid") or "").strip() if isinstance(meta, dict) else ""
    if source.reply_to_seq is not None:
        quoted = db.get_message_by_seq(source.chat_id, source.reply_to_seq)
    elif pid:
        quoted = db.get_message_by_platform_id(source.chat_id, pid)
    else:
        return None
    if (
        quoted is None
        or quoted.chat_id != source.chat_id
        or quoted.seq >= source.seq
        or not 0 < quoted.created_at <= source.created_at
        or (pid and quoted.platform_msg_id != pid)
    ):
        return None
    return quoted


def _within_quote_horizon(
    db: KatBotDB, message: Message, now: float, max_messages: int, max_age: float
) -> bool:
    return (
        0 <= now - message.created_at <= max_age
        and message.seq >= db.get_seq_offset_from_latest(message.chat_id, max_messages)
    )


def _poke_target_name(raw_react: str) -> tuple[bool, str | None]:
    action, sep, name = raw_react.replace("：", ":", 1).partition(":")
    is_poke = action.strip().lower() in ("poke", "戳")
    return is_poke, name.strip() if is_poke and sep else None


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
    horizon: HorizonConfig | None = None,
    max_line_chars: int | None = None,
    clipped_messages: set[int] | None = None,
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
        old_handle_count = len(ctx.ref_handles) if max_line_chars is not None and ctx is not None else 0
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
            if db is not None and horizon is not None:
                candidate = _get_local_quote(db, m)
                if candidate is not None and _within_quote_horizon(
                    db, candidate, current, horizon.mid_max_messages, horizon.mid_max_age_sec
                ):
                    quoted = candidate
            handle_part = ""
            if ctx is not None:
                h = ctx.register_ref(
                    "reply",
                    f"{m.chat_id}:{m.seq}",
                    {"chat_id": m.chat_id, "source_seq": m.seq},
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
        forward_tags: list[str] = []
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
                if max_line_chars is not None:
                    forward_tags.append(tagged)
                    continue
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
                {"chat_id": m.chat_id, "seq": m.seq},
            )
            msg_handle_tag = f"[{mh}] "

        mark = ">>> " if (highlight_seq is not None and m.seq == highlight_seq) else ""
        prefix = f"{mark}{msg_handle_tag}[{clock}{age_hint}] {speaker}{at_tag}: {reply_prefix}"
        if max_line_chars is not None:
            suffix = f" {' '.join(forward_tags)}" if forward_tags else ""
            content_budget = max_line_chars - len(prefix) - len(suffix)
            if content_budget < 0 or (len(content_txt) > content_budget and content_budget < 2):
                if ctx is not None:
                    ctx.discard_refs_after(old_handle_count)
                continue
            if len(content_txt) > content_budget:
                content_txt = content_txt[:content_budget - 1] + "…"
                if clipped_messages is not None:
                    clipped_messages.add(m.seq)
            content_txt += suffix
        lines.append(prefix + content_txt)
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
        """若模型显式请求 enter_active=true 且当前尚非 ACTIVE，则尝试切入活跃连聊并同步升级 ctx.policy 与本轮配额。"""
        if not requested or ctx.session_active_mode or state is None:
            return ""
        upgraded = state.elevate_session_to_active(is_admin_wake=ctx.is_admin_wake)
        if upgraded is None:
            return "（当前 Token 精力告急，暂不允许切入 ACTIVE 连聊，请简短收尾或直接潜水）"
        ctx.session_active_mode = True
        ctx.policy = upgraded.policy
        ctx.max_messages_override = upgraded.max_messages
        ctx.max_steps_override = upgraded.max_steps
        ctx.max_duration_override = upgraded.max_duration
        return f"（已主动进入 ACTIVE 活跃连聊模式，本轮连续发言上限升级为 {upgraded.max_messages} 条）"

    def _resolve_send_caps(ctx: ToolExecutionContext) -> tuple[int, int]:
        """v1.12.0 统一解析 (per_chat_cap, total_cap)，单发与批量发信共用完全相同的配额口径。"""
        if ctx.policy is not None:
            per_chat = ctx.policy.per_chat_max_messages
            total = ctx.policy.total_max_messages
            # 若调用方/单测手动覆写了 ctx.max_messages_override，尊重显式覆写
            if ctx.max_messages_override is not None and ctx.max_messages_override != per_chat:
                per_chat = int(ctx.max_messages_override)
                if per_chat <= 0:
                    return 0, 0
                if ctx.session_active_mode or per_chat < int(cfg.session.max_messages_sent):
                    total = per_chat
                else:
                    total = max(per_chat, int(cfg.session.rest_batch_max_messages or per_chat))
            return per_chat, total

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
            return 0, 0
        if ctx.session_active_mode:
            return base_per_chat, base_per_chat
        if ctx.max_messages_override is not None and ctx.max_messages_override < default_rest_cap:
            return base_per_chat, base_per_chat
        total = max(base_per_chat, int(cfg.session.rest_batch_max_messages or base_per_chat))
        return base_per_chat, total

    def _default_close_next_mode(ctx: ToolExecutionContext, *, enter_active: bool = False) -> str:
        if enter_active or ctx.session_active_mode:
            return "active"
        if ctx.policy is not None:
            return ctx.policy.default_next_mode
        return "rest"

    async def _skim_transcript(text: str, ctx: ToolExecutionContext) -> tuple[str | None, str]:
        skim_system = (
            prompts.render("skim_subagent", {"bot_name": cfg.bot.name})
            if prompts is not None
            else _SKIM_SUBAGENT_PROMPT
        )
        skim_level, skim_scene = resolve_subtask_thinking(cfg.thinking, "skim")
        resp = await llm.chat_safe(
            [
                {"role": "system", "content": skim_system},
                {"role": "user", "content": text},
            ],
            role="skim",
            temperature=0.4,
            max_tokens=300,
            thinking_level=skim_level,
            usage_meta={
                "session_id": ctx.session_id,
                "thinking_level": skim_level,
                "thinking_scene": skim_scene,
                "thinking_enabled": skim_level != "off",
            },
        )
        impression = (resp.content or "").strip()
        if not impression or resp.finish_reason != "stop" or resp.tool_calls:
            return None, _SKIM_FAILED
        return impression, ""

    def _observe(
        ctx: ToolExecutionContext,
        messages: list[Message],
        *,
        mode: str = "verbatim",
        contiguous: bool = True,
        advance: bool = False,
        visit: tuple[str, str] | None = None,
    ) -> None:
        def commit() -> None:
            if advance:
                db.advance_read_cursor(messages[-1].chat_id, messages[-1].seq)
            if visit is not None:
                cid, kind = visit
                if cid not in ctx.visited_chat_ids:
                    ctx.visited_chat_ids.append(cid)
                if state is not None and kind == "group":
                    state.record_chat_visit(cid)

        ctx.stage_observation(
            messages, mode=mode, contiguous=contiguous,
            on_delivered=commit if advance or visit is not None else None,
        )

    async def _skim_messages_with_subagent(
        chat_id: str, chat_name: str, msgs: list[Message], ctx: ToolExecutionContext
    ) -> tuple[str | None, str]:
        start_seq, end_seq = msgs[0].seq, msgs[-1].seq
        # An endpoint cache entry represents the whole chat range, never a sparse subset.
        whole_range = len(msgs) == end_seq - start_seq + 1 or len(
            db.get_messages_range(chat_id, start_seq, end_seq, limit=len(msgs) + 1)
        ) == len(msgs)
        cached = db.get_skim_cache(chat_id, start_seq, end_seq) if whole_range else None
        if cached:
            return cached, ""
        if state is not None and not state.allow_skim_llm():
            return None, _SKIM_REFUSED
        raw_transcript = _format_messages_verbatim(msgs, bot_cfg=cfg.bot, state=state, profiles=people_mgr)
        impression, reason = await _skim_transcript(
            f"以下是【{chat_name}】的一段历史聊天记录（共 {len(msgs)} 条）：\n\n{raw_transcript}", ctx
        )
        if impression is not None and whole_range:
            db.set_skim_cache(chat_id, start_seq, end_seq, impression)
        return impression, reason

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
            outbox.cancel_chat(chat_id, reason="superseded", keep_session_id=ctx.session_id)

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
            _observe(ctx, [], visit=(chat_id, chat_type))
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
        ctx.focus_chat_id = chat_id
        ctx.focus_chat_type = chat_type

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
            horizon=cfg.horizon,
        )
        briefs = ""
        if people_mgr is not None:
            speaker_ids = [m.sender_id for m in reversed(latest_msgs) if not m.is_self]
            brief_txt = people_mgr.format_briefs_for_speakers(speaker_ids)
            if brief_txt:
                briefs = f"\n\n{brief_txt}"
        _observe(ctx, latest_msgs, advance=True, visit=(chat_id, chat_type))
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
        _observe(ctx, older)
        return f"往上翻了一屏（{len(older)} 条更早消息）：\n{_format_messages_verbatim(older, bot_cfg=cfg.bot, state=state, profiles=people_mgr, db=db, ctx=ctx, now=now, include_msg_handles=True, horizon=cfg.horizon)}"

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
        target = str(args.get("target") or "earlier_unread").strip()
        now = time.time()
        _near_m, _near_a, eff_mid_msgs, eff_mid_age = _compute_effective_horizon(
            chat_id, ctx, now
        )

        vp = None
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

        impression, reason = await _skim_messages_with_subagent(chat_id, chat_name, msgs, ctx)
        if impression is None:
            return reason
        def consume_earlier_unread() -> None:
            if vp is not None:
                vp.earlier_unread_start_seq = 0
                vp.earlier_unread_end_seq = 0
                vp.wake_previewed = False

        ctx.stage_observation(
            msgs, mode="skim", contiguous=False,
            on_delivered=consume_earlier_unread if vp is not None else None,
        )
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
        _observe(ctx, hits, contiguous=False)
        return f"在最近聊天里扫到几条带 '{keyword}' 的片段：\n{_format_messages_verbatim(hits, bot_cfg=cfg.bot, state=state, profiles=people_mgr, now=now)}"

    # ------------------------------------------------------------------
    # Tool 5: send_message —— 单条或跨群/跨支线批量发消息（支持 #m 精确引用、PacedOutbox 延时错峰与 and_close）
    # ------------------------------------------------------------------
    def _resolve_outbound_chat(
        chat_ref: str, reply_to: str, ctx: ToolExecutionContext
    ) -> tuple[str | None, str]:
        handle_chat = ""
        ref_key = reply_to.removeprefix("#")
        if reply_to and ref_key.lower() != "latest":
            entry = ctx.ref_handles.get(ref_key)
            if entry is None or entry.get("kind") not in ("msg", "reply") or not entry.get("chat_id"):
                return None, f"无效的消息引用句柄 '{reply_to}'，请使用当前会话中的消息句柄或 latest。"
            handle_chat = entry["chat_id"]

        target = chat_ref or handle_chat or ctx.focus_chat_id
        if not target:
            return None, "请指定目标 chat_id。"
        if target.isascii() and target.isdecimal():
            chat_id = db.resolve_numeric_chat_id(target)
            if chat_id is None:
                return None, f"裸数字 '{target}' 没有唯一匹配的会话，请使用带前缀的精确 chat_id。"
        else:
            matches = db.find_exact_chat_ids(target)
            if len(matches) > 1:
                return None, f"会话名 '{target}' 有歧义，请使用精确 chat_id。"
            if not matches or (target.startswith(("group:", "private:")) and matches[0] != target):
                return None, f"没有精确匹配的会话 '{target}'，请使用 chat_id 或完整会话名。"
            chat_id = matches[0]
        if handle_chat and handle_chat != chat_id:
            return None, f"引用句柄 #{ref_key} 属于其他会话（{handle_chat}），与目标会话不匹配。"
        chat = db.get_chat(chat_id)
        if chat is not None and chat.status == "left":
            return None, f"你已经不在群【{chat.name}】里了，无法互动。"
        return chat_id, ""

    def _quote_from_ref(
        chat_id: str, entry: dict[str, Any], ctx: ToolExecutionContext, now: float
    ) -> tuple[Message, int, float] | None:
        if entry.get("chat_id") != chat_id:
            return None
        source = db.get_message_by_seq(chat_id, entry["source_seq"])
        if source is None:
            return None
        quoted = _get_local_quote(db, source)
        # 平台仅查到单条消息时，无法证明它距本会话最新消息有多少条；不回退到远端原文。
        if quoted is None:
            return None
        _, _, mid_messages, mid_age = _compute_effective_horizon(chat_id, ctx, now)
        if not 0 <= now - quoted.created_at <= mid_age:
            return None
        first_seq = db.get_seq_offset_from_latest(chat_id, mid_messages)
        return (quoted, first_seq, mid_age) if quoted.seq >= first_seq else None

    def _resolve_reply_message(
        chat_id: str, reply_to: str, ctx: ToolExecutionContext, *, require_pid: bool
    ) -> Message | None:
        ref_key = reply_to.removeprefix("#")
        if ref_key.lower() == "latest":
            return next(
                (m for m in reversed(db.get_latest_messages(chat_id, 10))
                 if not m.is_self and m.sender_id not in ("", "system")
                 and (not require_pid or m.platform_msg_id)),
                None,
            )
        entry = ctx.ref_handles.get(ref_key)
        if entry is None or entry.get("chat_id") != chat_id:
            return None
        if entry.get("kind") == "msg":
            message = db.get_message_by_seq(chat_id, entry["seq"])
        elif entry.get("kind") == "reply":
            quote = _quote_from_ref(chat_id, entry, ctx, time.time())
            message = quote[0] if quote else None
        else:
            return None
        return message if message is not None and (not require_pid or message.platform_msg_id) else None

    def _resolve_poke_target(
        chat_id: str, name: str | None, reply_to: str, ctx: ToolExecutionContext
    ) -> tuple[str, str, str]:
        if name is not None:
            if not name or reply_to:
                return "", "", "请只指定一个戳一戳目标：完整昵称、用户 ID 或消息句柄。"
            matches = db.find_exact_chat_speaker_ids(chat_id, name)
            if len(matches) > 1:
                return "", "", f"戳一戳目标 '{name}' 有歧义，请用用户 ID 或消息句柄。"
            if not matches:
                return "", "", f"本会话没有精确匹配的发言者 '{name}'。"
            uid = matches[0]
            return uid, name, ""
        message = _resolve_reply_message(chat_id, reply_to or "latest", ctx, require_pid=False)
        if message is None or message.is_self or message.sender_id in ("", "system", cfg.bot.self_id):
            return "", "", "找不到可戳一戳的指定发言者。"
        label = (
            people_mgr.get_canonical_name(message.sender_id, message.sender_name)
            if people_mgr is not None
            else message.sender_name
        )
        return message.sender_id, label, ""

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
        req_next_wake_hint = str(args.get("next_wake_hint") or "").strip()
        if not req_next_mode and (bool(args.get("enter_active", False)) or not req_next_wake_hint):
            req_next_mode = _default_close_next_mode(
                ctx, enter_active=bool(args.get("enter_active", False))
            )
        close_memo = str(args.get("short_term_memo") or "").strip() or default_memo
        ctx.should_close = True
        ctx.close_payload = {
            "short_term_memo": close_memo,
            "mood": mood_word,
            "session_vibe": vibe,
            "next_mode": req_next_mode,
            "next_wake_hint": req_next_wake_hint,
        }
        return req_next_mode or req_next_wake_hint or "rest"

    async def handle_send_message(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        raw_batch = args.get("messages")
        if isinstance(raw_batch, list) and len(raw_batch) > 0:
            return await _handle_send_message_batch(args, raw_batch, ctx)

        chat_ref = str(args.get("chat_id") or "").strip()
        reply_to_arg = str(args.get("reply_to") or "").strip()
        if not reply_to_arg and args.get("reply_to_latest"):
            reply_to_arg = "latest"
        text = str(args.get("text") or "").strip()
        if not text:
            return "发消息需要非空文本 text（或传入 messages 批量数组）。"
        chat_id, err = _resolve_outbound_chat(chat_ref, reply_to_arg, ctx)
        if err or not chat_id:
            return err or "未找到该会话。"

        reply = _resolve_reply_message(chat_id, reply_to_arg, ctx, require_pid=True) if reply_to_arg else None
        if reply_to_arg and reply is None:
            return "发送取消：找不到指定的可引用消息。"

        wants_active = bool(args.get("enter_active", False)) or (
            not ctx.session_active_mode
            and str(args.get("next_mode") or "").strip().lower() in ("active", "active_soon")
        )
        elevated_note = _maybe_elevate_active(ctx, wants_active)

        per_chat_cap, total_cap = _resolve_send_caps(ctx)
        if per_chat_cap <= 0 or total_cap <= 0:
            return "最近说话太密、社交电量已耗尽，本轮进入静默冷却，请直接调用 close_session 潜水。"
        if ctx.messages_sent_count >= total_cap:
            if ctx.session_active_mode:
                return (
                    f"本轮活跃连聊已发满 {total_cap} 条消息配额，请调用 close_session 收尾"
                    "（可设 next_mode='rest' 退出活跃期，或设 next_mode='active_soon' 歇十几秒再来一轮）。"
                )
            return (
                f"非活跃态本轮已发满 {total_cap} 条总消息配额。若打算收手请调用 close_session(next_mode='rest')；"
                "若真想进入活跃连聊多说几句，可在 send_message 或 listen_chat 时带 enter_active=true。"
            )
        if ctx.sent_count_by_chat.get(chat_id, 0) >= per_chat_cap:
            if ctx.session_active_mode:
                return (
                    f"本轮活跃连聊已发满 {per_chat_cap} 条消息配额，请调用 close_session 收尾"
                    "（可设 next_mode='rest' 退出活跃期，或设 next_mode='active_soon' 歇十几秒再来一轮）。"
                )
            return (
                f"非活跃态该会话已发满 {per_chat_cap} 条单群配额（跨群总配额 {ctx.messages_sent_count}/{total_cap}）。"
                "可顺手去其他群简短回一句或 close_session(next_mode='rest')；"
                "若真想在该群连续深聊，可带 enter_active=true。"
            )
        max_msgs = total_cap

        # 过时检查（Stale Check，宽松兜底）：仅在开启(>0)、未强制且无精确 reply_to 引用时防止极端刷屏答非所问
        vp = ctx.viewports.get(chat_id)
        force = bool(args.get("force", False))
        stale_thresh = int(cfg.session.stale_check_threshold or 0)
        if stale_thresh > 0 and vp is not None and not force and not reply_to_arg:
            new_cnt = db.count_messages_after(chat_id, vp.bottom_seq, exclude_self=True)
            if new_cnt >= stale_thresh:
                latest_fresh = db.get_latest_messages(chat_id, 6)
                vp.bottom_seq = latest_fresh[-1].seq
                _observe(ctx, latest_fresh, advance=True)
                return (
                    f"刚刚想发消息前，群里又突然刷了 {new_cnt} 条新消息，话题可能变了。"
                    f"先看看最新几句再决定要不要发（若确定仍要发可带 force=true）：\n"
                    f"{_format_messages_verbatim(latest_fresh, bot_cfg=cfg.bot, state=state, profiles=people_mgr, db=db, ctx=ctx, include_msg_handles=True, horizon=cfg.horizon)}"
                )

        # 连发多条短句时模拟真人打字停顿
        if ctx.last_send_ts > 0 and cfg.transport.send_interval_max_sec > 0:
            elapsed = time.time() - ctx.last_send_ts
            target_gap = random.uniform(
                cfg.transport.send_interval_min_sec, cfg.transport.send_interval_max_sec
            )
            if elapsed < target_gap:
                await asyncio.sleep(target_gap - elapsed)

        platform_msg_id = await transport.send_message(
            chat_id, text, reply_platform_msg_id=reply.platform_msg_id if reply else None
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
            ctx.touched_plan_ids.update(mut.touched_ids)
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

        return f"已发送给【{chat_name}】（本轮已发 {ctx.messages_sent_count}/{max_msgs} 条）。{elevated_note}{notes_note}"

    async def _handle_send_message_batch(
        args: dict[str, Any],
        raw_batch: list[Any],
        ctx: ToolExecutionContext,
    ) -> str:
        """v1.9.0 跨群/跨支线批量发信包：支持 text / react / #m 精确引用，交由 Plane 1 PacedOutbox 错峰发射。"""
        wants_active = bool(args.get("enter_active", False)) or (
            not ctx.session_active_mode
            and str(args.get("next_mode") or "").strip().lower() in ("active", "active_soon")
        )
        elevated_note = _maybe_elevate_active(ctx, wants_active)
        per_chat_cap, total_cap = _resolve_send_caps(ctx)
        if per_chat_cap <= 0 or total_cap <= 0:
            return "最近说话太密、社交电量已耗尽，本轮进入静默冷却，请直接调用 close_session 潜水。"

        default_chat_ref = str(args.get("chat_id") or "").strip()
        force = bool(args.get("force", False))
        planned_entries: list[tuple[OutboxItem, str]] = []
        skipped_notes: list[str] = []
        planned_per_chat: dict[str, int] = dict(ctx.sent_count_by_chat)
        planned_text_total = ctx.messages_sent_count
        planned_light_total = 0
        max_light_per_batch = 3
        total_cap_warned = False
        stale_thresh = int(cfg.session.stale_check_threshold or 0)
        stale_checked_counts: dict[str, int] = {}
        stale_warned_chats: set[str] = set()

        for entry in raw_batch:
            if not isinstance(entry, dict):
                continue
            reply_to = str(entry.get("reply_to") or "").strip()
            if not reply_to and entry.get("reply_to_latest"):
                reply_to = "latest"
            c_ref = str(entry.get("chat_id") or "").strip() or default_chat_ref
            chat_id, err = _resolve_outbound_chat(c_ref, reply_to, ctx)
            if not chat_id:
                skipped_notes.append(err)
                continue

            chat_info = db.get_chat(chat_id)
            chat_name = chat_info.name if chat_info else chat_id
            chat_type = (
                chat_info.chat_type
                if chat_info
                else ("group" if chat_id.startswith("group:") else "private")
            )
            vp = ctx.viewports.get(chat_id)
            # Outbox 基线取入队时的实时 seq，避免将思考期新消息重复计入延迟期刷屏计数
            base_seq = db.get_latest_seq(chat_id)

            raw_react = str(entry.get("react") or "").strip()
            text = str(entry.get("text") or "").strip()

            # 入队前宽松过时检查：仅针对无 reply_to 精确引用的普通文字插话；带引用或轻互动豁免
            if stale_thresh > 0 and not force and text and not reply_to and vp is not None:
                if chat_id not in stale_checked_counts:
                    stale_checked_counts[chat_id] = db.count_messages_after(
                        chat_id, vp.bottom_seq, exclude_self=True
                    )
                new_cnt = stale_checked_counts[chat_id]
                if new_cnt >= stale_thresh:
                    if chat_id not in stale_warned_chats:
                        stale_warned_chats.add(chat_id)
                        skipped_notes.append(
                            f"【{chat_name}】刚新刷 {new_cnt} 条消息已跳过无引用插话（可重看、带 reply_to 或 force=true）"
                        )
                    continue
            if raw_react and not text:
                if planned_light_total >= max_light_per_batch:
                    skipped_notes.append(f"轻互动达到单批上限({max_light_per_batch}次)跳过")
                    continue
                is_poke, target_name = _poke_target_name(raw_react)
                if is_poke:
                    target_uid, target_label, error = _resolve_poke_target(chat_id, target_name, reply_to, ctx)
                    if error:
                        skipped_notes.append(error)
                        continue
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
                        )
                    )
                    planned_light_total += 1
                else:
                    emoji_id = _resolve_quick_emoji_id(raw_react)
                    if emoji_id is None:
                        skipped_notes.append(f"无法识别互动 '{raw_react}'，请指定表情或 poke:完整昵称。")
                        continue
                    target = _resolve_reply_message(chat_id, reply_to or "latest", ctx, require_pid=True)
                    if target is None:
                        skipped_notes.append(f"【{chat_name}】未找到指定的可贴表情消息，跳过")
                        continue
                    planned_entries.append(
                        (
                            OutboxItem(
                                chat_id=chat_id,
                                chat_type=chat_type,
                                chat_name=chat_name,
                                kind="react",
                                reply_platform_msg_id=target.platform_msg_id,
                                target_user_id=target.sender_id,
                                target_user_name=target.sender_name,
                                target_snippet=target.content,
                                emoji_id=emoji_id,
                                base_seq=base_seq,
                                session_id=ctx.session_id,
                            ),
                            reply_to,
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

            reply = _resolve_reply_message(chat_id, reply_to, ctx, require_pid=True) if reply_to else None
            if reply_to and reply is None:
                skipped_notes.append(f"【{chat_name}】未找到指定的可引用消息，跳过")
                continue
            target = reply or _resolve_reply_message(chat_id, "latest", ctx, require_pid=False)
            planned_entries.append(
                (
                    OutboxItem(
                        chat_id=chat_id,
                        chat_type=chat_type,
                        chat_name=chat_name,
                        kind="message",
                        text=text,
                        reply_platform_msg_id=reply.platform_msg_id if reply else None,
                        target_user_id=target.sender_id if target else "",
                        target_user_name=target.sender_name if target else "",
                        target_snippet=target.content if target else "",
                        base_seq=base_seq,
                        session_id=ctx.session_id,
                    ),
                    reply_to,
                )
            )
            planned_text_total += 1
            planned_per_chat[chat_id] = planned_per_chat.get(chat_id, 0) + 1

        planned_items = [it for it, _ in planned_entries]
        if not planned_items:
            detail = "；".join(skipped_notes) if skipped_notes else "批量包里没有可执行的有效消息或轻互动。"
            return f"未发送任何消息：{detail}"

        # 若批量包实际仅含 1 条文本消息且无 Outbox，走即时发送保零延迟
        if len(planned_entries) == 1 and planned_entries[0][0].kind == "message" and outbox is None:
            single, single_reply_to = planned_entries[0]
            result = await handle_send_message(
                {
                    "chat_id": single.chat_id,
                    "text": single.text,
                    "reply_to": single_reply_to,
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
            return f"{result}（注：{'；'.join(skipped_notes)}）" if skipped_notes else result

        # 有 PacedOutbox 且 >=2 条：交由 Plane 1 异步拟人错峰发射；否则同步即时执行
        if outbox is not None and len(planned_items) >= 2:
            enqueued = outbox.enqueue_batch(
                planned_items, on_message_delivered=ctx.confirmed_outbox_messages.append
            )
            text_items = [it for it in planned_items if it.kind == "message"]
            ctx.messages_sent_count += len(text_items)
            ctx.outbox_scheduled_count += enqueued
            for it in text_items:
                ctx.sent_count_by_chat[it.chat_id] = ctx.sent_count_by_chat.get(it.chat_id, 0) + 1
                ctx.outbox_queued_messages.append(
                    Message(
                        chat_id=it.chat_id,
                        chat_type=it.chat_type,
                        sender_id=cfg.bot.self_id,
                        sender_name=cfg.bot.name,
                        content=it.text,
                        is_self=True,
                        created_at=time.time(),
                    )
                )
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
            ctx.touched_plan_ids.update(mut.touched_ids)
            if mut.has_changes:
                notes_note = f"（中期记忆池：{mut.format_brief()}）"

        if bool(args.get("and_close", False)):
            chats_desc = "、".join(dict.fromkeys(it.chat_name for it in planned_items))
            req_next_mode = _apply_send_and_close(
                args, ctx, f"批量回复了【{chats_desc}】共 {len(planned_items)} 条动作后自然收尾。"
            )
            return f"{summary_txt}并已同步收尾（next_mode={req_next_mode}）。{elevated_note}{notes_note}"
        return f"{summary_txt}{elevated_note}{notes_note}"

    # ------------------------------------------------------------------
    # Tool 6: react_or_poke —— 轻量非文字互动（贴表情 / 戳一戳）
    # ------------------------------------------------------------------
    async def handle_react_or_poke(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        reply_to = str(args.get("reply_to") or "").strip()
        chat_ref = str(args.get("chat_id") or "").strip()
        chat_id, err = _resolve_outbound_chat(chat_ref, reply_to, ctx)
        if not chat_id:
            return f"互动取消：{err}"
        action = str(args.get("action") or "poke").strip().lower()
        target_name = args.get("target_name")
        if action not in ("poke", "react"):
            return f"不支持的互动 '{action}'。"

        if action == "react":
            if target_name is not None:
                return "贴表情请指定消息句柄或 latest，而不是昵称。"
            emoji_id = _resolve_quick_emoji_id(str(args.get("emoji_id") or "128077"))
            if emoji_id is None:
                return "无法识别指定的表情。"
            target = _resolve_reply_message(chat_id, reply_to or "latest", ctx, require_pid=True)
            if target is None:
                return "找不到指定的可贴表情消息。"
            ok = await transport.react_emoji(target.platform_msg_id, emoji_id)
            if ok:
                ctx.light_interactions.append(
                    {
                        "chat_id": chat_id,
                        "target_user_id": target.sender_id,
                        "kind": "react",
                        "summary": f"给「{target.content[:16]}」贴了个表情",
                    }
                )
            return "已经给那条消息贴了个表情。" if ok else "贴表情没成功，可能当前平台不支持。"

        target_uid, target_label, error = _resolve_poke_target(
            chat_id, str(target_name).strip() if target_name is not None else None, reply_to, ctx
        )
        if error:
            return error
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
            if ctx.policy is not None:
                listen_limit_opt = (
                    ctx.policy.max_listen_private if is_private else ctx.policy.max_listen_group
                )
                listen_limit = -1 if listen_limit_opt is None else int(listen_limit_opt)
            else:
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

        wants_active = bool(args.get("enter_active", False)) or (
            not ctx.session_active_mode
            and str(args.get("next_mode") or "").strip().lower() in ("active", "active_soon")
        )
        elevated_note = _maybe_elevate_active(ctx, wants_active)
        raw_wait = float(args.get("max_wait_sec") or cfg.session.default_listen_wait_sec)
        wait_sec = max(3.0, min(cfg.session.max_listen_wait_sec, raw_wait))

        vp = ctx.viewports.get(chat_id)
        after_seq = vp.bottom_seq if vp is not None else db.get_read_cursor(chat_id)
        chat_info = db.get_chat(chat_id)
        chat_type = chat_info.chat_type if chat_info else "group"
        chat_name = chat_info.name if chat_info else chat_id

        def show_messages(messages: list[Message], heading: str) -> str:
            bottom = messages[-1].seq
            if vp is not None:
                vp.bottom_seq = max(vp.bottom_seq, bottom)
            else:
                ctx.viewports[chat_id] = ChatViewport(chat_id, chat_type, messages[0].seq, bottom)
            ctx.focus_chat_id = chat_id
            ctx.focus_chat_type = chat_type
            _observe(ctx, messages, contiguous=False, advance=True, visit=(chat_id, chat_type))
            body = _format_messages_verbatim(
                messages, bot_cfg=cfg.bot, state=state, profiles=people_mgr, db=db,
                ctx=ctx, include_msg_handles=True, horizon=cfg.horizon,
            )
            return f"【{chat_name}】{heading}：{elevated_note}\n{body}"

        # 若在调用 listen_chat 前瞬间就已经有新消息进来，立刻返回（仍计入本轨一次防逐条轮询退化）
        already_new = [m for m in db.get_messages_after(chat_id, after_seq, limit=20) if not m.is_self]
        if already_new:
            _charge_listen_call()
            return show_messages(already_new, f"刚进来 {len(already_new)} 条新消息")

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

        return show_messages(fresh, f"收到 {len(fresh)} 条新消息")

    # ------------------------------------------------------------------
    # Tool 8: close_session —— 主动退出本次清醒周期（v1.8.2：备忘可选 + 支持 1 步顺手贴表情/回戳）
    # ------------------------------------------------------------------
    async def handle_close_session(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        react_note = ""
        raw_react = str(args.get("react") or "").strip()
        if raw_react:
            is_poke, target_name = _poke_target_name(raw_react)
            r_msg = await handle_react_or_poke(
                {
                    "chat_id": args.get("chat_id"),
                    "reply_to": args.get("reply_to"),
                    "action": "poke" if is_poke else "react",
                    "target_name": target_name,
                    "emoji_id": raw_react,
                },
                ctx,
            )
            react_note = f"（顺手轻互动：{r_msg}）"

        notes_note = ""
        if args.get("notes") and state is not None:
            mut = await state.apply_midterm_notes_async(args.get("notes"), chat_id=ctx.focus_chat_id)
            ctx.touched_plan_ids.update(mut.touched_ids)
            if mut.has_changes:
                notes_note = f"（中期记忆池：{mut.format_brief()}）"

        req_next_mode = str(args.get("next_mode") or "").strip()
        req_next_wake_hint = str(args.get("next_wake_hint") or "").strip()
        if not req_next_mode and not req_next_wake_hint:
            req_next_mode = _default_close_next_mode(ctx)
        ctx.should_close = True
        ctx.close_payload = {
            "short_term_memo": str(args.get("short_term_memo") or "").strip(),
            "mood": str(args.get("mood") or "").strip(),
            "session_vibe": str(args.get("session_vibe") or "neutral").strip().lower(),
            "next_mode": req_next_mode,
            "next_wake_hint": req_next_wake_hint,
        }
        return f"本次清醒周期已收尾，状态已交接，准备按你指定的节律进入下一阶段。{react_note}{notes_note}"

    # ------------------------------------------------------------------
    # Tool 9: list_chats —— 翻看自己当前所在的活跃群聊与最近私聊通讯录（顺手附带各会话最后 1-2 条消息预览）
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
            tail_msgs = db.get_latest_messages(c.chat_id, 2)
            tail_parts: list[str] = []
            for tm in tail_msgs:
                if tm.is_self:
                    sp = "你"
                elif state is not None:
                    sp = state.get_canonical_name(tm.sender_id, tm.sender_name)
                elif people_mgr is not None:
                    sp = people_mgr.get_canonical_name(tm.sender_id, tm.sender_name)
                else:
                    sp = tm.sender_name
                snip = " ".join((tm.content or "").strip().split())
                if not snip:
                    continue
                if len(snip) > 26:
                    snip = snip[:25].rstrip() + "…"
                tail_parts.append(f"{sp}「{snip}」")
            tail_tag = (" | 最新: " + " / ".join(tail_parts)) if tail_parts else ""
            lines.append(
                f"- [{kind}] {c.name} ({c.chat_id}){u_tag} · 最近活跃 {format_relative_time(c.last_active_at, now)}{tail_tag}"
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
                    return _SKIM_REFUSED
                lines_for_skim = [
                    f"[{format_clock_time(float(it.get('time') or now))}] {it.get('sender_name', '某人')}: {it.get('content', '')}"
                    for it in items[:80]
                ]
                summary, reason = await _skim_transcript(
                    f"以下是【{chat_name}】里的一份合并转发记录（共 {total} 条，以下截取前 {len(lines_for_skim)} 条）：\n\n"
                    + "\n".join(lines_for_skim),
                    ctx,
                )
                if summary is None:
                    return reason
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
            quote = _quote_from_ref(chat_id, entry, ctx, now)
            if quote is None:
                return f"无法确认这条引用原话（#{raw_ref}）仍在本会话可翻阅范围内。"

            quoted_msg, first_seq, mid_age = quote
            side_count = 12 if mode == "skim" else 5
            around: list[Message] = []
            for message in db.get_messages_around_seq(
                chat_id, quoted_msg.seq, before=side_count, after=side_count
            ):
                if message.seq >= first_seq and 0 <= now - message.created_at <= mid_age:
                    around.append(message)
                elif message.seq < quoted_msg.seq:
                    around.clear()
                else:
                    break
            if mode == "skim":
                impression, reason = await _skim_messages_with_subagent(chat_id, chat_name, around, ctx)
                if impression is None:
                    return reason
                _observe(ctx, around, mode="skim")
                return f"【引用原话 #{raw_ref} 前后文速览（{format_relative_time(quoted_msg.created_at, now)}，共 {len(around)} 条）】\n{impression}"

            _observe(ctx, around)
            rendered = _format_messages_verbatim(
                around,
                bot_cfg=cfg.bot,
                state=state,
                profiles=people_mgr,
                db=db,
                ctx=ctx,
                highlight_seq=quoted_msg.seq,
                now=now,
                horizon=cfg.horizon,
            )
            return f"【跳转查看引用原话 #{raw_ref} 前后文（>>> 为被引用句）】\n{rendered}"

        return f"不支持的引用类型: {kind}"

    # ------------------------------------------------------------------
    # Unified Core Tool: read_chat —— 合并 open_chat / scroll_up / skim_chat / inspect_ref / list_chats（支持 chat_ids 批量并发读）
    # ------------------------------------------------------------------
    def _extract_batch_chat_refs(args: dict[str, Any]) -> list[str]:
        raw_many = args.get("chat_ids")
        refs: list[str] = []
        if isinstance(raw_many, list):
            for x in raw_many:
                s = str(x or "").strip()
                if s:
                    refs.append(s)
        elif isinstance(raw_many, str) and raw_many.strip():
            for seg in raw_many.replace("，", ",").split(","):
                s = seg.strip()
                if s:
                    refs.append(s)
        raw_one = args.get("chat_id")
        if isinstance(raw_one, list):
            for x in raw_one:
                s = str(x or "").strip()
                if s:
                    refs.append(s)
        elif isinstance(raw_one, str) and raw_one.strip():
            refs.append(raw_one.strip())
        # 去重保序，单批上限 5 个会话防止上下文膨胀
        return list(dict.fromkeys(refs))[:5]

    async def handle_read_chat(args: dict[str, Any], ctx: ToolExecutionContext) -> str:
        action = str(args.get("action") or "open").strip().lower()
        batch_refs = _extract_batch_chat_refs(args)

        if action in ("open", "view", "enter"):
            if len(batch_refs) > 1:
                parts = [await handle_open_chat({**args, "chat_id": ref}, ctx) for ref in batch_refs]
                return "\n\n".join(parts)
            single_args = {**args, "chat_id": batch_refs[0]} if batch_refs else args
            return await handle_open_chat(single_args, ctx)

        if action in ("up", "scroll_up", "scroll"):
            raw_steps = args.get("page") if args.get("page") is not None else args.get("steps")
            if raw_steps is None and str(args.get("target") or "").strip().isdigit():
                raw_steps = int(str(args["target"]).strip())
            if len(batch_refs) > 1:
                parts: list[str] = []
                for ref in batch_refs:
                    res = await handle_scroll_up({"chat_id": ref, "steps": raw_steps or 1}, ctx)
                    parts.append(f"【{ref}】\n{res}")
                return "\n\n".join(parts)
            return await handle_scroll_up(
                {"chat_id": batch_refs[0] if batch_refs else args.get("chat_id"), "steps": raw_steps or 1},
                ctx,
            )

        if action == "skim":
            target = args.get("target") or "earlier_unread"
            if len(batch_refs) > 1:
                # 并发调用各群 Skim Subagent，大幅降低多群速览延迟
                results = await asyncio.gather(
                    *(
                        handle_skim_chat({"chat_id": ref, "target": target}, ctx)
                        for ref in batch_refs
                    )
                )
                return "\n\n".join(results)
            return await handle_skim_chat(
                {
                    "chat_id": batch_refs[0] if batch_refs else args.get("chat_id"),
                    "target": target,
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
                description=(
                    "查看 QQ 群聊或私聊记录，支持用 chat_ids 一次批量读取多个会话。"
                    "醒来时已自动预览的会话无需重复 open。"
                    "action 含义：open=打开会话看底部最新几条原话；up=向上翻一屏前情；"
                    "skim=由速览子模型概括前面积压未读或某时间段；ref=查看合并转发(#f1)或引用原话(#r1)；"
                    "list=查看活跃会话通讯录及各自最新两句预览。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["open", "up", "skim", "ref", "list"],
                            "description": "操作类型：open / up / skim / ref / list",
                        },
                        "chat_id": {
                            "type": "string",
                            "description": "单个目标会话 ID（如 group:12345 / private:67890）或会话名；省略时默认当前聚焦会话",
                        },
                        "chat_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "可选：批量读取多个会话（最多 5 个，支持 open / up / skim）",
                        },
                        "target": {
                            "type": "string",
                            "description": "action='skim' 时填 'earlier_unread' 或相对时间如 '30分钟前'/'昨晚'；action='ref' 时填句柄如 'f1'/'r1'",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["browse", "skim"],
                            "description": "仅 action='ref' 生效：browse=逐条翻看，skim=速览概括",
                        },
                        "page": {
                            "type": "integer",
                            "description": "up 时为向上翻屏次数(1-5)；ref 合并转发时为页码；list 时为返回条数上限",
                        },
                        "memo": {
                            "type": "string",
                            "description": "可选的本轮备忘；旧记录压缩时可能保留为未核实线索，不会传给下次醒来",
                        },
                    },
                    "required": ["action"],
                },
                handler=handle_read_chat,
                core=True,
            ),
            ToolSpec(
                name="glance_keyword",
                description=(
                    "在指定会话的近中景聊天记录里按关键词快速定位片段。"
                    "适合突然想起群里刚聊过某个词、想确认是谁提的或上下文在哪，而不想一页页往上翻屏时使用。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string", "description": "目标会话 ID 或唯一会话名，省略默认当前聚焦会话"},
                        "keyword": {"type": "string", "description": "要搜索的关键词或短语"},
                    },
                    "required": ["keyword"],
                },
                handler=handle_glance_keyword,
                core=True,
            ),
            ToolSpec(
                name="send_message",
                description=(
                    "向 QQ 群聊或私聊发送消息（唯一能真正把话发出去的方式，普通文本输出仅是内心想法）。\n"
                    "- 单句发送：直接填 chat_id + text（正文中写 `[表情:笑哭]` / `[表情:doge]` / `[表情:捂脸]` 等可发出原生 QQ 小黄脸）；\n"
                    "- 同群连发 2-3 条自然短句、跨群错峰回复或混排贴表情/戳一戳：用 messages 数组一次打包，系统会按拟人节奏错峰发送；跨支线回复可填 reply_to='mN' 精确引用；\n"
                    "- 发完即结束本轮：直接设 and_close=true（可同时附带 session_vibe、next_mode 与 notes），省去额外一步 close_session。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {
                            "type": "string",
                            "description": "目标会话精确 ID（如 group:12345 / private:67890）或唯一完整会话名",
                        },
                        "text": {
                            "type": "string",
                            "description": "单条发送的消息正文（口语化短句；使用 messages 批量包时可省略）",
                        },
                        "reply_to": {
                            "type": "string",
                            "description": "可选：精确引用目标消息句柄（如 'm2' / 'r1' / 'latest'）",
                        },
                        "messages": {
                            "type": "array",
                            "description": "批量发信包：可放同群 2-3 条连发短句、跨群回复或纯轻互动（纯 react/poke 不占文字配额）",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "chat_id": {"type": "string", "description": "该条目标会话 ID"},
                                    "text": {"type": "string", "description": "文字内容（纯轻互动时省略）"},
                                    "reply_to": {"type": "string", "description": "可选消息句柄 mN / rN / latest"},
                                    "react": {"type": "string", "description": "纯轻互动：表情别名(赞/笑哭/狗头等)、Emoji ID 或 'poke:昵称'"},
                                },
                            },
                        },
                        "force": {
                            "type": "boolean",
                            "description": "遇群聊突然刷屏被过时检查拦截后，确认仍要强发时设为 true",
                        },
                        "enter_active": {
                            "type": "boolean",
                            "description": "休息期撞上聊在兴头的话题时设为 true，立即切入 ACTIVE 活跃连聊并提升本轮配额",
                        },
                        "and_close": {
                            "type": "boolean",
                            "description": "设为 true 表示发完这批消息直接结束本次清醒周期并完成状态交接",
                        },
                        "next_mode": {
                            "type": "string",
                            "enum": ["active", "active_soon", "rest", "sleep"],
                            "description": "配合 and_close=true（可省略）：省略时自动维持当前节律（活跃波次内继续在线接下一茬，休息期继续休息）；仅在活跃期聊尽兴想提前下线时显式填 rest，休息期想留下来连聊填 active",
                        },
                        "session_vibe": {
                            "type": "string",
                            "enum": ["great", "good", "neutral", "boring", "annoying"],
                            "description": "配合 and_close=true：对本轮聊天氛围的主观感受，会影响后续心情",
                        },
                        "notes": {
                            "type": "object",
                            "description": "维护中期记忆池与人物印象：{add:[{text,priority('low'|'mid'|'high'),people:[称呼],delay_minutes,replace}], ping:[id](轻续命), promote:[id](转长期并移出), drop:[id], people:[{name,imp,aff}]}",
                        },
                        "memo": {
                            "type": "string",
                            "description": "可选的本轮备忘；旧记录压缩时可能保留为未核实线索，不是交接备忘",
                        },
                        "short_term_memo": {
                            "type": "string",
                            "description": "配合 and_close=true（可省略）：给下次醒来留 1-2 句已发生的互动要点",
                        },
                    },
                },
                handler=handle_send_message,
                core=True,
            ),
            ToolSpec(
                name="react_or_poke",
                description=(
                    "发起一次轻量非文字互动：给某条消息贴表情回应，或轻轻戳一戳某位群友（不消耗发言字数配额）。"
                    "如果发消息或退场时想顺手贴表情/戳人，也可以直接用 send_message.messages 或 close_session.react 一步完成。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string", "description": "目标会话 ID 或唯一完整会话名，省略默认当前聚焦会话"},
                        "action": {"type": "string", "enum": ["poke", "react"], "description": "poke=戳一戳某人，react=给消息贴表情"},
                        "target_name": {"type": "string", "description": "action='poke' 时填对方称呼、昵称或 QQ 号"},
                        "reply_to": {"type": "string", "description": "action='react' 时指定目标消息句柄（如 'm2' / 'r1' / 'latest'）"},
                        "emoji_id": {"type": "string", "description": "action='react' 时填表情别名（如 赞 / 笑哭 / 狗头 / 爱心）或数字表情 ID"},
                    },
                    "required": ["action"],
                },
                handler=handle_react_or_poke,
                core=True,
            ),
            ToolSpec(
                name="listen_chat",
                description=(
                    "停留在指定会话原地挂起等待对方紧接着回复。"
                    "仅适合私聊 1v1 连续对聊，或群里有人明确追问且预计十几秒内会接话的场景；"
                    "普通群聊发完请优先直接收尾，不要用此工具反复轮询盯屏。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "chat_id": {"type": "string", "description": "要等待回复的会话 ID，省略默认当前聚焦会话"},
                        "max_wait_sec": {"type": "number", "description": "最长等待秒数（默认约 20-30 秒）"},
                        "enter_active": {"type": "boolean", "description": "是否顺便切入 ACTIVE 活跃连聊模式"},
                        "memo": {"type": "string", "description": "可选的本轮备忘，仅在旧记录压缩时可能保留"},
                    },
                },
                handler=handle_listen_chat,
                core=True,
            ),
            ToolSpec(
                name="close_session",
                description=(
                    "结束本次清醒会话并完成状态交接。不想说话或纯刷屏时直接调用即可潜水（纯潜水备忘可留空）。\n"
                    "- 可顺手填 react 在退场前给某条消息贴表情或戳一戳；\n"
                    "- 可通过 notes 顺手维护 1-3 天短期热事的中期记忆池，或用 notes.people 记录对某人的主观新印象与好感微调。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "short_term_memo": {
                            "type": "string",
                            "description": "可选：给下次醒来留 1-2 句已发生的互动要点（纯潜水可留空）",
                        },
                        "mood": {"type": "string", "description": "可选：此刻心情词（如 平静 / 开心 / 有点无聊）"},
                        "session_vibe": {
                            "type": "string",
                            "enum": ["great", "good", "neutral", "boring", "annoying"],
                            "description": "对本轮聊天体验的主观评价，将自然影响心情变化",
                        },
                        "next_mode": {
                            "type": "string",
                            "enum": ["active", "active_soon", "rest", "sleep"],
                            "description": "可选（省略时自动延续当前活跃波次或休息状态）：仅在活跃期想提前下线时填 rest，休息期想切入活跃连聊填 active，深夜填 sleep",
                        },
                        "react": {
                            "type": "string",
                            "description": "可选：退场前顺手轻互动，填表情别名(赞/笑哭/狗头等)、Emoji ID 或 'poke'/'poke:昵称'",
                        },
                        "chat_id": {"type": "string", "description": "配合 react 指定目标会话 ID 或唯一全名"},
                        "reply_to": {"type": "string", "description": "配合 react 指定目标消息句柄 mN / rN / latest"},
                        "notes": {
                            "type": "object",
                            "description": "维护中期记忆池与人物印象：{add:[{text,priority('low'|'mid'|'high'),people:[称呼],delay_minutes,replace}], ping:[id](轻续命), promote:[id](转长期并移出), drop:[id], people:[{name,imp,aff}]}",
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
