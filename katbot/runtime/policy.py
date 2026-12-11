"""统一 Session 策略裁决器（SessionPolicy，v1.12.0 单一事实来源）。

收口过去散落在 app / scheduler / state.manager / context / session / builtin_chat
共 6 处文件中的 WakeReason × RhythmState × is_admin 策略判断：
- 视野参数（醒来多群预览条数/字符帽、随机联想条数）；
- 发言与连聊配额（单群上限 + 跨群总上限在单发与批量发信完全同口径；私聊 1v1 匹配 listen_chat 次数）；
- 步数、时长、单轮活跃 Token 软帽；
- 统一唤醒事实描述 + 能力与配额引导语（8 种触发原因共享同一套批读/批发/混排轻互动/notes 能力）；
- 退场默认节律（ACTIVE 正常收尾省略 next_mode 时默认维持 active，不再 1 轮误踢回 rest）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..config import KatBotConfig
from ..store.models import WakeReason, WakeSignal

if TYPE_CHECKING:
    from ..state.psyche import PsycheSnapshot

_HIGH_INTENT_WAKE_REASONS = frozenset(
    {
        WakeReason.AT_BOT,
        WakeReason.ADMIN_MESSAGE,
        WakeReason.SPECIAL_PRIVATE,
        WakeReason.ACTIVE_CYCLE,
        WakeReason.PLAN_DUE,
        WakeReason.PROACTIVE_TOPIC,
    }
)


@dataclass(frozen=True, slots=True)
class SessionPolicy:
    """单次 Agent Session 的不可变统一策略快照（供 WakeContext / SessionRunner / ToolBroker 共享只读）。"""

    # 1. 模式与触发身份
    mode: str  # "active" | "resting" | "sleeping"
    is_active: bool
    is_admin_wake: bool
    is_private_wake: bool
    trigger_kind: str  # "direct_call" | "patrol" | "active_cycle" | "plan" | "proactive" | "custom"

    # 2. 醒来视野与联想（统一入口，彻底消灭散落分叉）
    preview_enabled: bool
    preview_max_chats: int
    preview_msgs_per_chat: int
    preview_chars_per_chat: int
    preview_total_max_chars: int
    serendipity_count: int

    # 3. 统一配额（单发 send_message 与批量 send_message(messages=[...]) 共用同一口径）
    per_chat_max_messages: int
    total_max_messages: int
    max_steps: int
    max_duration_sec: float
    token_soft_budget: int
    max_listen_group: int | None  # None 表示不限（开发者唤醒）
    max_listen_private: int | None

    # 4. 退场默认节律与统一唤醒事实/引导文案
    default_next_mode: str  # "active" | "rest" | "sleep"
    allow_elevate_active: bool
    is_direct_wake: bool
    wake_fact: str
    wake_reason_text: str
    trace_summary: str


def _classify_trigger_kind(reason: WakeReason) -> str:
    if reason in (WakeReason.AT_BOT, WakeReason.ADMIN_MESSAGE, WakeReason.SPECIAL_PRIVATE):
        return "direct_call"
    if reason == WakeReason.ACTIVE_CYCLE:
        return "active_cycle"
    if reason == WakeReason.PLAN_DUE:
        return "plan"
    if reason == WakeReason.PROACTIVE_TOPIC:
        return "proactive"
    if reason == WakeReason.CUSTOM_HOOK:
        return "custom"
    return "patrol"


def _is_private_signal(signal: WakeSignal) -> bool:
    meta = signal.meta or {}
    if "is_private_dm" in meta:
        return bool(meta["is_private_dm"])
    if signal.chat_id and str(signal.chat_id).startswith("private:"):
        return True
    return signal.reason == WakeReason.SPECIAL_PRIVATE


def build_wake_fact(
    *,
    signal: WakeSignal,
    mode: str,
    is_private: bool,
) -> str:
    """生成纯粹的唤醒触发事实描述（不含任何工具使用指令，供 state/psyche_block.md 使用）。"""
    if signal.reason == WakeReason.HEARTBEAT:
        if mode == "active":
            fact = "活跃期巡检"
        elif mode == "sleeping":
            fact = "深夜休眠期迷迷糊糊瞥一眼手机"
        else:
            fact = "休息期上线刷群"
    elif signal.reason == WakeReason.AT_BOT:
        fact = "有人发来私聊找你" if is_private else "有人在群里直接 @ 了你"
    elif signal.reason == WakeReason.ADMIN_MESSAGE:
        fact = "收到管理员发来的私聊消息" if is_private else "管理员在群里 @ 了你"
    elif signal.reason == WakeReason.SPECIAL_PRIVATE:
        fact = "收到特别关注对象的私聊消息" if is_private else "特别关注对象在群里 @ 了你"
    elif signal.reason == WakeReason.PLAN_DUE:
        fact = "自己之前定下的一个小计划到点了"
    elif signal.reason == WakeReason.PROACTIVE_TOPIC:
        fact = (
            "难得有点闲且精力心情不错，突然想主动去群里冒个泡、随口挑个有意思的话头"
            "（别强行尬聊，没啥想说可直接潜水）"
        )
    elif signal.reason == WakeReason.ACTIVE_CYCLE:
        fact = "休息够了精力充沛，自然上线刷刷群水一会儿"
    elif signal.reason == WakeReason.CUSTOM_HOOK:
        fact = "外部触发事件唤醒"
    else:
        fact = signal.reason.value

    if signal.summary:
        fact += f"（{signal.summary}）"
    return fact


def _build_wake_reason_text(
    *,
    signal: WakeSignal,
    mode: str,
    is_private: bool,
    per_chat_cap: int,
    total_cap: int,
) -> tuple[str, bool, str]:
    """返回 `(wake_fact, is_direct, legacy_wake_reason_text)`；具体行动引导文案已迁移至 harness/wake_*.md 模板。"""
    fact = build_wake_fact(signal=signal, mode=mode, is_private=is_private)
    is_direct = signal.reason in (
        WakeReason.AT_BOT,
        WakeReason.ADMIN_MESSAGE,
        WakeReason.SPECIAL_PRIVATE,
        WakeReason.PLAN_DUE,
    )
    prefix = "优先回应主触发会话；" if is_direct else ""

    if mode == "sleeping":
        guidance = f"（{prefix}当前处于 SLEEPING，简短处理或直接潜水，完事选 next_mode='sleep'/'rest'）"
    elif mode == "active":
        guidance = (
            f"（{prefix}当前处于 ACTIVE，单轮配额≤{total_cap}条；支持多群批读/跨群错峰回复/混排轻互动及 notes；"
            "默认保持 ACTIVE，想歇十几秒选 active_soon，聊完选 rest）"
        )
    else:
        quota_desc = (
            f"单群≤{per_chat_cap}/跨群≤{total_cap}"
            if total_cap > per_chat_cap
            else f"单轮≤{total_cap}条"
        )
        listen_hint = "私聊 1v1 可 listen_chat；" if is_private else ""
        guidance = (
            f"（{prefix}当前处于 RESTING[{quota_desc}]；{listen_hint}"
            "优先 1–2 步处理完按 next_mode='rest' 回归休息，想连续对聊可带 enter_active=true）"
        )

    return fact, is_direct, f"{fact}{guidance}"


def resolve_session_policy(
    *,
    signal: WakeSignal,
    psyche: PsycheSnapshot,
    cfg: KatBotConfig,
    extra_steps: int = 0,
    extra_duration_sec: float = 0.0,
) -> SessionPolicy:
    """单一裁决函数：根据触发信号、当前身心状态与配置一次性产出不可变 SessionPolicy。"""
    mode = psyche.rhythm_state.value  # "active" | "resting" | "sleeping"
    is_active = mode == "active"
    is_admin_wake = signal.reason == WakeReason.ADMIN_MESSAGE
    is_private = _is_private_signal(signal)
    trigger_kind = _classify_trigger_kind(signal.reason)

    e = psyche.energy
    h_cfg = cfg.horizon
    s_cfg = cfg.session
    m_cfg = cfg.memory

    # 1. 统一视野：默认配置下 wake_preview_messages==wake_preview_active_messages(10/900)，完全一致；
    #    同时保留对显式缩小 wake_preview_messages/max_chars 的自定义配置向后兼容。
    high_intent = is_active or (signal.reason in _HIGH_INTENT_WAKE_REASONS)
    msgs_per_chat = (
        int(h_cfg.wake_preview_active_messages or 0)
        if high_intent
        else int(h_cfg.wake_preview_messages or 0)
    )
    chars_per_chat = (
        int(h_cfg.wake_preview_active_max_chars or 900)
        if high_intent
        else int(h_cfg.wake_preview_max_chars or 450)
    )
    max_chats = max(1, int(h_cfg.wake_preview_max_chats or 1))
    total_chars = int(h_cfg.wake_preview_total_max_chars or 1600)

    if signal.reason == WakeReason.PROACTIVE_TOPIC:
        serendipity_cnt = max(2, int(m_cfg.serendipity_count))
    elif signal.reason in (WakeReason.HEARTBEAT, WakeReason.PLAN_DUE, WakeReason.ACTIVE_CYCLE):
        serendipity_cnt = max(0, int(m_cfg.serendipity_count))
    else:
        serendipity_cnt = 0

    # 2. 统一发言配额：单发 send_message 与批量 send_message(messages=[...]) 共用同一对 (per_chat, total)
    base_msgs = int(e.effective_max_messages)
    default_rest_cap = int(s_cfg.max_messages_sent)
    e_cfg = cfg.energy
    is_manual_wake = bool((signal.meta or {}).get("manual_wake", False))
    is_rest_patrol = (
        (not is_active)
        and (not is_manual_wake)
        and mode == "resting"
        and signal.reason == WakeReason.HEARTBEAT
        and bool(e_cfg.enabled)
        and bool(getattr(e_cfg, "planner_enabled", True))
    )
    if base_msgs <= 0:
        per_chat_cap = 0
        total_cap = 0
    elif is_active:
        per_chat_cap = base_msgs
        total_cap = base_msgs
    elif is_rest_patrol and int(getattr(e_cfg, "rest_patrol_per_chat_messages", 1) or 0) > 0:
        # v1.16.0：收紧 RESTING 普通心跳职责（潜水扫视或随口接 1 句；想深聊则提前兑换一次 ACTIVE 波次）
        patrol_per = min(base_msgs, int(e_cfg.rest_patrol_per_chat_messages))
        patrol_tot = max(patrol_per, int(getattr(e_cfg, "rest_patrol_total_messages", 2) or patrol_per))
        per_chat_cap = patrol_per
        total_cap = min(max(base_msgs, int(s_cfg.rest_batch_max_messages or base_msgs)), patrol_tot)
    elif base_msgs < default_rest_cap:
        per_chat_cap = base_msgs
        total_cap = base_msgs
    else:
        total_cap = max(base_msgs, int(s_cfg.rest_batch_max_messages or base_msgs))
        if is_private:
            per_chat_cap = min(total_cap, max(base_msgs, 3))
        else:
            per_chat_cap = base_msgs

    # 3. 步数、时长、单轮 Token 软帽与 listen_chat 双轨上限
    blocked_low = (e.tier == "critical" or e.recharging) and not is_admin_wake
    # 休息期普通巡检（is_rest_patrol）不吃未读积压 catchup 步数/时长膨胀，想补课深聊应兑换 ACTIVE 波次
    skip_catchup = blocked_low or is_rest_patrol
    eff_extra_steps = 0 if skip_catchup else max(0, int(extra_steps))
    eff_extra_dur = 0.0 if skip_catchup else max(0.0, float(extra_duration_sec))
    base_dur = float(s_cfg.active_max_duration_sec if is_active else s_cfg.max_duration_sec)
    max_steps = int(e.effective_max_steps) + eff_extra_steps
    if is_rest_patrol:
        patrol_steps = max(2, int(getattr(e_cfg, "rest_patrol_max_steps", 4) or 4))
        max_steps = min(max_steps, patrol_steps)
    max_duration = base_dur + eff_extra_dur

    active_tok_budget = max(0, int(s_cfg.active_window_token_budget or 0))
    if is_active and not is_admin_wake and e.plan is not None and e.plan.current_bout.active:
        bout_cap = max(8_000, int(round(e.plan.current_bout.remaining_tokens())))
        token_soft_budget = min(bout_cap, active_tok_budget) if active_tok_budget > 0 else bout_cap
    else:
        token_soft_budget = (
            active_tok_budget if (is_active and not is_admin_wake and active_tok_budget > 0) else 0
        )

    if is_admin_wake:
        max_listen_group: int | None = None
        max_listen_private: int | None = None
    else:
        max_listen_group = int(s_cfg.max_listen_group if hasattr(s_cfg, "max_listen_group") else s_cfg.max_listen_calls_group)
        max_listen_private = int(s_cfg.max_listen_private if hasattr(s_cfg, "max_listen_private") else s_cfg.max_listen_calls_private)

    # 4. 退场默认节律：已在 ACTIVE 正常收尾省略 next_mode 时默认维持 active（直到显式 rest 或冷场/超时退出）
    if mode == "active":
        default_next_mode = "active"
    elif mode == "sleeping":
        default_next_mode = "sleep"
    else:
        default_next_mode = "rest"

    wake_fact, is_direct_wake, wake_reason_text = _build_wake_reason_text(
        signal=signal,
        mode=mode,
        is_private=is_private,
        per_chat_cap=per_chat_cap,
        total_cap=total_cap,
    )

    mode_tag = mode.upper()
    bonus_tag = f", catchup=+{eff_extra_steps}steps" if eff_extra_steps > 0 else ""
    quota_tag = (
        f"{per_chat_cap}/{total_cap}" if total_cap != per_chat_cap else f"{total_cap}"
    )
    trace_summary = (
        f", mode={mode_tag}, energy={e.energy_pct:.0f}%({e.tier}), "
        f"mood={psyche.mood.score:.0f}, quota={quota_tag}, "
        f"steps={max_steps}, preview={max_chats}x{msgs_per_chat}{bonus_tag}"
    )

    return SessionPolicy(
        mode=mode,
        is_active=is_active,
        is_admin_wake=is_admin_wake,
        is_private_wake=is_private,
        trigger_kind=trigger_kind,
        preview_enabled=bool(h_cfg.wake_preview_enabled),
        preview_max_chats=max_chats,
        preview_msgs_per_chat=max(0, msgs_per_chat),
        preview_chars_per_chat=max(0, chars_per_chat),
        preview_total_max_chars=max(0, total_chars),
        serendipity_count=serendipity_cnt,
        per_chat_max_messages=per_chat_cap,
        total_max_messages=total_cap,
        max_steps=max_steps,
        max_duration_sec=max_duration,
        token_soft_budget=token_soft_budget,
        max_listen_group=max_listen_group,
        max_listen_private=max_listen_private,
        default_next_mode=default_next_mode,
        allow_elevate_active=bool(e.allow_active),
        is_direct_wake=is_direct_wake,
        wake_fact=wake_fact,
        wake_reason_text=wake_reason_text,
        trace_summary=trace_summary,
    )
