"""KatBot 核心领域数据模型（跨 Plane 1 与 Plane 2 共享的轻量不可变/纯数据结构）。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class WakeReason(str, Enum):
    """唤醒 Agent Session 的触发源类型。"""

    HEARTBEAT = "heartbeat"  # 周期心跳醒来
    AT_BOT = "at_bot"  # 群聊中被直接 @
    ADMIN_MESSAGE = "admin_message"  # 管理员发来消息
    SPECIAL_PRIVATE = "special_private"  # 特殊关注的私聊用户发消息
    PLAN_DUE = "plan_due"  # 机器人自己设的计划到点
    PROACTIVE_TOPIC = "proactive_topic"  # 冷场时主动冒泡挑起话题
    ACTIVE_CYCLE = "active_cycle"  # 蓄电完成后周期性上线水群
    CUSTOM_HOOK = "custom_hook"  # 外部或源码扩展自定义触发


@dataclass(slots=True)
class ChatInfo:
    """会话元信息（群聊或私聊）。"""

    chat_id: str  # 约定格式："group:<gid>" 或 "private:<uid>"
    chat_type: str  # "group" | "private"
    name: str
    last_active_at: float = field(default_factory=time.time)
    status: str = "active"  # "active" | "left"
    last_interaction_summary: str = ""  # v1.8.2 最近一次在该会话内的真实互动一句话锚点
    last_interaction_at: float = 0.0


@dataclass(slots=True)
class Message:
    """标准化的内部消息对象（与底层 OneBot/Mock 协议解耦）。"""

    chat_id: str
    chat_type: str  # "group" | "private"
    sender_id: str
    sender_name: str
    content: str
    seq: int = 0  # 本地单调递增序列号（SQLite AUTOINCREMENT）
    platform_msg_id: str = ""
    is_self: bool = False
    is_at_bot: bool = False
    reply_to_seq: int | None = None
    created_at: float = field(default_factory=time.time)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class UnreadSummary:
    """用于 Wake 开头红点栏展示的极简未读摘要。"""

    chat_id: str
    chat_type: str
    chat_name: str
    unread_count: int
    has_at_bot: bool
    latest_at: float
    latest_seq: int
    oldest_at: float = 0.0  # 最早一条未读消息时间（供休息期超时兜底精准计时）


@dataclass(slots=True)
class MemoryItem:
    """长期记忆原子条目。"""

    id: int = 0
    scope_type: str = "self"  # "user" | "group" | "self"
    scope_id: str = "global"
    category: str = "fact"  # "fact" | "preference" | "episode" | "meme" | "relation"
    content: str = ""
    keywords: str = ""
    importance: float = 0.5  # [0.0, 1.0]
    confidence: float = 0.8  # [0.0, 1.0]，低置信度呈现为“隐约记得”
    access_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)
    expires_at: float | None = None  # 临时记忆 TTL，None 表示无硬过期
    status: str = "active"  # "active" | "invalidated" | "archived"
    person_ids: list[str] = field(default_factory=list)  # v1.11.0 关联的多人物 user_id 标签


@dataclass(slots=True)
class PlanItem:
    """机器人自主维护的中期记忆池条目（带优先级、快速时间衰减、多人物标签、使用/闲置计数与可选定时提醒）。"""

    id: int = 0
    content: str = ""
    due_at: float | None = None
    chat_id: str | None = None
    status: str = "pending"  # "pending" | "done" | "cancelled" | "promoted" | "evicted" | "expired"
    created_at: float = field(default_factory=time.time)
    base_priority: float = 0.72  # 初始优先级：low=0.45 / mid=0.72 / high=1.0
    priority_tier: str = "mid"  # "low" | "mid" | "high"
    last_boosted_at: float = 0.0  # 最近一次写入或续命/重置衰减基准时间（0 表示回退 created_at）
    boost_count: int = 0  # 被模型显式续火/重置优先级的次数
    promoted_to_ltm: bool = False  # 是否已沉淀进长期记忆（防重复晋升）
    person_ids: list[str] = field(default_factory=list)  # 关联的多人物 user_id 标签
    use_count: int = 0  # 被显式 ping/boost 或发言被动命中的有效使用次数
    last_used_at: float = 0.0  # 最近一次被使用/续命时间戳（0 表示尚未复用）
    idle_wakes: int = 0  # 连续在唤醒快照展示但未被用到的有效轮数
    last_idle_counted_at: float = 0.0  # 上次计入 idle_wakes 的时间戳（防活跃连聊短时重复计次）


@dataclass(slots=True)
class UserProfile:
    """群成员/聊天对象的个人印象档案（按 user_id 持久化，跨群/改名片不丢失）。"""

    user_id: str
    canonical_name: str = ""  # 首次见到该 QQ 号时由程序硬编码分配的全局唯一固定称呼/外号
    last_nickname: str = ""
    aliases: list[str] = field(default_factory=list)
    impression: str = ""  # 1-2 句简短口语人物印象
    familiarity: str = "陌生"  # "陌生" | "眼熟" | "熟络" | "开发者"
    affinity: float = 0.0  # [-1.0, +1.0] Bot 对此人的喜欢/好感修正系数
    at_attempt_ts: list[float] = field(default_factory=list)  # 近期所有 @ 时间戳（含被忽略的）
    at_success_ts: list[float] = field(default_factory=list)  # 近期成功把 Bot @ 醒的时间戳
    last_interaction_summary: str = ""  # v1.8.2 最近一次与该群友真实互动一句话锚点
    last_interaction_at: float = 0.0
    first_seen_chat_id: str = ""  # v1.11.0 首次见到此人的会话 ID（用于重名群标注与溯源）
    first_seen_chat_name: str = ""  # v1.11.0 首次见到此人的群名或“私聊”
    updated_at: float = field(default_factory=time.time)


@dataclass(slots=True)
class HandoffState:
    """两次 Agent Session 之间交接的短期意识状态。

    设计核心：同时保留模型撰写的宏观交接备忘（memo）与程序自动提取的
    最后 5-10 句原文直接引用（verbatim_tail），防止纯摘要丢失语感与心情。
    """

    short_term_memo: str = ""
    mood: str = "平静"
    last_focus_chat_id: str | None = None
    last_focus_chat_name: str = ""
    verbatim_tail: list[dict[str, Any]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)


@dataclass(slots=True)
class LastWakeRecord:
    """上一次唤醒行为的结构化记录（唤醒原因、耗时、步数、发言数、收尾方式与聚焦会话）。"""

    session_id: str = ""
    wake_reason: str = ""
    wake_summary: str = ""
    close_reason: str = ""
    steps: int = 0
    messages_sent: int = 0
    focus_chat_id: str | None = None
    focus_chat_name: str = ""
    next_wake_hint: str = "normal"
    started_at: float = 0.0
    ended_at: float = 0.0


@dataclass(slots=True)
class ObservedSpan:
    """记录某次 Session 实际阅读或速览过的消息区间（支撑“所见即所记”原则）。"""

    chat_id: str
    chat_type: str
    start_seq: int
    end_seq: int
    mode: str = "verbatim"  # "verbatim" | "skim"


@dataclass(slots=True)
class WakeSignal:
    """Plane 1 投递给 Plane 2 调度器的轻量唤醒信号。"""

    reason: WakeReason
    priority: int = 10  # 数值越大优先级越高（如心跳=10，@=50，管理员=80）
    chat_id: str | None = None
    summary: str = ""
    interrupt_active: bool = False  # 当已有 Session 运行时是否应作为旁路提醒/打断等待
    created_at: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SessionClosedEvent:
    """Agent Session 结束时异步抛出给 Plane 1 的事件，用于后台沉淀长期记忆。"""

    session_id: str
    started_at: float
    ended_at: float
    close_reason: str
    observed_spans: list[ObservedSpan] = field(default_factory=list)
    sent_messages: list[Message] = field(default_factory=list)
    short_term_memo: str = ""
    trigger_user_id: str | None = None
    focus_chat_id: str | None = None
    memory_generation: int | None = None
