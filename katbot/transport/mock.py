"""本地 CLI 仿真与自动化测试用 MockTransport。"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any

from ..store.models import Message
from .base import BaseTransport


class MockTransport(BaseTransport):
    """内存模拟通讯层：支持主动注入消息、记录所有发出动作及自定义实时输出回调。"""

    def __init__(self, on_outbound: Callable[[str], None] | None = None) -> None:
        super().__init__()
        self.sent_log: list[dict[str, str]] = []
        self.reactions: list[dict[str, str]] = []
        self.pokes: list[dict[str, str]] = []
        self._on_outbound = on_outbound
        self._running = False

    async def start(self) -> None:
        self._running = True

    async def stop(self) -> None:
        self._running = False

    async def inject_message(
        self,
        *,
        chat_id: str,
        chat_name: str,
        sender_id: str,
        sender_name: str,
        content: str,
        is_at_bot: bool = False,
        created_at: float | None = None,
        raw: dict[str, Any] | None = None,
    ) -> Message:
        """向运行时模拟注入一条外部消息（群聊或私聊）。"""
        chat_type = "group" if chat_id.startswith("group:") else "private"
        msg = Message(
            chat_id=chat_id,
            chat_type=chat_type,
            sender_id=sender_id,
            sender_name=sender_name,
            content=content,
            platform_msg_id=f"mock_{uuid.uuid4().hex[:8]}",
            is_self=False,
            is_at_bot=is_at_bot,
            created_at=created_at if created_at is not None else time.time(),
            raw=dict(raw) if raw else {},
        )
        await self._dispatch_incoming(msg, chat_name)
        return msg

    async def inject_group_joined(
        self, chat_id: str, chat_name: str, detail: str = "invite"
    ) -> None:
        """模拟机器人刚被拉进一个新群。"""
        await self._dispatch_group_event("joined", chat_id, chat_name, detail)

    async def inject_group_left(
        self, chat_id: str, chat_name: str, detail: str = "kick_me"
    ) -> None:
        """模拟机器人退出或被移出某个群。"""
        await self._dispatch_group_event("left", chat_id, chat_name, detail)

    async def inject_groups_sync(self, groups: list[tuple[str, str]]) -> None:
        """模拟启动握手时同步全量群列表。"""
        await self._dispatch_groups_sync(groups)

    async def send_message(
        self,
        chat_id: str,
        text: str,
        *,
        reply_platform_msg_id: str | None = None,
    ) -> str:
        pid = f"out_{uuid.uuid4().hex[:8]}"
        entry = {
            "chat_id": chat_id,
            "text": text,
            "reply_to": reply_platform_msg_id or "",
            "platform_msg_id": pid,
        }
        self.sent_log.append(entry)
        if self._on_outbound is not None:
            reply_tag = f" (回复 {reply_platform_msg_id})" if reply_platform_msg_id else ""
            self._on_outbound(f"[KatBot -> {chat_id}{reply_tag}] {text}")
        return pid

    async def react_emoji(self, platform_msg_id: str, emoji_id: str) -> bool:
        self.reactions.append({"platform_msg_id": platform_msg_id, "emoji_id": emoji_id})
        if self._on_outbound is not None:
            self._on_outbound(f"[KatBot 贴表情] msg={platform_msg_id} emoji={emoji_id}")
        return True

    async def send_poke(self, chat_id: str, target_user_id: str) -> bool:
        self.pokes.append({"chat_id": chat_id, "target_user_id": target_user_id})
        if self._on_outbound is not None:
            self._on_outbound(f"[KatBot 戳了戳] {chat_id} -> {target_user_id}")
        return True
