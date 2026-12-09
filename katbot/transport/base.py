"""底层通讯层抽象基类，确保 KatBot 核心完全独立于具体聊天平台协议。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable

from ..store.models import Message

IncomingCallback = Callable[[Message, str], Awaitable[None]]


class BaseTransport(ABC):
    """通讯适配器统一接口。

    约定：
    - 收到外部消息时，通过注册的 on_message 回调异步上报 `(Message, chat_name)`；
    - 对外发送动作（发消息、贴表情、戳一戳）均通过异步方法暴露给中间工具层调用。
    """

    def __init__(self) -> None:
        self._on_message: IncomingCallback | None = None

    def set_on_message(self, callback: IncomingCallback) -> None:
        self._on_message = callback

    async def _dispatch_incoming(self, msg: Message, chat_name: str) -> None:
        if self._on_message is not None:
            await self._on_message(msg, chat_name)

    @abstractmethod
    async def start(self) -> None:
        """启动监听或连接。"""

    @abstractmethod
    async def stop(self) -> None:
        """优雅关闭连接。"""

    @abstractmethod
    async def send_message(
        self,
        chat_id: str,
        text: str,
        *,
        reply_platform_msg_id: str | None = None,
    ) -> str:
        """向指定会话发送文本消息，返回平台消息 ID（如无则返回空串）。"""

    async def react_emoji(self, platform_msg_id: str, emoji_id: str) -> bool:
        """给某条消息贴表情回应（可选能力，默认不支持返回 False）。"""
        return False

    async def send_poke(self, chat_id: str, target_user_id: str) -> bool:
        """在群聊或私聊中戳一戳指定用户（可选能力，默认不支持返回 False）。"""
        return False
