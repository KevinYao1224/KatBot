"""底层通讯模块抽象与实现（OneBot v11 反向 WS / Mock）。"""

from .base import BaseTransport, IncomingCallback
from .mock import MockTransport
from .onebot_ws import OneBotReverseWSTransport

__all__ = ["BaseTransport", "IncomingCallback", "MockTransport", "OneBotReverseWSTransport"]
