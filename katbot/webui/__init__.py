"""KatBot 独立只读状态观测 WebUI 模块（纯标准库 asyncio HTTP，零外部依赖）。"""

from .server import WebUIServer, WebUITraceBuffer

__all__ = ["WebUIServer", "WebUITraceBuffer"]
