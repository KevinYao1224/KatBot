"""Plane 1 与 Plane 2 之间的异步解耦事件总线（AsyncEventBus）。

核心职责：
1. Plane 1 -> Plane 2：非阻塞投递 WakeSignal（唤醒信号）与 ChatMessageEvent（用于唤醒 listen_chat）；
2. 单意识旁路通道：当 Session 正在运行时，将高优先级事件转化为 PendingNotice 并在必要时提前打断 listen_chat；
3. Plane 2 -> Plane 1：Session 结束时异步派发 SessionClosedEvent 给记忆巩固等后台订阅者。
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import Awaitable, Callable

from .store.models import Message, SessionClosedEvent, WakeSignal

logger = logging.getLogger(__name__)

SessionClosedHandler = Callable[[SessionClosedEvent], Awaitable[None]]


class AsyncEventBus:
    """单进程纯 asyncio 异步事件总线（零外部依赖，未来也可替换为进程间队列）。"""

    def __init__(self) -> None:
        # 唤醒调度信号队列（非阻塞 put_nowait）
        self._wake_queue: asyncio.Queue[WakeSignal] = asyncio.Queue()

        # 按 chat_id 订阅的新消息到达事件（用于 listen_chat 连续专注对话等待）
        self._chat_waiters: dict[str, set[asyncio.Event]] = defaultdict(set)

        # 全局“有紧急旁路事件”通知（用于在 listen_chat 挂起期间提前唤醒）
        self._interrupt_waiters: set[asyncio.Event] = set()
        self._pending_notices: list[tuple[str, WakeSignal | None]] = []

        # Session 结束后的后台异步订阅者（如长期记忆巩固）
        self._session_closed_handlers: list[SessionClosedHandler] = []
        self._background_tasks: set[asyncio.Task[None]] = set()

    # ------------------------------------------------------------------
    # WakeSignal（唤醒信号）
    # ------------------------------------------------------------------

    def emit_wake(self, signal: WakeSignal) -> None:
        """Plane 1 投递唤醒信号（非阻塞）。"""
        self._wake_queue.put_nowait(signal)

    async def get_wake(self, timeout: float | None = None) -> WakeSignal | None:
        """调度器等待下一个唤醒信号；超时返回 None（对应常规节律 Tick）。"""
        if timeout is None:
            return await self._wake_queue.get()
        try:
            return await asyncio.wait_for(self._wake_queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    def drain_wakes(self) -> list[WakeSignal]:
        """一次性取出当前积压的所有唤醒信号，便于调度器合并去重。"""
        items: list[WakeSignal] = []
        while True:
            try:
                items.append(self._wake_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return items

    # ------------------------------------------------------------------
    # 连续对话等待（listen_chat）与旁路提醒（PendingNotice）
    # ------------------------------------------------------------------

    def notify_chat_message(self, msg: Message) -> None:
        """新消息落库后触发：唤醒正在监听该 chat_id 的 listen_chat 等待器。"""
        if msg.is_self:
            return
        for ev in list(self._chat_waiters.get(msg.chat_id, ())):
            ev.set()

    def push_notice(
        self, notice: str, *, interrupt_listen: bool = False, wake: WakeSignal | None = None
    ) -> None:
        """向当前运行中的 Session 投入旁路提醒；紧急唤醒在未交付时交回调度器。"""
        self._pending_notices.append((notice, wake))
        if interrupt_listen:
            for ev in list(self._interrupt_waiters):
                ev.set()

    def peek_notices(self) -> list[str]:
        """取出待发送的提醒文本，待模型请求成功后再确认。"""
        return [text for text, _ in self._pending_notices]

    def ack_notices(self, count: int) -> None:
        """确认本次请求中的提醒；保留请求期间新到的提醒。"""
        del self._pending_notices[:count]

    def release_notices(self) -> None:
        """会话结束：把未送达的紧急提醒重新交给调度器。"""
        for _, wake in self._pending_notices:
            if wake is not None:
                self.emit_wake(wake)
        self._pending_notices.clear()

    async def wait_for_chat_or_interrupt(
        self, chat_id: str, timeout: float
    ) -> str:
        """供 listen_chat 工具挂起等待。

        返回值：
        - "message": 目标会话有新消息到达
        - "interrupt": 收到高优先级旁路事件（如管理员私聊、其他群被 @）
        - "timeout": 等待超时，对方暂无回复
        """
        msg_event = asyncio.Event()
        int_event = asyncio.Event()
        self._chat_waiters[chat_id].add(msg_event)
        self._interrupt_waiters.add(int_event)

        msg_task = asyncio.create_task(msg_event.wait())
        int_task = asyncio.create_task(int_event.wait())
        try:
            done, _ = await asyncio.wait(
                {msg_task, int_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if msg_task in done:
                return "message"
            if int_task in done:
                return "interrupt"
            return "timeout"
        finally:
            self._chat_waiters[chat_id].discard(msg_event)
            if not self._chat_waiters[chat_id]:
                self._chat_waiters.pop(chat_id, None)
            self._interrupt_waiters.discard(int_event)
            msg_task.cancel()
            int_task.cancel()
            await asyncio.gather(msg_task, int_task, return_exceptions=True)

    # ------------------------------------------------------------------
    # SessionClosedEvent（后台异步记忆沉淀等）
    # ------------------------------------------------------------------

    def on_session_closed(self, handler: SessionClosedHandler) -> None:
        self._session_closed_handlers.append(handler)

    def emit_session_closed(self, event: SessionClosedEvent) -> None:
        """异步派发 SessionClosedEvent，完全不阻塞 Session 关闭与释放锁。"""
        for handler in self._session_closed_handlers:
            task = asyncio.create_task(self._run_handler_safe(handler, event))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    async def _run_handler_safe(
        self, handler: SessionClosedHandler, event: SessionClosedEvent
    ) -> None:
        try:
            await handler(event)
        except Exception:
            logger.exception("后台处理 SessionClosedEvent 时发生异常")

    async def wait_background_tasks(self, timeout: float = 5.0, *, cancel_pending: bool = False) -> None:
        """等待后台任务；停机时取消并收拢超时任务。"""
        if not self._background_tasks:
            return
        _, pending = await asyncio.wait(self._background_tasks, timeout=timeout)
        if cancel_pending and pending:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
