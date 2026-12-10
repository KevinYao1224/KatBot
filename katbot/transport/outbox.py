"""Plane 1 拟人异步发射队列（PacedOutbox，v1.9.0）。

职责：
1. 承接 `send_message(messages=[...])` 产出的批量发信/轻互动动作包，按群独立有序、跨群轻度错峰地异步发出；
2. 绝不阻塞 Plane 2 单意识锁（模型提交批包即可立即收尾退场）；
3. 并发安全与取消语义：
   - 使用 per-chat 代际令牌（generation）+ `asyncio.Event` 精确中断 sleep 阶段，**绝不中断正在网络发送的 `_deliver_one`**（彻底杜绝幽灵消息与双 worker 竞态）；
   - `cancel_chat` 与 `pending_count` 均完整涵盖“队列中”和“正在 sleep 的在途条目”。
4. 温和保护：常规群聊新消息不取消待发项（靠精确 `#m` 引用承接），仅在以下 3 种极端边界才取消同群剩余未发草稿：
   - 目标群已退出（status == "left"）；
   - 目标群从排程起突发刷屏暴涨 >= outbox_extreme_stale_msgs（默认 12 条，仅取消同 session_id 草稿）；
   - 同群已启动新的 Agent Session 接管（由调度器/Session 主动调用 cancel_chat）。
5. 零幻觉落盘：每条消息仅在实际调用 Transport 成功送达那一刻写入 messages 表（不越过并发新未读推进游标）、
   记入 15m 防刷屏计数、刷新群/人互动锚点，并追加至后台 Mem0 观察区间。
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..config import KatBotConfig
from ..store.db import KatBotDB
from ..store.models import Message, ObservedSpan
from .base import BaseTransport

if TYPE_CHECKING:
    from ..state.manager import BotState

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class OutboxItem:
    """单个待异步发射的动作条目（发文字消息 / 贴表情 / 戳一戳）。"""

    chat_id: str
    chat_type: str
    chat_name: str
    kind: str = "message"  # "message" | "react" | "poke"
    text: str = ""
    reply_platform_msg_id: str | None = None
    target_user_id: str = ""
    target_user_name: str = ""
    target_snippet: str = ""
    emoji_id: str = ""
    base_seq: int = 0  # 排程时目标群最新 seq，用于温和极端刷屏校验
    enqueued_at: float = field(default_factory=time.time)
    delay_sec: float = 0.0
    session_id: str = ""
    batch_id: str = ""  # 入队批次标识，确保已开头的连发气泡不被中途腰斩
    gen: int = 0  # 入队时绑定的 per-chat 代际令牌
    on_message_delivered: Callable[[Message], None] | None = None


class PacedOutbox:
    """Plane 1 按群有序、跨群错峰的拟人异步发射队列。"""

    def __init__(
        self,
        *,
        cfg: KatBotConfig,
        db: KatBotDB,
        transport: BaseTransport,
        state: BotState | None = None,
        on_trace: Callable[[str, str], None] | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._transport = transport
        self._state = state
        self._on_trace = on_trace

        self._queues: dict[str, deque[OutboxItem]] = {}
        self._workers: dict[str, asyncio.Task[None]] = {}
        self._chat_gen: dict[str, int] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._sleeping: dict[str, OutboxItem] = {}
        self._delivering: set[str] = set()
        self._batch_seq: int = 0
        self._started_batches: set[tuple[str, str]] = set()
        self._stopped = False

        # 轻量遥测指标（供 WebUI /api/overview 实时观测）
        self.sent_total: int = 0
        self.cancelled_stale: int = 0
        self.cancelled_superseded: int = 0
        self.cancelled_left: int = 0
        self.failed_total: int = 0

    def set_on_trace(self, cb: Callable[[str, str], None] | None) -> None:
        self._on_trace = cb

    def _trace(self, text: str) -> None:
        if self._on_trace is not None:
            try:
                self._on_trace("outbox", text)
            except Exception:
                pass

    def _compute_same_chat_delay(self, text: str) -> float:
        lo = max(0.0, float(self._cfg.transport.outbox_same_chat_min_sec))
        hi = max(lo, float(self._cfg.transport.outbox_same_chat_max_sec))
        if hi <= 0.0:
            return 0.0
        base = random.uniform(lo, hi)
        typing_extra = min(1.2, len(text or "") * 0.035)
        return round(base + typing_extra, 2)

    def _compute_cross_chat_delay(self, group_rank: int) -> float:
        if group_rank <= 0:
            return 0.0
        lo = max(0.0, float(self._cfg.transport.outbox_cross_chat_min_sec))
        hi = max(lo, float(self._cfg.transport.outbox_cross_chat_max_sec))
        if hi <= 0.0:
            return 0.0
        return round(random.uniform(lo, hi) * group_rank, 2)

    def _get_cancel_event(self, chat_id: str) -> asyncio.Event:
        ev = self._cancel_events.get(chat_id)
        if ev is None:
            ev = asyncio.Event()
            self._cancel_events[chat_id] = ev
        return ev

    def enqueue_batch(
        self, items: list[OutboxItem], *,
        on_message_delivered: Callable[[Message], None] | None = None,
    ) -> int:
        """将一个动作包按群拆分并排入异步发射队列，返回成功入队条数。"""
        if self._stopped or not items:
            return 0

        chat_order: list[str] = []
        per_chat_idx: dict[str, int] = {}
        count = 0
        self._batch_seq += 1
        batch_id = f"b{self._batch_seq}"

        for item in items:
            cid = item.chat_id
            if cid not in chat_order:
                chat_order.append(cid)
            rank_in_batch = chat_order.index(cid)
            idx_in_chat = per_chat_idx.get(cid, 0)
            per_chat_idx[cid] = idx_in_chat + 1

            q = self._queues.setdefault(cid, deque())
            already_busy = len(q) > 0 or (cid in self._sleeping) or (cid in self._delivering)
            if item.delay_sec <= 0.0:
                if idx_in_chat == 0 and not already_busy:
                    item.delay_sec = self._compute_cross_chat_delay(rank_in_batch)
                else:
                    item.delay_sec = self._compute_same_chat_delay(item.text)

            item.gen = self._chat_gen.get(cid, 0)
            item.on_message_delivered = on_message_delivered
            if not item.batch_id:
                item.batch_id = batch_id
            q.append(item)
            count += 1
            self._ensure_worker(cid)

        return count

    def _ensure_worker(self, chat_id: str) -> None:
        task = self._workers.get(chat_id)
        if task is not None and not task.done():
            return
        self._workers[chat_id] = asyncio.create_task(
            self._run_chat_worker(chat_id),
            name=f"katbot-outbox-{chat_id}",
        )

    def _bump_cancel_metric(self, reason: str, count: int) -> None:
        if count <= 0:
            return
        if reason == "left":
            self.cancelled_left += count
        elif reason == "stale":
            self.cancelled_stale += count
        else:
            self.cancelled_superseded += count

    def cancel_chat(
        self, chat_id: str, *, reason: str = "superseded", keep_session_id: str | None = None,
    ) -> int:
        """取消未发草稿，不打断网络发射，也可保留正在读屏的同一轮会话的草稿。"""
        q = self._queues.get(chat_id)
        sleeping = self._sleeping.get(chat_id)
        next_gen = self._chat_gen.get(chat_id, 0) + 1
        self._chat_gen[chat_id] = next_gen
        dropped = 0
        if q:
            if keep_session_id is None:
                dropped = len(q)
                q.clear()
            else:
                for _ in range(len(q)):
                    item = q.popleft()
                    if item.session_id == keep_session_id:
                        item.gen = next_gen
                        q.append(item)
                    else:
                        dropped += 1
        if sleeping is not None:
            if keep_session_id is not None and sleeping.session_id == keep_session_id:
                sleeping.gen = next_gen
            else:
                self._sleeping.pop(chat_id)
                dropped += 1
                self._cancel_events[chat_id].set()

        if dropped > 0:
            self._bump_cancel_metric(reason, dropped)
            self._trace(f"[Outbox] 取消 {chat_id} 剩余 {dropped} 条待发项 ({reason})")
        return dropped

    async def _run_chat_worker(self, chat_id: str) -> None:
        try:
            while not self._stopped:
                q = self._queues.get(chat_id)
                if not q:
                    break
                item = q.popleft()
                cur_gen = self._chat_gen.get(chat_id, 0)
                if item.gen != cur_gen:
                    continue

                if item.delay_sec > 0.0:
                    ev = self._get_cancel_event(chat_id)
                    ev.clear()
                    # clear 后再检查一次 gen，防止在 clear 之前瞬间发生 cancel
                    if item.gen != self._chat_gen.get(chat_id, 0):
                        continue
                    self._sleeping[chat_id] = item
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=item.delay_sec)
                        # 事件被置位 -> 若属于旧代际则放弃本条，继续检查队列里是否有新代际任务
                        if self._stopped or item.gen != self._chat_gen.get(chat_id, 0):
                            continue
                    except asyncio.TimeoutError:
                        pass
                    finally:
                        if self._sleeping.get(chat_id) is item:
                            self._sleeping.pop(chat_id, None)

                if self._stopped or item.gen != self._chat_gen.get(chat_id, 0):
                    continue

                # 温和发射前保护：仅在已退群或突发极端刷屏时放弃同批次残余草稿
                chat_info = self._db.get_chat(chat_id)
                if chat_info is not None and chat_info.status == "left":
                    rem = 1 + len(q)
                    q.clear()
                    self.cancelled_left += rem
                    self._trace(f"[Outbox] 已离开 {chat_id}，跳过 {rem} 条待发项")
                    break

                extreme_thresh = int(self._cfg.transport.outbox_extreme_stale_msgs or 0)
                batch_key = (chat_id, item.batch_id) if item.batch_id else None
                already_started_burst = bool(batch_key and batch_key in self._started_batches)
                # 仅在开启(>0)、无精确引用且同批首条尚未发出时做极端刷屏保护，绝不中途腰斩连发气泡
                if (
                    extreme_thresh > 0
                    and item.base_seq > 0
                    and not item.reply_platform_msg_id
                    and not already_started_burst
                ):
                    new_cnt = self._db.count_messages_after(
                        chat_id, item.base_seq, exclude_self=True
                    )
                    if new_cnt >= extreme_thresh:
                        # 仅清理同一 batch_id / session_id（或同旧 base_seq）的过时草稿，保留后续新排程项
                        dropped_same = 1
                        kept: deque[OutboxItem] = deque()
                        while q:
                            nxt = q.popleft()
                            same_batch = (
                                (item.batch_id and nxt.batch_id == item.batch_id)
                                or (item.session_id and nxt.session_id == item.session_id)
                                or (nxt.base_seq > 0 and nxt.base_seq <= item.base_seq)
                            )
                            if same_batch:
                                dropped_same += 1
                            else:
                                kept.append(nxt)
                        q.extend(kept)
                        self.cancelled_stale += dropped_same
                        self._trace(
                            f"[Outbox] {chat_id} 突发刷屏 {new_cnt} 条 (>= {extreme_thresh})，跳过同批剩余 {dropped_same} 条待发项"
                        )
                        continue

                self._delivering.add(chat_id)
                try:
                    delivered = await self._deliver_one(item)
                    if delivered and batch_key is not None:
                        self._started_batches.add(batch_key)
                        if len(self._started_batches) > 512:
                            self._started_batches.clear()
                finally:
                    self._delivering.discard(chat_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("PacedOutbox worker(%s) 异常退出", chat_id)
        finally:
            self._sleeping.pop(chat_id, None)
            self._delivering.discard(chat_id)
            if not self._queues.get(chat_id):
                self._queues.pop(chat_id, None)
            cur = self._workers.get(chat_id)
            if cur is asyncio.current_task():
                self._workers.pop(chat_id, None)

    async def _deliver_one(self, item: OutboxItem) -> bool:
        now = time.time()
        try:
            if item.kind == "react":
                if not item.reply_platform_msg_id:
                    self.failed_total += 1
                    return False
                ok = await self._transport.react_emoji(
                    item.reply_platform_msg_id, item.emoji_id or "128077"
                )
                if not ok:
                    self.failed_total += 1
                    return False
                self.sent_total += 1
                snip = (item.target_snippet or "")[:16]
                summary = f"给「{snip}」贴了个表情" if snip else "贴了个表情"
                self._db.update_chat_last_interaction(item.chat_id, summary, now)
                if item.target_user_id:
                    self._db.update_user_last_interaction(item.target_user_id, summary, now)
                self._trace(f"[Outbox->] {item.chat_name} 贴表情 {item.emoji_id}")
                return True

            if item.kind == "poke":
                if not item.target_user_id:
                    self.failed_total += 1
                    return False
                ok = await self._transport.send_poke(item.chat_id, item.target_user_id)
                if not ok:
                    self.failed_total += 1
                    return False
                self.sent_total += 1
                summary = f"轻轻戳了一下 {item.target_user_name or item.target_user_id}"
                self._db.update_chat_last_interaction(item.chat_id, summary, now)
                if item.target_user_id:
                    self._db.update_user_last_interaction(item.target_user_id, summary, now)
                self._trace(f"[Outbox->] {item.chat_name} {summary}")
                return True

            # 默认发送文本消息（注意：绝不推进 last_read_seq，避免吞掉等待期内并发到达的群友消息）
            platform_msg_id = await self._transport.send_message(
                item.chat_id,
                item.text,
                reply_platform_msg_id=item.reply_platform_msg_id,
            )
            out_msg = Message(
                chat_id=item.chat_id,
                chat_type=item.chat_type,
                sender_id=self._cfg.bot.self_id,
                sender_name=self._cfg.bot.name,
                content=item.text,
                platform_msg_id=platform_msg_id,
                is_self=True,
                created_at=now,
            )
            with self._db.atomic(immediate=True):
                self._db.append_message(out_msg, chat_name=item.chat_name)
                if self._state is not None:
                    self._state.long_term.record_outbox_span(
                        ObservedSpan(item.chat_id, item.chat_type, out_msg.seq, out_msg.seq)
                    )
            if item.on_message_delivered is not None:
                item.on_message_delivered(out_msg)
            self.sent_total += 1

            # 真实送达后：记入 15m 防刷屏、补记后台 Mem0 观察区间、更新群/人互动锚点
            if self._state is not None:
                self._state.psyche.energy_engine.record_sent_messages([now], now=now)
            reply_snip = " ".join((item.text or "").split())
            if len(reply_snip) > 24:
                reply_snip = reply_snip[:24] + "…"
            self._db.update_chat_last_interaction(item.chat_id, f"回复了「{reply_snip}」", now)

            target_uid = item.target_user_id
            if not target_uid and item.chat_id.startswith("private:"):
                target_uid = item.chat_id.split(":", 1)[-1]
            if target_uid and target_uid != self._cfg.bot.self_id:
                loc = "私聊" if item.chat_id.startswith("private:") else f"在{item.chat_name}"
                p_snip = " ".join((item.target_snippet or "").split())[:14]
                if p_snip:
                    u_sum = f"{loc}聊「{p_snip}」→回「{reply_snip[:16]}」"
                else:
                    u_sum = f"{loc}聊了「{reply_snip}」"
                self._db.update_user_last_interaction(target_uid, u_sum, now)

            self._trace(f"[Outbox->] {item.chat_name}: {reply_snip}")
            return True
        except Exception:
            self.failed_total += 1
            logger.exception("PacedOutbox 发射至 %s 失败", item.chat_id)
            return False

    def pending_count(self, chat_id: str | None = None) -> int:
        if chat_id is not None:
            return len(self._queues.get(chat_id) or ()) + (1 if chat_id in self._sleeping else 0)
        return sum(len(q) for q in self._queues.values()) + len(self._sleeping)

    def snapshot(self) -> dict[str, Any]:
        cids = set(self._queues.keys()) | set(self._sleeping.keys())
        pending_by_chat: dict[str, int] = {}
        for cid in cids:
            n = len(self._queues.get(cid) or ()) + (1 if cid in self._sleeping else 0)
            if n > 0:
                pending_by_chat[cid] = n
        return {
            "pending": sum(pending_by_chat.values()),
            "pending_by_chat": pending_by_chat,
            "active_workers": sum(1 for t in self._workers.values() if not t.done()),
            "sent_total": self.sent_total,
            "cancelled_stale": self.cancelled_stale,
            "cancelled_superseded": self.cancelled_superseded,
            "cancelled_left": self.cancelled_left,
            "failed_total": self.failed_total,
        }

    async def wait_idle(self, timeout: float = 10.0) -> bool:
        """等待所有已入队的 Outbox 任务发射完毕（供测试与优雅退出使用）。"""
        deadline = time.monotonic() + max(0.1, timeout)
        while True:
            tasks = [t for t in self._workers.values() if not t.done()]
            if not tasks and self.pending_count() == 0:
                return True
            remain = deadline - time.monotonic()
            if remain <= 0:
                return False
            if tasks:
                await asyncio.wait(tasks, timeout=min(0.25, remain))
            else:
                await asyncio.sleep(0.02)

    async def stop(self) -> None:
        """优雅停机：停止接收新任务，唤醒并取消残留定时器任务。"""
        self._stopped = True
        for cid in list(self._queues.keys()) + list(self._sleeping.keys()):
            self._chat_gen[cid] = self._chat_gen.get(cid, 0) + 1
            ev = self._cancel_events.get(cid)
            if ev is not None:
                ev.set()
        for q in self._queues.values():
            q.clear()
        self._queues.clear()
        self._sleeping.clear()
        tasks = [t for t in self._workers.values() if not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._workers.clear()
