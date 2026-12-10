"""OneBot v11 反向 WebSocket 服务端（直接对接 LuckyLilliaBot / NapCat 等）。

说明：
- 作为反向 WS 服务端监听在本地端口（如 127.0.0.1:8090），等待 LLBot 主动连入；
- 同时兼容 websockets >= 13（新 asyncio API）与旧版本 websockets；
- 收到消息后仅做解析并调用回调，绝不阻塞 WebSocket 接收循环。
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
import uuid
from typing import Any

from ..config import BotIdentityConfig, TransportConfig
from ..store.models import Message
from .base import BaseTransport
from .qq_faces import (
    format_image_segment,
    format_mface_segment,
    parse_text_with_qq_faces,
    resolve_emoji_like,
    resolve_qq_face,
)

logger = logging.getLogger(__name__)

_CQ_AT_RE = re.compile(r"\[CQ:at,qq=(\d+|all)[^\]]*\]")
_CQ_IMAGE_RE = re.compile(r"\[CQ:image[^\]]*\]")
_CQ_FACE_RE = re.compile(r"\[CQ:face,[^\]]*id=(\d+)[^\]]*\]|\[CQ:face[^\]]*\]")
_CQ_MFACE_RE = re.compile(r"\[CQ:mface[^\]]*\]")
_CQ_REPLY_RE = re.compile(r"\[CQ:reply,[^\]]*id=([^\],]+)[^\]]*\]")
_CQ_FORWARD_RE = re.compile(r"\[CQ:forward,[^\]]*id=([^\],]+)[^\]]*\]")

_INGRESS_CAPACITY = 128
_GROUP_LOOKUP_LIMIT = 4


def _positive_qq_id(value: Any) -> str:
    if type(value) is int and value > 0:
        return str(value)
    if isinstance(value, str) and value.isascii() and value.isdecimal() and value[0] != "0":
        return value
    return ""


def _parse_chat_id(chat_id: str) -> tuple[str, str]:
    """将内部格式 'group:12345' / 'private:67890' 拆分为 (chat_type, raw_id)。"""
    if ":" not in chat_id:
        raise ValueError(f"非法 chat_id 格式（应为 group:<id> 或 private:<id>）: {chat_id}")
    chat_type, raw_id = chat_id.split(":", 1)
    return chat_type, raw_id


def normalize_forward_nodes(raw_nodes: Any, self_id: str, *, max_items: int = 200) -> list[dict[str, Any]]:
    """将 OneBot get_forward_msg 返回的节点列表归一化为紧凑文本条目列表。"""
    if not isinstance(raw_nodes, list):
        return []
    out: list[dict[str, Any]] = []
    for node in raw_nodes[:max_items]:
        if not isinstance(node, dict):
            continue
        data = node.get("data") if isinstance(node.get("data"), dict) else node
        sender = data.get("sender") if isinstance(data.get("sender"), dict) else {}
        sender_id = str(
            data.get("user_id") or data.get("uin") or sender.get("user_id") or ""
        )
        sender_name = str(
            data.get("nickname")
            or data.get("name")
            or sender.get("card")
            or sender.get("nickname")
            or sender_id
            or "某群友"
        )
        raw_content = data.get("content") if data.get("content") is not None else data.get("message")
        text, _ = parse_onebot_segments(raw_content, self_id)
        text = text.strip()[:400] or "[空消息]"
        ts_val = data.get("time") or node.get("time") or 0
        try:
            ts = float(ts_val)
        except (TypeError, ValueError):
            ts = 0.0
        out.append(
            {
                "sender_id": sender_id,
                "sender_name": sender_name[:32],
                "content": text,
                "time": ts,
            }
        )
    return out


def parse_onebot_message_rich(
    raw_message: Any, self_id: str
) -> tuple[str, bool, dict[str, Any]]:
    """解析 OneBot v11 消息段或 CQ 码，返回 `(可读文本, is_at_bot, 结构化元数据)`。

    元数据字段（均按需出现，无额外开销）：
    - `reply_to_pid`: 被引用消息的平台 message_id
    - `forwards`: 合并转发信息列表 `[{"forward_id": ..., "count": N, "items": [...]}]`
    """
    is_at_bot = False
    meta: dict[str, Any] = {}
    forwards: list[dict[str, Any]] = []

    if isinstance(raw_message, list):
        parts: list[str] = []
        for seg in raw_message:
            if not isinstance(seg, dict):
                continue
            seg_type = str(seg.get("type") or "")
            data = seg.get("data") or {}
            if seg_type == "text":
                parts.append(str(data.get("text", "")))
            elif seg_type == "at":
                qq = str(data.get("qq", ""))
                if qq == self_id:
                    is_at_bot = True
                    parts.append("@你")
                elif qq == "all":
                    parts.append("@全体成员")
                else:
                    name = data.get("name") or qq
                    parts.append(f"@{name}")
            elif seg_type == "image":
                parts.append(format_image_segment(data))
            elif seg_type == "face":
                raw_obj = data.get("raw") if isinstance(data.get("raw"), dict) else {}
                raw_txt = str(data.get("summary") or raw_obj.get("faceText") or "")
                parts.append(resolve_qq_face(data.get("id"), raw_text=raw_txt))
            elif seg_type in ("mface", "marketface", "superface"):
                parts.append(format_mface_segment(data))
            elif seg_type == "record":
                parts.append("[语音]")
            elif seg_type == "video":
                parts.append("[视频]")
            elif seg_type == "reply":
                rid = str(data.get("id") or "").strip()
                if rid and "reply_to_pid" not in meta:
                    meta["reply_to_pid"] = rid
                # 不在正文中硬编码泛化占位符，由展示层动态注入精准 `[回复 某人:"..."]`
            elif seg_type == "forward":
                fid = str(data.get("id") or data.get("resid") or "").strip()
                inline_nodes = normalize_forward_nodes(data.get("content"), self_id)
                f_entry: dict[str, Any] = {"forward_id": fid}
                if inline_nodes:
                    f_entry["items"] = inline_nodes
                    f_entry["count"] = len(inline_nodes)
                    parts.append(f"[合并转发({len(inline_nodes)}条)]")
                else:
                    parts.append("[合并转发]")
                forwards.append(f_entry)
            elif seg_type == "json":
                parts.append("[卡片消息]")
            else:
                parts.append(f"[{seg_type}]")
        if forwards:
            meta["forwards"] = forwards
        text = "".join(parts).strip()
        if not text and meta.get("reply_to_pid"):
            text = "[引用回复]"
        return text, is_at_bot, meta

    text = str(raw_message or "")
    for qq in _CQ_AT_RE.findall(text):
        if qq == self_id:
            is_at_bot = True
    m_reply = _CQ_REPLY_RE.search(text)
    if m_reply:
        meta["reply_to_pid"] = m_reply.group(1).strip()
    for fid in _CQ_FORWARD_RE.findall(text):
        forwards.append({"forward_id": fid.strip()})
    if forwards:
        meta["forwards"] = forwards

    text = _CQ_AT_RE.sub(lambda m: "@你" if m.group(1) == self_id else f"@{m.group(1)}", text)
    text = _CQ_IMAGE_RE.sub("[图片]", text)
    text = _CQ_FACE_RE.sub(
        lambda m: resolve_qq_face(m.group(1)) if m.group(1) else "[表情]", text
    )
    text = _CQ_MFACE_RE.sub("[大表情]", text)
    text = _CQ_REPLY_RE.sub("", text)
    text = _CQ_FORWARD_RE.sub("[合并转发]", text)
    cleaned = text.strip()
    if not cleaned and meta.get("reply_to_pid"):
        cleaned = "[引用回复]"
    return cleaned, is_at_bot, meta


def parse_onebot_segments(
    raw_message: Any, self_id: str
) -> tuple[str, bool]:
    """将 OneBot v11 消息（数组段或 CQ 码字符串）转为自然可读文本，并判断是否 @ 了机器人。"""
    text, is_at_bot, _meta = parse_onebot_message_rich(raw_message, self_id)
    return text, is_at_bot


class OneBotReverseWSTransport(BaseTransport):
    """OneBot v11 反向 WebSocket 通讯适配器。"""

    def __init__(self, cfg: TransportConfig, bot_cfg: BotIdentityConfig) -> None:
        super().__init__()
        self._cfg = cfg
        self._bot_cfg = bot_cfg
        self._server: Any = None
        self._connection: Any = None
        self._self_id = ""
        self._ws: Any = None
        self._pending_echo: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._group_list_echo: str | None = None
        self._group_names: dict[str, str] = {}
        self._ingress: asyncio.Queue[dict[str, Any] | list[tuple[str, str]]] = asyncio.Queue(
            maxsize=_INGRESS_CAPACITY
        )
        self._ingress_worker: asyncio.Task[None] | None = None
        self._group_lookups: dict[str, asyncio.Task[None]] = {}
        self._stopping = False

    async def start(self) -> None:
        try:
            from websockets.asyncio.server import serve  # type: ignore[import-not-found]
        except ImportError:
            import websockets  # type: ignore[import-not-found]

            serve = websockets.serve  # type: ignore[assignment]

        self._stopping = False
        self._server = await serve(
            self._handle_connection,
            self._cfg.ws_host,
            self._cfg.ws_port,
            ping_interval=30,
            ping_timeout=30,
            max_size=16 * 1024 * 1024,
        )
        logger.info(
            "OneBot v11 反向 WS 监听已启动: ws://%s:%s%s",
            self._cfg.ws_host,
            self._cfg.ws_port,
            self._cfg.ws_path,
        )

    async def stop(self) -> None:
        self._stopping = True
        websocket = self._connection
        self._disconnect()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        elif websocket is not None:
            await websocket.close()
        if self._ingress_worker is not None:
            await self._ingress.join()
            self._ingress_worker.cancel()
            await asyncio.gather(self._ingress_worker, return_exceptions=True)
            self._ingress_worker = None
        await asyncio.gather(*self._group_lookups.values(), return_exceptions=True)

    def _disconnect(self) -> None:
        self._ws = None
        self._group_list_echo = None
        for future in self._pending_echo.values():
            if not future.done():
                future.set_exception(ConnectionError("OneBot WS 连接已断开"))
        self._pending_echo.clear()
        for task in self._group_lookups.values():
            task.cancel()

    def _check_auth(self, websocket: Any) -> bool:
        expected = self._cfg.access_token
        if not expected:
            return True
        headers = None
        if hasattr(websocket, "request") and websocket.request is not None:
            headers = websocket.request.headers
        elif hasattr(websocket, "request_headers"):
            headers = websocket.request_headers
        if not headers:
            return False
        auth = headers.get("Authorization", "")
        return auth == f"Bearer {expected}" or auth == f"Token {expected}"

    async def _handle_connection(self, websocket: Any, *_args: Any) -> None:
        if not self._check_auth(websocket):
            logger.warning("拒绝未授权的 OneBot WS 连接")
            await websocket.close(code=1008, reason="Unauthorized")
            return

        if self._stopping or self._connection is not None:
            await websocket.close(code=1013, reason="OneBot connection unavailable")
            return
        self._connection = websocket
        sync_task: asyncio.Task[None] | None = None
        try:
            async with asyncio.timeout(10.0) as identity_timeout:
                async for raw in websocket:
                    if self._stopping:
                        break
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(data, dict):
                        continue
                    echo = data.get("echo")
                    account = _positive_qq_id(data.get("self_id"))
                    expected = self._self_id or self._bot_cfg.self_id
                    if "self_id" in data and (
                        not account or (expected not in ("", "0") and account != expected)
                    ):
                        logger.warning("拒绝 OneBot WS 连接：self_id 与机器人账号不符")
                        if self._ws is websocket:
                            self._disconnect()
                        await websocket.close(code=1008, reason="OneBot account mismatch")
                        break
                    if self._ws is None:
                        if not account or isinstance(echo, str):
                            continue
                        self._self_id = account
                        if self._bot_cfg.self_id in ("", "0"):
                            self._bot_cfg.self_id = account
                        identity_timeout.reschedule(None)
                        if self._ingress_worker is None:
                            self._ingress_worker = asyncio.create_task(self._run_ingress())
                        self._ws = websocket
                        logger.info("OneBot 客户端已建立反向 WS 连接（账号已核对）")
                        sync_task = asyncio.create_task(self._sync_group_list())
                    # API 调用回包通过 echo 匹配，不受入站队列积压影响。
                    if isinstance(echo, str):
                        fut = self._pending_echo.pop(echo, None)
                        if echo == self._group_list_echo and fut is not None:
                            self._queue_group_list(data)
                        if fut is not None and not fut.done():
                            fut.set_result(data)
                        continue
                    if data.get("post_type") not in ("message", "notice"):
                        continue
                    if self._ingress.full():
                        # recv 可能连续返回已缓冲的帧，先让持久化 worker 有机会追上。
                        await asyncio.sleep(0)
                        if self._ws is not websocket:
                            break
                    try:
                        self._ingress.put_nowait(data)
                    except asyncio.QueueFull:
                        # 等队列腾空会让依赖 echo 的消费者互等。
                        logger.warning("OneBot 入站队列已满，关闭连接以限制积压")
                        self._disconnect()
                        await websocket.close(code=1013, reason="OneBot ingress overloaded")
                        break
        except TimeoutError:
            await websocket.close(code=1008, reason="OneBot account not identified")
        except Exception as exc:
            logger.warning("OneBot WS 连接断开: %s", exc)
        finally:
            if self._ws is websocket:
                self._disconnect()
            if sync_task is not None:
                sync_task.cancel()
                await asyncio.gather(sync_task, return_exceptions=True)
            self._connection = None

    async def _run_ingress(self) -> None:
        while True:
            item = await self._ingress.get()
            try:
                if isinstance(item, list):
                    previous_names = self._group_names
                    self._group_names = {}
                    for chat_id, name in item:
                        group_id = chat_id[6:]
                        known_name = name or previous_names.get(group_id)
                        if known_name:
                            self._group_names[group_id] = known_name
                    await self._dispatch_groups_sync(item)
                else:
                    await self._handle_event(item)
            except Exception:
                logger.exception("处理 OneBot 入站事件失败")
            finally:
                self._ingress.task_done()
            if not self._ingress.empty():
                # 即使消息回调未挂起，也给 echo 和已投递的旁路钩子运行机会。
                await asyncio.sleep(0)

    async def _call_api(
        self, action: str, params: dict[str, Any], timeout: float = 15.0
    ) -> dict[str, Any]:
        websocket = self._ws
        if websocket is None:
            raise RuntimeError("OneBot 客户端尚未连接，无法发送动作")
        echo = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_echo[echo] = fut
        if action == "get_group_list":
            self._group_list_echo = echo
        payload = {"action": action, "params": params, "echo": echo}
        # send 本身也可能阻塞或失败，必须同样受超时与清理保护。
        try:
            async with asyncio.timeout(timeout):
                await websocket.send(json.dumps(payload, ensure_ascii=False))
                return await fut
        finally:
            self._pending_echo.pop(echo, None)
            if self._group_list_echo == echo:
                self._group_list_echo = None
            if not fut.done():
                fut.cancel()
            elif not fut.cancelled():
                fut.exception()  # send 抛错时，断开通知可能已给此 future 设置异常。

    def _request_group_name(self, group_id: str) -> None:
        websocket = self._ws
        if (
            websocket is None or group_id in self._group_names
            or group_id in self._group_lookups or len(self._group_lookups) >= _GROUP_LOOKUP_LIMIT
        ):
            return
        task = asyncio.create_task(self._resolve_group_name(websocket, group_id))
        self._group_lookups[group_id] = task
        task.add_done_callback(lambda _: self._group_lookups.pop(group_id))

    async def _resolve_group_name(self, websocket: Any, group_id: str) -> None:
        try:
            if self._ws is not websocket:
                return
            res = await self._call_api("get_group_info", {"group_id": int(group_id)}, timeout=5.0)
            data = res.get("data")
            if self._ws is not websocket or res.get("status") != "ok" or res.get("retcode", 0) != 0:
                return
            name = data.get("group_name") if isinstance(data, dict) else None
            if isinstance(name, str) and name.strip():
                self._group_names[group_id] = name
                await self._dispatch_group_event("renamed", f"group:{group_id}", name)
        except Exception as exc:
            logger.debug("查询 OneBot 群名失败: %s", exc)

    async def _sync_group_list(self) -> None:
        """连接后请求完整群列表；回包在接收时按入站顺序入队。"""
        try:
            await self._call_api("get_group_list", {}, timeout=10.0)
        except Exception as exc:
            logger.warning("同步 OneBot 群列表失败（不影响后续消息收发）: %s", exc)

    def _queue_group_list(self, result: dict[str, Any]) -> None:
        items = result.get("data")
        if result.get("status") != "ok" or result.get("retcode", 0) != 0 or not isinstance(items, list):
            return
        groups: list[tuple[str, str]] = []
        for group in items:
            gid = _positive_qq_id(group.get("group_id")) if isinstance(group, dict) else ""
            if not gid:
                return  # 不用不完整的快照推断旧群已退出。
            if self._bot_cfg.allowed_groups and gid not in self._bot_cfg.allowed_groups:
                continue
            name = group.get("group_name")
            groups.append((f"group:{gid}", name.strip() if isinstance(name, str) else ""))
        try:
            self._ingress.put_nowait(groups)
        except asyncio.QueueFull:
            logger.warning("OneBot 入站队列已满，跳过本次群列表同步")

    async def _handle_event(self, event: dict[str, Any]) -> None:
        self_id = self._self_id

        post_type = event.get("post_type")
        if post_type == "notice":
            await self._handle_notice_event(event, self_id)
            return
        if post_type != "message":
            return

        message_type = event.get("message_type")
        if message_type == "group":
            group_id = _positive_qq_id(event.get("group_id"))
            if not group_id or (self._bot_cfg.allowed_groups and group_id not in self._bot_cfg.allowed_groups):
                return
            chat_id = f"group:{group_id}"
            chat_name = self._group_names.get(group_id, "")
        elif message_type != "private":
            return
        sender = event.get("sender")
        if not isinstance(sender, dict):
            sender = {}
        sender_id = str(event.get("user_id") or sender.get("user_id") or "")
        if not sender_id or sender_id == self_id:
            return

        sender_name = str(sender.get("card") or sender.get("nickname") or sender_id)
        content, is_at_bot, parsed_meta = parse_onebot_message_rich(event.get("message"), self_id)
        if not content:
            return

        if message_type == "private":
            chat_id = f"private:{sender_id}"
            chat_name = sender_name
        if parsed_meta:
            event = dict(event)
            event["_katbot_meta"] = parsed_meta

        msg = Message(
            chat_id=chat_id,
            chat_type=message_type,
            sender_id=sender_id,
            sender_name=sender_name,
            content=content,
            platform_msg_id=str(event.get("message_id") or ""),
            is_self=False,
            is_at_bot=message_type == "group" and is_at_bot,
            created_at=float(event.get("time") or time.time()),
            raw=event,
        )
        await self._dispatch_incoming(msg, chat_name)
        if message_type == "group":
            self._request_group_name(group_id)

    async def _handle_notice_event(self, event: dict[str, Any], self_id: str) -> None:
        """处理 OneBot v11 通知：自身进/退群、被戳一戳（poke）、消息被贴表情（group_msg_emoji_like）。"""
        notice_type = str(event.get("notice_type") or "")
        sub_type = str(event.get("sub_type") or "")
        ts = float(event.get("time") or time.time())

        # 1. 被戳一戳（群聊或私聊）
        if notice_type == "notify" and sub_type == "poke":
            target_uid = str(event.get("target_id") or "")
            actor_uid = str(event.get("user_id") or "")
            if not target_uid or target_uid != self_id or not actor_uid or actor_uid == self_id:
                return
            raw_gid = event.get("group_id")
            action_txt = str(event.get("action") or "戳了戳").strip() or "戳了戳"
            suffix_txt = str(event.get("suffix") or "").strip()
            poke_text = f"[{action_txt}你{suffix_txt}]"
            if raw_gid not in (None, "", 0, "0"):
                gid = str(raw_gid)
                if self._bot_cfg.allowed_groups and gid not in self._bot_cfg.allowed_groups:
                    return
                chat_id = f"group:{gid}"
                chat_name = self._group_names.get(gid, "")
                msg = Message(
                    chat_id=chat_id,
                    chat_type="group",
                    sender_id=actor_uid,
                    sender_name=actor_uid,
                    content=poke_text,
                    is_self=False,
                    is_at_bot=False,
                    created_at=ts,
                    raw={"_katbot_meta": {"notice_kind": "poke"}},
                )
                await self._dispatch_incoming(msg, chat_name)
                self._request_group_name(gid)
            else:
                chat_id = f"private:{actor_uid}"
                msg = Message(
                    chat_id=chat_id,
                    chat_type="private",
                    sender_id=actor_uid,
                    sender_name=actor_uid,
                    content=poke_text,
                    is_self=False,
                    is_at_bot=False,
                    created_at=ts,
                    raw={"_katbot_meta": {"notice_kind": "poke"}},
                )
                await self._dispatch_incoming(msg, actor_uid)
            return

        # 2. 群消息被贴表情回应（LLBot/NapCat group_msg_emoji_like）
        if notice_type == "group_msg_emoji_like":
            if event.get("is_add") is False:
                return
            actor_uid = str(event.get("user_id") or "")
            raw_gid = event.get("group_id")
            target_pid = str(event.get("message_id") or "")
            if not actor_uid or actor_uid == self_id or raw_gid in (None, "", 0, "0") or not target_pid:
                return
            gid = str(raw_gid)
            if self._bot_cfg.allowed_groups and gid not in self._bot_cfg.allowed_groups:
                return
            likes = event.get("likes") or []
            emoji_labels: list[str] = []
            if isinstance(likes, list):
                for lk in likes[:5]:
                    if isinstance(lk, dict) and lk.get("emoji_id") is not None:
                        emoji_labels.append(resolve_emoji_like(lk["emoji_id"]))
            if not emoji_labels:
                return
            chat_id = f"group:{gid}"
            chat_name = self._group_names.get(gid, "")
            emojis_str = " ".join(emoji_labels)
            msg = Message(
                chat_id=chat_id,
                chat_type="group",
                sender_id=actor_uid,
                sender_name=actor_uid,
                content=f"[给你的消息贴了表情 {emojis_str}]",
                is_self=False,
                is_at_bot=False,
                created_at=ts,
                raw={
                    "_katbot_emoji_like": {
                        "target_pid": target_pid,
                        "emojis": emojis_str,
                    },
                    "_katbot_meta": {
                        "notice_kind": "emoji_like",
                        "reply_to_pid": target_pid,
                    },
                },
            )
            await self._dispatch_incoming(msg, chat_name)
            self._request_group_name(gid)
            return

        # 3. 机器人自身进群 / 退群
        target_uid = str(event.get("user_id") or "")
        if not target_uid or target_uid != self_id:
            return

        group_id = str(event.get("group_id") or "")
        if not group_id:
            return

        chat_id = f"group:{group_id}"

        if notice_type == "group_increase":
            if self._bot_cfg.allowed_groups and group_id not in self._bot_cfg.allowed_groups:
                return
            group_name = self._group_names.get(group_id, "")
            await self._dispatch_group_event("joined", chat_id, group_name, sub_type)
            self._request_group_name(group_id)
        elif notice_type == "group_decrease":
            task = self._group_lookups.get(group_id)
            if task is not None:
                task.cancel()
            group_name = self._group_names.pop(group_id, f"群{group_id}")
            await self._dispatch_group_event("left", chat_id, group_name, sub_type)

    async def send_message(
        self,
        chat_id: str,
        text: str,
        *,
        reply_platform_msg_id: str | None = None,
    ) -> str:
        chat_type, raw_id = _parse_chat_id(chat_id)
        segments: list[dict[str, Any]] = []
        if reply_platform_msg_id:
            segments.append({"type": "reply", "data": {"id": reply_platform_msg_id}})
        segments.extend(parse_text_with_qq_faces(text))

        if chat_type == "group":
            res = await self._call_api(
                "send_group_msg",
                {"group_id": int(raw_id), "message": segments},
            )
        else:
            res = await self._call_api(
                "send_private_msg",
                {"user_id": int(raw_id), "message": segments},
            )
        status = res.get("status")
        retcode = res.get("retcode", 0)
        if status != "ok" or retcode != 0:
            err_detail = res.get("wording") or res.get("msg") or ""
            raise RuntimeError(
                f"OneBot 发送失败 (status={status}, retcode={retcode}): {err_detail}"
            )
        return str((res.get("data") or {}).get("message_id") or "")

    async def react_emoji(self, platform_msg_id: str, emoji_id: str) -> bool:
        try:
            res = await self._call_api(
                "set_msg_emoji_like",
                {"message_id": int(platform_msg_id), "emoji_id": str(emoji_id)},
            )
            return res.get("status") == "ok"
        except Exception as exc:
            logger.debug("贴表情失败: %s", exc)
            return False

    async def send_poke(self, chat_id: str, target_user_id: str) -> bool:
        chat_type, raw_id = _parse_chat_id(chat_id)
        try:
            if chat_type == "group":
                res = await self._call_api(
                    "group_poke",
                    {"group_id": int(raw_id), "user_id": int(target_user_id)},
                )
            else:
                res = await self._call_api("friend_poke", {"user_id": int(target_user_id)})
            return res.get("status") == "ok"
        except Exception as exc:
            logger.debug("戳一戳失败: %s", exc)
            return False

    async def get_forward_messages(self, forward_id: str) -> list[dict[str, Any]]:
        """通过 OneBot get_forward_msg 拉取合并转发内部记录（3s 短超时，失败静默降级）。"""
        fid = str(forward_id or "").strip()
        if not fid or self._ws is None:
            return []
        try:
            res = await self._call_api("get_forward_msg", {"id": fid, "message_id": fid}, timeout=3.0)
            if res.get("status") != "ok" or res.get("retcode", 0) != 0:
                return []
            data = res.get("data") or {}
            raw_nodes = data.get("messages") or data.get("message") or []
            return normalize_forward_nodes(raw_nodes, self._bot_cfg.self_id)
        except Exception as exc:
            logger.debug("拉取合并转发失败 (id=%s): %s", fid, exc)
            return []

    async def get_message_by_id(self, platform_msg_id: str) -> dict[str, Any] | None:
        """通过 OneBot get_msg 兜底查询不在本地库中的被引用历史消息。"""
        pid = str(platform_msg_id or "").strip()
        if not pid or self._ws is None:
            return None
        try:
            msg_id_val: Any = int(pid) if pid.lstrip("-").isdigit() else pid
            res = await self._call_api("get_msg", {"message_id": msg_id_val}, timeout=3.0)
            data = res.get("data")
            if (
                res.get("status") != "ok" or res.get("retcode", 0) != 0
                or not isinstance(data, dict) or str(data.get("message_id")) != pid
            ):
                return None
            sender = data.get("sender") if isinstance(data.get("sender"), dict) else {}
            sender_id = _positive_qq_id(sender.get("user_id")) or _positive_qq_id(data.get("user_id"))
            message_type = data.get("message_type")
            if message_type == "group":
                source_id = _positive_qq_id(data.get("group_id"))
            elif message_type == "private" and not data.get("group_id"):
                self_id = _positive_qq_id(self._bot_cfg.self_id)
                target_id = _positive_qq_id(data.get("target_id"))
                if not self_id or not sender_id:
                    return None
                if sender_id == self_id:
                    source_id = target_id if target_id != self_id else ""
                else:
                    source_id = sender_id if not data.get("target_id") or target_id == self_id else ""
            else:
                return None
            raw_time = data.get("time")
            if not source_id or type(raw_time) not in (int, float, str):
                return None
            ts = float(raw_time)
            if not math.isfinite(ts) or ts <= 0:
                return None
            sender_name = str(sender.get("card") or sender.get("nickname") or sender_id or "某群友")
            text, _ = parse_onebot_segments(data.get("message"), self._bot_cfg.self_id)
            return {
                "platform_msg_id": pid,
                "chat_id": f"{message_type}:{source_id}",
                "sender_id": sender_id,
                "sender_name": sender_name,
                "content": text or "[空消息]",
                "time": ts,
            }
        except Exception as exc:
            logger.debug("拉取单条历史消息失败 (id=%s): %s", pid, exc)
            return None
