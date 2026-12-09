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
        self._ws: Any = None
        self._pending_echo: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._group_names: dict[str, str] = {}

    async def start(self) -> None:
        try:
            from websockets.asyncio.server import serve  # type: ignore[import-not-found]
        except ImportError:
            import websockets  # type: ignore[import-not-found]

            serve = websockets.serve  # type: ignore[assignment]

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
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        for fut in self._pending_echo.values():
            if not fut.done():
                fut.cancel()
        self._pending_echo.clear()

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

        logger.info("OneBot 客户端（LLBot）已建立反向 WS 连接")
        self._ws = websocket
        # 连上后异步同步一次完整在群列表，自动对齐离线期间的进/退群变化
        asyncio.create_task(self._sync_group_list())
        try:
            async for raw in websocket:
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict):
                    continue
                # API 调用回包通过 echo 匹配
                echo = data.get("echo")
                if echo and echo in self._pending_echo:
                    fut = self._pending_echo.pop(echo)
                    if not fut.done():
                        fut.set_result(data)
                    continue
                # 事件上报异步派发，不阻塞 WS 收包循环
                asyncio.create_task(self._handle_event(data))
        except Exception as exc:
            logger.warning("OneBot WS 连接断开: %s", exc)
        finally:
            if self._ws is websocket:
                self._ws = None
                for fut in list(self._pending_echo.values()):
                    if not fut.done():
                        fut.set_exception(ConnectionError("OneBot WS 连接已断开"))
                self._pending_echo.clear()

    async def _call_api(
        self, action: str, params: dict[str, Any], timeout: float = 15.0
    ) -> dict[str, Any]:
        if self._ws is None:
            raise RuntimeError("OneBot 客户端尚未连接，无法发送动作")
        echo = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_echo[echo] = fut
        payload = {"action": action, "params": params, "echo": echo}
        await self._ws.send(json.dumps(payload, ensure_ascii=False))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending_echo.pop(echo, None)

    async def _resolve_group_name(self, group_id: str) -> str:
        if group_id in self._group_names:
            return self._group_names[group_id]
        try:
            res = await self._call_api("get_group_info", {"group_id": int(group_id)}, timeout=5.0)
            name = (res.get("data") or {}).get("group_name") or f"群{group_id}"
            self._group_names[group_id] = str(name)
            return str(name)
        except Exception:
            return f"群{group_id}"

    async def _sync_group_list(self) -> None:
        """向 OneBot 拉取当前在群列表，过滤白名单后同步给上层。"""
        await asyncio.sleep(0.5)
        try:
            res = await self._call_api("get_group_list", {}, timeout=10.0)
            items = res.get("data") or []
            if not isinstance(items, list):
                return
            groups: list[tuple[str, str]] = []
            for g in items:
                if not isinstance(g, dict) or not g.get("group_id"):
                    continue
                gid = str(g["group_id"])
                if self._bot_cfg.allowed_groups and gid not in self._bot_cfg.allowed_groups:
                    continue
                gname = str(g.get("group_name") or f"群{gid}")
                self._group_names[gid] = gname
                groups.append((f"group:{gid}", gname))
            await self._dispatch_groups_sync(groups)
        except Exception as exc:
            logger.warning("同步 OneBot 群列表失败（不影响后续消息收发）: %s", exc)

    async def _handle_event(self, event: dict[str, Any]) -> None:
        self_id = str(event.get("self_id") or self._bot_cfg.self_id)
        if self_id and self_id != "0" and self._bot_cfg.self_id in ("", "0"):
            self._bot_cfg.self_id = self_id

        post_type = event.get("post_type")
        if post_type == "notice":
            await self._handle_notice_event(event, self_id)
            return
        if post_type != "message":
            return

        message_type = event.get("message_type")
        sender = event.get("sender") or {}
        sender_id = str(event.get("user_id") or sender.get("user_id") or "")
        if sender_id == self_id:
            return

        sender_name = str(sender.get("card") or sender.get("nickname") or sender_id)
        content, is_at_bot, parsed_meta = parse_onebot_message_rich(event.get("message"), self_id)
        if not content:
            return

        # 合并转发零 LLM 成本拉取条数与轻量化缓存（仅本地 OneBot IPC，3s 超时失败优雅降级）
        forwards = parsed_meta.get("forwards")
        if isinstance(forwards, list):
            for f_entry in forwards:
                if not isinstance(f_entry, dict):
                    continue
                if "items" not in f_entry and f_entry.get("forward_id"):
                    fetched = await self.get_forward_messages(str(f_entry["forward_id"]))
                    if fetched:
                        f_entry["items"] = fetched
                        f_entry["count"] = len(fetched)
                        content = content.replace("[合并转发]", f"[合并转发({len(fetched)}条)]", 1)

        if parsed_meta:
            event = dict(event)
            event["_katbot_meta"] = parsed_meta

        platform_msg_id = str(event.get("message_id") or "")
        ts = float(event.get("time") or time.time())

        if message_type == "group":
            raw_gid = event.get("group_id")
            if raw_gid is None or not str(raw_gid).strip():
                return
            group_id = str(raw_gid).strip()
            if self._bot_cfg.allowed_groups and group_id not in self._bot_cfg.allowed_groups:
                return
            chat_id = f"group:{group_id}"
            chat_name = await self._resolve_group_name(group_id)
            msg = Message(
                chat_id=chat_id,
                chat_type="group",
                sender_id=sender_id,
                sender_name=sender_name,
                content=content,
                platform_msg_id=platform_msg_id,
                is_self=False,
                is_at_bot=is_at_bot,
                created_at=ts,
                raw=event,
            )
            await self._dispatch_incoming(msg, chat_name)
        elif message_type == "private":
            chat_id = f"private:{sender_id}"
            msg = Message(
                chat_id=chat_id,
                chat_type="private",
                sender_id=sender_id,
                sender_name=sender_name,
                content=content,
                platform_msg_id=platform_msg_id,
                is_self=False,
                is_at_bot=False,
                created_at=ts,
                raw=event,
            )
            await self._dispatch_incoming(msg, sender_name)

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
                chat_name = await self._resolve_group_name(gid)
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
            chat_name = await self._resolve_group_name(gid)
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
            group_name = await self._resolve_group_name(group_id)
            await self._dispatch_group_event("joined", chat_id, group_name, sub_type)
        elif notice_type == "group_decrease":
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
        segments.append({"type": "text", "data": {"text": text}})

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
            if not isinstance(data, dict):
                return None
            sender = data.get("sender") if isinstance(data.get("sender"), dict) else {}
            sender_id = str(data.get("user_id") or sender.get("user_id") or "")
            sender_name = str(sender.get("card") or sender.get("nickname") or sender_id or "某群友")
            text, _ = parse_onebot_segments(data.get("message"), self._bot_cfg.self_id)
            return {
                "platform_msg_id": pid,
                "sender_id": sender_id,
                "sender_name": sender_name,
                "content": text or "[空消息]",
                "time": float(data.get("time") or 0.0),
            }
        except Exception as exc:
            logger.debug("拉取单条历史消息失败 (id=%s): %s", pid, exc)
            return None
