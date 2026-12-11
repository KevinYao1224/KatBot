from __future__ import annotations

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import unittest
from unittest.mock import patch

from katbot.app import KatBotApp
from katbot.capabilities.base import Capability
from katbot.config import KatBotConfig
from katbot.llm.mock_llm import MockLLMClient
from katbot.store.models import Message
from katbot.transport.onebot_ws import OneBotReverseWSTransport


class _Socket:
    def __init__(self) -> None:
        self.incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self.actions: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.close_code: int | None = None

    def __aiter__(self) -> _Socket:
        return self

    async def __anext__(self) -> str:
        frame = await self.incoming.get()
        if frame is None:
            raise StopAsyncIteration
        return frame

    async def send(self, payload: str) -> None:
        self.actions.put_nowait(json.loads(payload))

    async def close(self, code: int = 1000, **_kwargs: Any) -> None:
        self.close_code = code
        self.disconnect()

    def disconnect(self) -> None:
        self.incoming.put_nowait(None)

    def push(self, **event: Any) -> None:
        self.incoming.put_nowait(json.dumps(event))

    def identify(self, account: int = 999) -> None:
        self.push(post_type="meta_event", meta_event_type="lifecycle", sub_type="connect", self_id=account)

    def message(self, ident: int, *, group: int = 900, text: str = "hi") -> None:
        self.push(
            post_type="message", message_type="group", group_id=group,
            user_id=222, self_id=999, message_id=ident, message=text,
        )

    def echo(self, action: dict[str, Any], *, data: Any, status: str = "ok", retcode: int = 0) -> None:
        self.push(echo=action["echo"], status=status, retcode=retcode, data=data)

    async def next_action(self, expected: str) -> dict[str, Any]:
        action = await asyncio.wait_for(self.actions.get(), 2)
        if action["action"] != expected:
            raise AssertionError(f"Expected {expected}, got {action['action']}")
        return action


from tests.helpers import AsyncTestCase, make_test_config


class OneBotProtocolAndFacesTests(AsyncTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.cfg = make_test_config(self._tmp_dir / "ob", self_id="999")

    def _make_app(self) -> tuple[KatBotApp, OneBotReverseWSTransport]:
        transport = OneBotReverseWSTransport(self.cfg.transport, self.cfg.bot)
        app = KatBotApp(self.cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        self.addAsyncCleanup(app.stop)
        return app, transport

    async def test_persists_in_receive_order_without_waiting_for_metadata(self) -> None:
        self.cfg.bot.allowed_groups = ["900"]
        app, transport = self._make_app()
        app.db.upsert_chat("group:900", "group", "已有群名")
        renamed = asyncio.Event()

        async def on_group_event(kind: str, chat_id: str, name: str, detail: str) -> None:
            await app._handle_group_event(kind, chat_id, name, detail)
            if kind == "renamed":
                renamed.set()

        transport.set_on_group_event(on_group_event)
        socket = _Socket()
        socket.identify()
        connection = asyncio.create_task(transport._handle_connection(socket))
        await socket.next_action("get_group_list")  # 故意不回复群列表。
        socket.message(1, group=901, text="[CQ:forward,id=blocked]")
        socket.message(2, text="[CQ:forward,id=visible]")
        socket.message(3, text="后收到的普通消息")
        lookup = await socket.next_action("get_group_info")
        self.assertEqual(lookup["params"], {"group_id": 900})
        await asyncio.wait_for(transport._ingress.join(), 2)
        rows = app.db.get_latest_messages("group:900", 5)
        self.assertEqual([m.platform_msg_id for m in rows], ["2", "3"])
        self.assertEqual(rows[0].raw["_katbot_meta"]["forwards"], [{"forward_id": "visible"}])
        self.assertIsNone(app.db.get_chat("group:901"))
        self.assertEqual(app.db.get_chat("group:900").name, "已有群名")

        inspection = asyncio.create_task(transport.get_forward_messages("visible"))
        forward = await socket.next_action("get_forward_msg")
        socket.echo(forward, data={"messages": [{"user_id": 222, "content": "转发原文"}]})
        self.assertEqual((await asyncio.wait_for(inspection, 2))[0]["content"], "转发原文")
        socket.echo(lookup, data={"group_id": 900, "group_name": "补充后的群名"})
        await asyncio.wait_for(renamed.wait(), 2)
        self.assertEqual(app.db.get_chat("group:900").name, "补充后的群名")
        socket.disconnect()
        await asyncio.wait_for(connection, 2)

    async def test_echo_at_capacity_overload_reconnect_and_shutdown_drain(self) -> None:
        with patch("katbot.transport.onebot_ws._INGRESS_CAPACITY", 2):
            transport = OneBotReverseWSTransport(self.cfg.transport, self.cfg.bot)
        transport._group_names["900"] = "known"
        recorded: list[str] = []
        pending_failed = asyncio.Event()
        released = asyncio.Event()
        self.addAsyncCleanup(transport.stop)

        async def persist(message: Message, _name: str) -> None:
            if message.platform_msg_id == "1":
                response = await transport.send_message("group:900", "first")
                self.assertEqual(response, "301")
            elif message.platform_msg_id == "2":
                try:
                    await transport.send_message("group:900", "second")
                except ConnectionError:
                    pending_failed.set()
            elif message.platform_msg_id == "3":
                await released.wait()
            recorded.append(message.platform_msg_id)

        transport.set_on_message(persist)
        first = _Socket()
        first.identify()
        connection = asyncio.create_task(transport._handle_connection(first))
        try:
            await first.next_action("get_group_list")
            first.message(1)
            first_send = await first.next_action("send_group_msg")
            first.message(2)
            first.message(3)
            first.echo(first_send, data={"message_id": 301})
            await first.next_action("send_group_msg")  # echo must bypass the full queue.
            first.message(4)
            first.message(5)  # 超过容量；此前接纳的 1..4 不丢失。
            await asyncio.wait_for(connection, 2)
            self.assertEqual(first.close_code, 1013)
            await asyncio.wait_for(pending_failed.wait(), 2)
            second = _Socket()
            second.identify()
            replacement = asyncio.create_task(transport._handle_connection(second))
            await second.next_action("get_group_list")
            second.message(6)
            second.disconnect()
            await asyncio.wait_for(replacement, 2)
            released.set()
            await asyncio.wait_for(transport.stop(), 2)
            self.assertEqual(recorded, ["1", "2", "3", "4", "6"])
        finally:
            released.set()

    async def test_invalid_group_snapshot_preserves_membership_valid_snapshot_respects_notice_order(self) -> None:
        app, transport = self._make_app()
        app.db.upsert_chat("group:900", "group", "原来的群")
        cases = [
            {"status": "failed", "retcode": 100, "data": []},
            {"status": "ok", "retcode": 1, "data": []},
            {"status": "ok", "retcode": 0, "data": None},
            {"status": "ok", "retcode": 0, "data": [{"unrecognized": True}]},
        ]
        for result in cases:
            with self.subTest(result=result):
                socket = _Socket()
                socket.identify()
                connection = asyncio.create_task(transport._handle_connection(socket))
                request = await socket.next_action("get_group_list")
                socket.echo(request, **result)
                socket.disconnect()
                await asyncio.wait_for(connection, 2)
                await asyncio.wait_for(transport._ingress.join(), 2)
                self.assertEqual(app.db.get_chat("group:900").status, "active")

        socket = _Socket()
        socket.identify()
        connection = asyncio.create_task(transport._handle_connection(socket))
        request = await socket.next_action("get_group_list")
        socket.echo(request, data=[])
        socket.push(post_type="notice", notice_type="group_increase", user_id=999, group_id=901)
        socket.disconnect()
        await asyncio.wait_for(connection, 2)
        await asyncio.wait_for(transport._ingress.join(), 2)
        self.assertEqual(app.db.get_chat("group:900").status, "left")
        self.assertEqual(app.db.get_chat("group:901").status, "active")

    async def test_onebot_rejects_other_accounts_before_sync_or_outbound(self) -> None:
        for configured in ("999", "0"):
            with self.subTest(configured=configured):
                self.cfg.bot.self_id = configured
                app, transport = self._make_app()
                app.db.upsert_chat("group:900", "group", "原来的群")
                if configured == "0":
                    first = _Socket()
                    first.identify()
                    connection = asyncio.create_task(transport._handle_connection(first))
                    request = await first.next_action("get_group_list")
                    first.echo(request, data=[{"group_id": 900}])
                    first.disconnect()
                    await asyncio.wait_for(connection, 2)
                    self.assertEqual(self.cfg.bot.self_id, "999")

                other = _Socket()
                connection = asyncio.create_task(transport._handle_connection(other))
                try:
                    await asyncio.sleep(0)  # Let the authorized socket wait for an identity frame.
                    self.assertTrue(other.actions.empty())
                    with self.assertRaises(RuntimeError):
                        await asyncio.wait_for(transport.send_message("group:900", "not yet"), 2)
                    other.identify(123)
                    other.push(
                        post_type="notice", notice_type="group_decrease",
                        self_id=123, user_id=123, group_id=900,
                    )
                    await asyncio.wait_for(connection, 2)
                    await asyncio.wait_for(transport._ingress.join(), 2)
                    self.assertEqual(other.close_code, 1008)
                    self.assertTrue(other.actions.empty())
                    self.assertEqual(app.db.get_chat("group:900").status, "active")
                finally:
                    connection.cancel()
                    await asyncio.gather(connection, return_exceptions=True)

    async def test_slow_capability_cannot_delay_persistence_or_outlive_app_stop(self) -> None:
        started = asyncio.Event()
        stopped = asyncio.Event()
        invoked: list[str] = []

        class SlowCapability(Capability):
            async def on_message(self, msg: Message, app: KatBotApp) -> None:
                invoked.append(msg.content)
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    stopped.set()

        transport = OneBotReverseWSTransport(self.cfg.transport, self.cfg.bot)
        app = KatBotApp(self.cfg, transport=transport, llm=MockLLMClient(), capabilities=[SlowCapability()])
        try:
            with patch("katbot.app._CAPABILITY_MESSAGE_LIMIT", 1):
                for content in ("first", "second"):
                    await app._handle_incoming_message(
                        Message(
                            chat_id="group:900", chat_type="group", sender_id="222",
                            sender_name="群友", content=content,
                        ),
                        "群名",
                    )
                    await asyncio.wait_for(started.wait(), 2)
            rows = app.db.get_latest_messages("group:900", 2)
            self.assertEqual([row.content for row in rows], ["first", "second"])
        finally:
            await asyncio.wait_for(app.stop(), 2)
        self.assertEqual(invoked, ["first"])
        self.assertTrue(stopped.is_set())

    async def test_get_msg_returns_only_verifiable_source_and_time(self) -> None:
        transport = OneBotReverseWSTransport(self.cfg.transport, self.cfg.bot)
        socket = _Socket()
        socket.identify()
        self.addAsyncCleanup(transport.stop)
        connection = asyncio.create_task(transport._handle_connection(socket))
        await socket.next_action("get_group_list")

        async def fetch(**source: Any) -> dict[str, Any] | None:
            request = asyncio.create_task(transport.get_message_by_id("120"))
            action = await socket.next_action("get_msg")
            data = {"message_id": 120, "time": 100, "message": "历史消息", "sender": {"user_id": 222}}
            data.update(source)
            socket.echo(action, data=data)
            return await asyncio.wait_for(request, 2)

        group = await fetch(message_type="group", group_id=900)
        self.assertEqual((group["chat_id"], group["time"]), ("group:900", 100.0))
        private = await fetch(message_type="private")
        self.assertEqual(private["chat_id"], "private:222")
        self.assertIsNone(await fetch(message_type="group"))
        self.assertIsNone(await fetch(message_type="private", sender={"user_id": 999}))
        self.assertIsNone(await fetch(message_type="group", group_id=900, time="NaN"))
        self.assertIsNone(await fetch(message_type="group", group_id=900, message_id=121))
        socket.disconnect()
        await asyncio.wait_for(connection, 2)

    async def test_outbound_qq_yellow_faces_segments_and_240_face_react_resolution(self) -> None:
        """验证出站文本中的 [表情:名称] / [表情-别名] / [表情#ID] 自动拆分为 OneBot face 段，且贴表情支持全量 240+ 小黄脸。"""
        from katbot.tools.builtin_chat import _resolve_quick_emoji_id
        from katbot.transport.qq_faces import parse_text_with_qq_faces, resolve_qq_face_id

        # 1. 名称与口语同义词双向解析（未知商城表情包保持 None 不误转）
        self.assertEqual(resolve_qq_face_id("笑哭"), 182)
        self.assertEqual(resolve_qq_face_id("破涕为笑"), 182)
        self.assertEqual(resolve_qq_face_id("doge"), 179)
        self.assertEqual(resolve_qq_face_id("狗头"), 179)
        self.assertEqual(resolve_qq_face_id("捂脸"), 264)
        self.assertEqual(resolve_qq_face_id("斜眼笑"), 178)
        self.assertIsNone(resolve_qq_face_id("龙图不存在"))

        segs = parse_text_with_qq_faces("笑死[表情:笑哭]真的离谱[表情-狗头][表情:未知大表情][表情#277]")
        self.assertEqual(
            segs,
            [
                {"type": "text", "data": {"text": "笑死"}},
                {"type": "face", "data": {"id": "182"}},
                {"type": "text", "data": {"text": "真的离谱"}},
                {"type": "face", "data": {"id": "179"}},
                {"type": "text", "data": {"text": "[表情:未知大表情]"}},
                {"type": "face", "data": {"id": "277"}},
            ],
        )

        # 2. OneBot WS 真实发送报文（带 reply_to + 混合文字与 face 段）
        transport = OneBotReverseWSTransport(self.cfg.transport, self.cfg.bot)
        socket = _Socket()
        socket.identify()
        self.addAsyncCleanup(transport.stop)
        connection = asyncio.create_task(transport._handle_connection(socket))
        await socket.next_action("get_group_list")

        send_task = asyncio.create_task(
            transport.send_message(
                "group:900",
                "绝了[表情:笑哭]早点睡[表情:月亮]",
                reply_platform_msg_id="8801",
            )
        )
        sent_action = await socket.next_action("send_group_msg")
        self.assertEqual(
            sent_action["params"]["message"],
            [
                {"type": "reply", "data": {"id": "8801"}},
                {"type": "text", "data": {"text": "绝了"}},
                {"type": "face", "data": {"id": "182"}},
                {"type": "text", "data": {"text": "早点睡"}},
                {"type": "face", "data": {"id": "75"}},
            ],
        )
        socket.echo(sent_action, data={"message_id": 9901})
        self.assertEqual(await asyncio.wait_for(send_task, 2), "9901")

        # 3. 贴表情全量小黄脸解析（含已有快捷映射、全量 240+ 小黄脸、误拼 ":target" 后缀容错与 Unicode Emoji）
        self.assertEqual(_resolve_quick_emoji_id("笑哭"), "128514")
        self.assertEqual(_resolve_quick_emoji_id("斜眼笑"), "178")
        self.assertEqual(_resolve_quick_emoji_id("加油"), "315")
        self.assertEqual(_resolve_quick_emoji_id("加油:Regas"), "315")
        self.assertEqual(_resolve_quick_emoji_id("[表情:捂脸]"), "264")
        self.assertEqual(_resolve_quick_emoji_id("玫瑰"), "63")
        self.assertEqual(_resolve_quick_emoji_id("赞"), "128077")
        self.assertEqual(_resolve_quick_emoji_id("👍"), "128077")
        self.assertEqual(_resolve_quick_emoji_id("🔥"), "128293")

        socket.disconnect()
        await asyncio.wait_for(connection, 2)

    async def test_onebot_send_status_check_and_ws_disconnect_cleanup(self) -> None:
        """验证 OneBot send_message 检查 status/retcode，断线时清理挂起 echo 并忽略非法包。"""
        tr = OneBotReverseWSTransport(self.cfg.transport, self.cfg.bot)

        async def _fail_status(action: str, params: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
            return {"status": "failed", "retcode": 100, "wording": "群已禁言"}

        tr._call_api = _fail_status  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError) as cm:
            await tr.send_message("group:1234", "hi")
        self.assertIn("群已禁言", str(cm.exception))

        async def _fail_retcode(action: str, params: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
            return {"status": "ok", "retcode": 1200, "msg": "rate_limited"}

        tr._call_api = _fail_retcode  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            await tr.send_message("group:1234", "hi")

        async def _ok_send(action: str, params: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
            return {"status": "ok", "retcode": 0, "data": {"message_id": 98765}}

        tr._call_api = _ok_send  # type: ignore[method-assign]
        self.assertEqual(await tr.send_message("group:1234", "hi"), "98765")

        received: list[Message] = []

        async def _on_msg(m: Message, name: str) -> None:
            received.append(m)

        tr.set_on_message(_on_msg)

        class _FakeWS:
            def __init__(self, frames: list[str]) -> None:
                self._frames = frames

            def __aiter__(self):
                return self

            async def __anext__(self) -> str:
                if not self._frames:
                    raise StopAsyncIteration
                return self._frames.pop(0)

            async def close(self, **_kwargs: Any) -> None:
                pass

        loop = asyncio.get_running_loop()
        pending_fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        tr._pending_echo["echo_hanging"] = pending_fut
        fake_ws = _FakeWS(
            [
                json.dumps([1, 2, 3]),
                json.dumps(
                    {
                        "post_type": "message",
                        "message_type": "group",
                        "group_id": None,
                        "self_id": self.cfg.bot.self_id,
                        "user_id": 111,
                        "message": "bad group",
                    }
                ),
            ]
        )
        with patch.object(tr, "_sync_group_list", return_value=None):
            await tr._handle_connection(fake_ws)
            await tr.stop()

        self.assertEqual(received, [])
        self.assertTrue(pending_fut.done())
        with self.assertRaises(ConnectionError):
            pending_fut.result()

    def test_parse_rich_segments_cq_codes_forwards_and_helpers(self) -> None:
        """验证 OneBot 消息段（语音/视频/卡片/@全体/合并转发）、CQ 码与 _positive_qq_id 边界。"""
        from katbot.transport.onebot_ws import (
            _parse_chat_id,
            _positive_qq_id,
            normalize_forward_nodes,
            parse_onebot_message_rich,
        )

        self.assertEqual(_positive_qq_id(12345), "12345")
        self.assertEqual(_positive_qq_id("12345"), "12345")
        self.assertEqual(_positive_qq_id(0), "")
        self.assertEqual(_positive_qq_id(-5), "")
        self.assertEqual(_positive_qq_id("0123"), "")
        self.assertEqual(_positive_qq_id(True), "")
        self.assertEqual(_parse_chat_id("group:900"), ("group", "900"))
        with self.assertRaises(ValueError):
            _parse_chat_id("900")

        text, is_at, meta = parse_onebot_message_rich(
            [
                {"type": "reply", "data": {"id": "m42"}},
                {"type": "at", "data": {"qq": "999"}},
                {"type": "at", "data": {"qq": "all"}},
                {"type": "record", "data": {}},
                {"type": "video", "data": {}},
                {"type": "json", "data": {"data": "{}"}},
                {"type": "forward", "data": {"id": "fwd-1", "content": [{"user_id": 1, "nickname": "甲", "content": "hi"}]}},
            ],
            "999",
        )
        self.assertTrue(is_at)
        self.assertEqual(meta["reply_to_pid"], "m42")
        self.assertIn("@你", text)
        self.assertIn("@全体成员", text)
        self.assertIn("[语音]", text)
        self.assertIn("[视频]", text)
        self.assertIn("[卡片消息]", text)
        self.assertIn("[合并转发(1条)]", text)

        cq_text, cq_at, cq_meta = parse_onebot_message_rich(
            "[CQ:reply,id=r9][CQ:at,qq=999][CQ:image,file=a.png][CQ:forward,id=f9]",
            "999",
        )
        self.assertTrue(cq_at)
        self.assertEqual(cq_meta["reply_to_pid"], "r9")
        self.assertEqual(cq_meta["forwards"][0]["forward_id"], "f9")
        self.assertIn("@你", cq_text)
        self.assertIn("[图片]", cq_text)
        self.assertIn("[合并转发]", cq_text)

        # Reply-only empty message falls back to [引用回复]
        r_only, _, _ = parse_onebot_message_rich([{"type": "reply", "data": {"id": "r1"}}], "999")
        self.assertEqual(r_only, "[引用回复]")
        self.assertEqual(normalize_forward_nodes("not-a-list", "999"), [])


if __name__ == "__main__":
    unittest.main()
