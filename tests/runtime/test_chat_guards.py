from __future__ import annotations

import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

from katbot.bus import AsyncEventBus
from katbot.config import KatBotConfig
from katbot.llm.base import LLMResponse
from katbot.llm.mock_llm import MockLLMClient
from katbot.state.manager import BotState
from katbot.store.db import KatBotDB
from katbot.store.models import Message
from katbot.tools.builtin_chat import register_chat_tools
from katbot.tools.registry import ToolBroker, ToolExecutionContext
from katbot.transport.mock import MockTransport


from tests.helpers import AsyncTestCase


class ChatGuardsTests(AsyncTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.cfg = KatBotConfig()
        self.cfg.horizon.open_chat_latest_count = 1
        self.cfg.horizon.dynamic_unread_near_ratio = 0
        self.cfg.transport.send_interval_max_sec = 0
        self.cfg.session.max_messages_sent = 3
        self.db = KatBotDB(":memory:")
        self.addCleanup(self.db.close)
        self.transport = MockTransport()
        self.llm = MockLLMClient()
        self.state = Mock(spec=BotState)
        self.state.people = None
        self.state.format_speaker_label.side_effect = lambda _uid, name: name
        self.state.allow_skim_llm.return_value = True
        self.broker = ToolBroker()
        register_chat_tools(
            self.broker, cfg=self.cfg, db=self.db, transport=self.transport,
            llm=self.llm, bus=AsyncEventBus(), state=self.state,
        )
        self.ctx = ToolExecutionContext(session_id="chat-guards", active_dynamic_tools={"react_or_poke"})
        self.now = time.time()

    def add(self, chat_id: str, pid: str, *, chat_name: str = "测试群", uid: str = "u1",
            nickname: str = "阿明", text: str = "聊天内容", age: float = 2,
            reply_pid: str = "", reply_seq: int | None = None, forward: bool = False) -> Message:
        meta = {"reply_to_pid": reply_pid} if reply_pid else {}
        if forward:
            meta["forwards"] = [{"items": [{"content": "群友的转发"}]}]
        return self.db.append_message(
            Message(
                chat_id=chat_id, chat_type=chat_id.split(":", 1)[0], platform_msg_id=pid,
                sender_id=uid, sender_name=nickname, content=text, created_at=self.now - age,
                reply_to_seq=reply_seq, raw={"_katbot_meta": meta},
            ),
            chat_name=chat_name,
        )

    async def call(self, tool: str, **args: object) -> str:
        return await self.broker.execute(tool, args, self.ctx)

    async def test_skim_refusal_and_failures_preserve_pending_until_success(self) -> None:
        chat = "group:10"
        earlier = self.add(chat, "old", text="昨天讨论电影")
        self.add(chat, "new")
        await self.call("read_chat", action="open", chat_id=chat)
        self.ctx.viewports[chat].wake_previewed = True
        observed = list(self.ctx.observed_spans)

        provider = AsyncMock(side_effect=[
            RuntimeError("provider unavailable"),
            LLMResponse(content="   "),
            LLMResponse(content="不可用的回答", finish_reason="content_filter"),
            LLMResponse(content="大家聊了电影。"),
        ])
        with patch.object(self.llm, "chat_safe", provider):
            self.state.allow_skim_llm.return_value = False
            self.assertIn("精力", await self.call("read_chat", action="skim"))
            provider.assert_not_awaited()
            self.state.allow_skim_llm.return_value = True
            for problem in ("provider unavailable", "没能生成", "没能生成"):
                if problem == "provider unavailable":
                    with self.assertLogs("katbot.tools.registry", level="ERROR"):
                        result = await self.call("read_chat", action="skim")
                else:
                    result = await self.call("read_chat", action="skim")
                self.assertIn(problem, result)
                self.assertEqual(self.ctx.observed_spans, observed)
                self.assertTrue(self.ctx.viewports[chat].wake_previewed)
                self.assertIsNone(self.db.get_skim_cache(chat, earlier.seq, earlier.seq))

            self.assertIn("大家聊了电影", await self.call("read_chat", action="skim"))
            self.assertEqual(self.db.get_skim_cache(chat, earlier.seq, earlier.seq), "大家聊了电影。")
            skim_span = self.ctx.observed_spans[-1]
            self.assertEqual((skim_span.start_seq, skim_span.end_seq, skim_span.mode), (earlier.seq, earlier.seq, "skim"))
            self.assertFalse(self.ctx.viewports[chat].wake_previewed)
            self.assertIn("没有跳过", await self.call("read_chat", action="skim"))
            self.assertEqual(provider.await_count, 4)

    async def test_time_anchored_skim_excludes_rows_between_selected_sequences(self) -> None:
        chat = "group:10"
        self.cfg.horizon.mid_max_age_sec = 7200
        first = self.add(chat, "first", text="第一句在时间窗内", age=1800)
        hidden = self.add(chat, "hidden", text="绝不能速览的插入行", age=5000)
        last = self.add(chat, "last", text="最后一句也在时间窗内", age=1790)
        self.db.set_skim_cache(chat, first.seq, last.seq, "整个区间的缓存（含窗外消息）")
        provider = AsyncMock(return_value=LLMResponse(content="两句窗口内的印象"))
        with patch.object(self.llm, "chat_safe", provider):
            result = await self.call("read_chat", action="skim", chat_id=chat, target="30分钟前")
        self.assertIn("两句窗口内的印象", result)
        transcript = provider.await_args.args[0][1]["content"]
        self.assertIn(first.content, transcript)
        self.assertIn(last.content, transcript)
        self.assertNotIn(hidden.content, transcript)
        self.assertEqual(
            [(s.start_seq, s.end_seq, s.mode) for s in self.ctx.observed_spans],
            [(first.seq, first.seq, "skim"), (last.seq, last.seq, "skim")],
        )

    async def test_listen_does_not_observe_interleaved_own_messages(self) -> None:
        chat = "group:10"
        first = self.add(chat, "first", text="第一条新消息")
        self.db.append_message(Message(
            chat_id=chat, chat_type="group", sender_id="bot", sender_name="Kat",
            is_self=True, content="自己的旧发言",
        ))
        last = self.add(chat, "last", text="第二条新消息")
        self.ctx.defer_observations = True
        result = await self.call("listen_chat", chat_id=chat)
        self.assertIn(first.content, result)
        self.assertIn(last.content, result)
        self.assertNotIn("自己的旧发言", result)
        self.assertEqual(self.db.get_read_cursor(chat), 0)
        self.ctx.commit_observations()
        self.assertEqual(self.db.get_read_cursor(chat), last.seq)
        self.assertEqual(
            [(s.start_seq, s.end_seq) for s in self.ctx.observed_spans],
            [(first.seq, first.seq), (last.seq, last.seq)],
        )

    async def test_send_rejects_ambiguous_fuzzy_and_wrong_handle_targets(self) -> None:
        self.add("group:10", "p1", chat_name="同名聊天室", forward=True)
        self.add("group:20", "p2", chat_name="同名聊天室")
        self.add("group:30", "p3", chat_name="研发%_组")
        self.add("group:40", "p4", chat_name="同号群")
        self.add("private:40", "p5", chat_name="同号私聊")
        self.add("group:50", "p6", chat_name="999")
        self.assertIn("研发%_组", await self.call("read_chat", action="open", chat_id="研发%"))
        await self.call("read_chat", action="open", chat_id="group:10")
        await self.call("read_chat", action="open", chat_id="group:20")  # focus is not the first handle's chat
        for args in (
            {"chat_id": "同名聊天室"}, {"chat_id": "同名"}, {"chat_id": "%"}, {"chat_id": "_"},
            {"chat_id": "40"}, {"chat_id": "999"}, {"chat_id": "group:20", "reply_to": "#m2"},
            {"reply_to": "#m999"}, {"reply_to": "#f1"},
        ):
            with self.subTest(args=args):
                await self.call("send_message", text="不应发送", force=True, **args)
        self.assertEqual(self.transport.sent_log, [])

        result = await self.call("send_message", force=True, messages=[
            {"chat_id": "同名聊天室", "text": "不应发送"},
            {"chat_id": "研发", "text": "不应发送"},
            {"chat_id": "40", "text": "不应发送"},
            {"reply_to": "#m2", "text": "按句柄回复"},
        ])
        self.assertIn("有歧义", result)
        await self.call("send_message", chat_id="30", text="按唯一裸数字发送", force=True)
        await self.call("send_message", chat_id="研发%_组", text="按完整名字发送", force=True)
        self.assertEqual(
            [(item["chat_id"], item["text"], item["reply_to"]) for item in self.transport.sent_log],
            [("group:10", "按句柄回复", "p1"), ("group:30", "按唯一裸数字发送", ""),
             ("group:30", "按完整名字发送", "")],
        )

    async def test_light_interactions_do_not_guess_people_or_replace_explicit_handles(self) -> None:
        chat = "group:20"
        self.add(chat, "earlier", uid="u1", nickname="阿明")
        for idx in range(10):
            self.add(chat, f"noise{idx}", uid="u3", nickname="小红")
        self.add(chat, "wanted", uid="u2", nickname="阿明", forward=True)
        await self.call("read_chat", action="open", chat_id=chat)
        self.add(chat, "last", uid="u4", nickname="阿亮")
        for args in (
            {"action": "poke", "target_name": "阿明"}, {"action": "poke", "target_name": "阿"},
            {"action": "poke", "reply_to": "#m99"}, {"action": "react", "reply_to": "#f1"},
            {"action": "react", "target_name": "阿亮"},
        ):
            await self.call("react_or_poke", **args)
        await self.call("close_session", react="poke：阿明")
        await self.call("send_message", force=True, messages=[
            {"react": "poke:阿明"}, {"react": "poke:"}, {"react": "poke 阿红"},
            {"react": "赞", "reply_to": "#m99"},
        ])
        self.assertEqual(self.transport.pokes, [])
        self.assertEqual(self.transport.reactions, [])

        await self.call("react_or_poke", action="react", reply_to="#m1")
        await self.call("send_message", force=True, messages=[{"react": "poke", "reply_to": "#m1"}])
        await self.call("react_or_poke", action="poke", target_name="u1")
        self.assertEqual(self.transport.reactions, [{"platform_msg_id": "wanted", "emoji_id": "128077"}])
        self.assertEqual(self.transport.pokes, [
            {"chat_id": chat, "target_user_id": "u2"}, {"chat_id": chat, "target_user_id": "u1"},
        ])

    async def test_quotes_require_local_same_chat_and_both_horizon_bounds(self) -> None:
        self.cfg.horizon.mid_max_messages = 2
        self.cfg.horizon.mid_max_age_sec = 60
        cross = self.add("group:90", "foreign", text="外群的原文")
        self.add("group:10", "aged", text="过时的原文", age=90)
        self.add("group:20", "distant", text="太多条之前的原文")
        for idx in range(2):
            self.add("group:20", f"mid{idx}")

        remote = AsyncMock(return_value={"chat_id": "group:40", "time": self.now - 1, "content": "远端原文"})
        with patch.object(self.transport, "get_message_by_id", remote):
            for idx, (chat, pid, seq) in enumerate((
                ("group:10", "aged", None), ("group:20", "distant", None),
                ("group:30", "foreign", cross.seq), ("group:40", "missing_local", None),
            ), 1):
                with self.subTest(chat=chat):
                    self.add(chat, f"source{idx}", age=1, reply_pid=pid, reply_seq=seq)
                    handle = f"#r{idx}"
                    self.assertIn(f"[回复更早消息 | {handle}]", await self.call("read_chat", action="open", chat_id=chat))
                    previous = list(self.ctx.observed_spans)
                    for mode in ("browse", "skim"):
                        result = await self.call("read_chat", action="ref", target=handle, mode=mode)
                        self.assertIn("无法确认", result)
                        self.assertNotIn("远端原文", result)
                    self.assertEqual(self.ctx.observed_spans, previous)
                    await self.call("send_message", reply_to=handle, force=True, text="不应发送")
        remote.assert_not_awaited()
        self.assertEqual(self.llm.call_history, [])
        self.assertEqual(self.transport.sent_log, [])

    async def test_local_quote_browse_and_successful_skim_hide_out_of_bounds_context(self) -> None:
        chat = "group:10"
        self.cfg.horizon.mid_max_age_sec = 60
        self.add(chat, "old", text="不应出现的邻近原文", age=90)
        quote = self.add(chat, "quoted", text="可验证的原话")
        source = self.add(chat, "source", text="这里有回复", age=1, reply_pid="quoted")
        self.assertIn('可验证的原话" | #r1', await self.call("read_chat", action="open", chat_id=chat))
        browse = await self.call("read_chat", action="ref", target="r1", mode="browse")
        self.assertIn("可验证的原话", browse)
        self.assertNotIn("不应出现的邻近原文", browse)
        previous = list(self.ctx.observed_spans)
        provider = AsyncMock(side_effect=[LLMResponse(), LLMResponse(content="这是有效的速览。")])
        with patch.object(self.llm, "chat_safe", provider):
            self.assertIn("没能生成", await self.call("read_chat", action="ref", target="r1", mode="skim"))
            self.assertEqual(self.ctx.observed_spans, previous)
            self.assertIsNone(self.db.get_skim_cache(chat, quote.seq, source.seq))
            self.assertIn("这是有效的速览", await self.call("read_chat", action="ref", target="r1", mode="skim"))
            transcript = provider.await_args.args[0][-1]["content"]
            self.assertIn("可验证的原话", transcript)
            self.assertNotIn("不应出现的邻近原文", transcript)
        span = self.ctx.observed_spans[-1]
        self.assertEqual((span.start_seq, span.end_seq, span.mode), (quote.seq, source.seq, "skim"))
        await self.call("send_message", reply_to="#r1", text="回复引用原话", force=True)
        self.assertEqual(self.transport.sent_log[0]["reply_to"], "quoted")
