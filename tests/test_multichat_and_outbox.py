"""KatBot v1.9.0 专项端到端测试：
1. 多群并发批唤醒（G<=3 展开、[m1..mN] 精确句柄、统一发言人与统一记忆池无群间隔离、统一游标推进）；
2. send_message(messages=[...], and_close=True) 跨群/跨支线批量发信包 + PacedOutbox 错峰送达与精确引用；
3. PacedOutbox 温和保护（常规新聊不误杀、仅极端刷屏或同群新 Session 接管时取消同群草稿且不影响他群）；
4. 双轨防退化护栏（普通群 listen_chat 硬限次=1、私聊=3、ACTIVE 攒满未读提前触发批处理）；
5. v1.9.0 版本号、Schema/Prompt 预算、WebUI /api/overview outbox 遥测与配置包字段往返。
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from katbot import __version__
from katbot.app import KatBotApp
from katbot.config import (
    BotIdentityConfig,
    KatBotConfig,
    LLMConfig,
    PromptsConfig,
    RhythmConfig,
    TransportConfig,
    WebUIConfig,
)
from katbot.config_packs import apply_sanitized_payload_to_config, snapshot_config_dict
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.llm.openai_client import OpenAICompatibleLLMClient
from katbot.state.cli import export_state_bundle_dict, import_state_bundle_dict
from katbot.store.models import Message, WakeReason, WakeSignal
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport
from katbot.transport.outbox import OutboxItem
from katbot.webui.server import WebUIServer


def _make_v190_config(tmp_dir: Path, repo_root: Path) -> KatBotConfig:
    return KatBotConfig(
        data_dir=tmp_dir,
        skills_dir=repo_root / "skills",
        configs_dir=repo_root / "configs",
        bot=BotIdentityConfig(
            name="Kat",
            self_id="999999",
            admin_ids=["10000"],
            special_private_ids=["88888"],
        ),
        prompts=PromptsConfig(
            base_dir=repo_root / "prompts",
            pack="Basic",
            base_pack="Basic",
            hot_reload=False,
        ),
        rhythm=RhythmConfig(
            sleep_start_hour=0,
            sleep_end_hour=0,
        ),
        transport=TransportConfig(
            mode="mock",
            send_interval_min_sec=0.0,
            send_interval_max_sec=0.0,
            outbox_same_chat_min_sec=0.0,
            outbox_same_chat_max_sec=0.0,
            outbox_cross_chat_min_sec=0.0,
            outbox_cross_chat_max_sec=0.0,
        ),
        llm=LLMConfig(provider="mock"),
        webui=WebUIConfig(enabled=False),
    )


class V190FeaturesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parents[1]
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="katbot_v190_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    async def test_1_multi_chat_concurrent_wake_unified_person_and_m_handles(self) -> None:
        """验证多群并发醒来（G<=3）、[m1..mN] 句柄分配、同人跨群统一人物印象（不重复/无隔离）与全游标推进。"""
        cfg = _make_v190_config(self._tmp_dir / "t1", self._repo_root)
        cfg.horizon.wake_preview_max_chats = 3
        cfg.memory.enable_background_consolidation = False
        cfg.memory.wake_rag_enabled = False
        cfg.memory.serendipity_count = 0

        llm = MockLLMClient(
            scripted_responses=[LLMResponse(tool_calls=[ToolCall("c1", "close_session", {})])]
        )
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            now = time.time()
            app.state.observe_incoming_sender("u2", "小红")
            app.state.people.update_impression("u2", impression="爱吃火锅的川渝老朋友", familiarity="熟络")
            app.state.observe_incoming_sender("u3", "老王")
            app.state.people.update_impression("u3", impression="SQLite 死忠粉", familiarity="眼熟")

            # 同一个人小红(u2) 同时在群1和群2发言，加上群3的老王 -> 一次唤醒全部展开
            app.db.append_message(
                Message(chat_id="group:1001", chat_type="group", sender_id="u2", sender_name="小红", platform_msg_id="pm_1", content="晚上去吃火锅不", created_at=now - 30),
                chat_name="摸鱼群",
            )
            app.db.append_message(
                Message(chat_id="group:2002", chat_type="group", sender_id="u2", sender_name="小红", platform_msg_id="pm_2", content="我刚把测试脚本跑通了", created_at=now - 20),
                chat_name="技术群",
            )
            app.db.append_message(
                Message(chat_id="group:3003", chat_type="group", sender_id="u3", sender_name="老王", platform_msg_id="pm_3", content="SQLite WAL 真香", created_at=now - 10),
                chat_name="数据库群",
            )

            outcome = await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT)
            self.assertEqual(outcome.steps, 1)
            wake_txt = llm.call_history[0]["messages"][1]["content"]

            # 三个群全部并行展开并带 [m1]..[m3] 句柄
            self.assertIn("醒来自动预览 (1/3)", wake_txt)
            self.assertIn("醒来自动预览 (2/3)", wake_txt)
            self.assertIn("醒来自动预览 (3/3)", wake_txt)
            self.assertIn("[m1]", wake_txt)
            self.assertIn("[m2]", wake_txt)
            self.assertIn("[m3]", wake_txt)

            # 统一在场发言人块只出现 1 次，且小红跨两个群只展示 1 行（同一个人、无群间隔离）
            self.assertEqual(wake_txt.count("【眼熟的发言人】"), 1)
            briefs_part = wake_txt.split("【眼熟的发言人】", 1)[1]
            self.assertEqual(briefs_part.count("- 小红（"), 1)
            self.assertIn("- 老王（", briefs_part)

            # 3 个群的未读游标均已推进
            self.assertEqual(app.db.get_unread_summaries(), [])
        finally:
            await app.stop()

    async def test_long_wake_preview_respects_caps_without_starving_other_chats(self) -> None:
        cfg = _make_v190_config(self._tmp_dir / "bounded-preview", self._repo_root)
        cfg.horizon.wake_preview_max_chats = 3
        cfg.horizon.wake_preview_max_chars = 260
        cfg.horizon.wake_preview_total_max_chars = 240
        cfg.memory.wake_rag_enabled = False
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            now = time.time()
            rows = [
                app.db.append_message(Message(
                    chat_id=f"group:{i}", chat_type="group", sender_id=f"u{i}",
                    sender_name="甲", content=text, created_at=now,
                ), chat_name=f"群{i}")
                for i, text in enumerate(("开头" + "超长" * 2_000 + "未显示尾巴", "群二新话", "群三新话"), 1)
            ]
            signal = WakeSignal(reason=WakeReason.HEARTBEAT, chat_id="group:1")
            ctx = ToolExecutionContext(session_id="bounded", defer_observations=True)
            preview, _, _, selected = app.context_builder._build_wake_preview(
                signal=signal, ranked_unreads=app.db.get_unread_summaries(), now=now, ctx=ctx,
            )
            self.assertLessEqual(len(preview), 240)
            self.assertEqual(selected, {row.chat_id for row in rows})
            self.assertIn("开头", preview)
            self.assertIn("…", preview)
            self.assertNotIn("未显示尾巴", preview)
            for row in rows:
                handle, = (key for key, value in ctx.ref_handles.items() if value.get("seq") == row.seq)
                self.assertIn(f"[{handle}]", preview)
                self.assertEqual(app.db.get_read_cursor(row.chat_id), 0)
            ctx.commit_observations()
            self.assertEqual({span.chat_id for span in ctx.observed_spans}, {"group:2", "group:3"})
            self.assertEqual([app.db.get_read_cursor(m.chat_id) for m in rows], [m.seq for m in rows])

            cfg.horizon.wake_preview_max_chars = 100
            cfg.horizon.wake_preview_active_max_chars = 100
            cfg.horizon.wake_preview_total_max_chars = 800
            preview, _, _, _ = app.context_builder._build_wake_preview(
                signal=signal, ranked_unreads=[], now=now, ctx=None,
            )
            self.assertLessEqual(len(preview), 100)
            self.assertIn("开头", preview)
        finally:
            await app.stop()

    async def test_same_session_reopen_preserves_own_inflight_and_queued_bubbles(self) -> None:
        cfg = _make_v190_config(self._tmp_dir / "same-session", self._repo_root)
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            cid = "group:1"
            app.db.upsert_chat(cid, "group", "群一")
            ctx = ToolExecutionContext(session_id="current")
            app.outbox.enqueue_batch([
                OutboxItem(cid, "group", "群一", text="own first", session_id=ctx.session_id, delay_sec=0.01),
                OutboxItem(cid, "group", "群一", text="old draft", session_id="previous"),
                OutboxItem(cid, "group", "群一", text="own second", session_id=ctx.session_id),
            ])
            await asyncio.sleep(0)  # let the worker park the first item in its pacing wait
            await app.broker.execute("read_chat", {"action": "open", "chat_id": cid}, ctx)
            self.assertTrue(await app.outbox.wait_idle(timeout=1.0))
            self.assertEqual([item["text"] for item in transport.sent_log], ["own first", "own second"])
        finally:
            await app.stop()

    async def test_handoff_contains_only_confirmed_outbox_messages(self) -> None:
        cfg = _make_v190_config(self._tmp_dir / "outbox-handoff", self._repo_root)
        cfg.horizon.wake_preview_enabled = False
        cfg.session.max_messages_sent = 4
        cfg.session.rest_batch_max_messages = 4
        cfg.memory.enable_background_consolidation = False
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        confirmed = asyncio.Event()
        release_pending = asyncio.Event()
        send = transport.send_message

        async def gated_send(chat_id, text, **kwargs):
            if text == "pending draft":
                await release_pending.wait()
            pid = await send(chat_id, text, **kwargs)
            if text == "confirmed bubble":
                confirmed.set()
            return pid

        async def respond(messages, **_kwargs):
            if not any(m["role"] == "tool" for m in messages):
                return LLMResponse(tool_calls=[ToolCall("batch", "send_message", {"messages": [
                    {"chat_id": "group:1", "text": "confirmed bubble"},
                    {"chat_id": "group:2", "text": "pending draft"},
                ]})])
            await asyncio.wait_for(confirmed.wait(), timeout=1.0)
            return LLMResponse(tool_calls=[ToolCall("close", "close_session", {})])

        try:
            app.db.upsert_chat("group:1", "group", "群一")
            app.db.upsert_chat("group:2", "group", "群二")
            with (
                patch.object(transport, "send_message", side_effect=gated_send),
                patch.object(app.llm, "chat_safe", side_effect=respond),
            ):
                outcome = await app.session_runner.run(WakeSignal(reason=WakeReason.ADMIN_MESSAGE))
            self.assertEqual(outcome.close_reason, "model_closed")
            handoff = app.state.short_term.load_handoff()
            self.assertEqual(handoff.last_focus_chat_id, "group:1")
            self.assertEqual([item["content"] for item in handoff.verbatim_tail], ["confirmed bubble"])
        finally:
            release_pending.set()
            await app.stop()

    async def test_2_batch_send_message_cross_group_precise_reply_and_paced_outbox(self) -> None:
        """验证 1 步 send_message(messages=[...], and_close=True) 跨群跨支线精确引用 + PacedOutbox 真实送达落盘。"""
        cfg = _make_v190_config(self._tmp_dir / "t2", self._repo_root)
        cfg.horizon.wake_preview_max_chats = 3
        cfg.session.rest_batch_max_messages = 4
        cfg.memory.enable_background_consolidation = False
        cfg.memory.wake_rag_enabled = False

        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "b1",
                            "send_message",
                            {
                                "messages": [
                                    {"chat_id": "group:1001", "text": "九宫格稳的", "reply_to": "m1"},
                                    {"chat_id": "group:1001", "text": "云主机前天续好了", "reply_to": "m2"},
                                    {"chat_id": "group:2002", "text": "单机 SQLite 确实省心", "reply_to": "m3"},
                                    {"chat_id": "group:3003", "react": "赞", "reply_to": "m4"},
                                ],
                                "and_close": True,
                                "session_vibe": "good",
                            },
                        )
                    ]
                )
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            now = time.time()
            app.state.observe_incoming_sender("u1", "小明")
            app.state.observe_incoming_sender("u2", "阿强")
            app.state.observe_incoming_sender("u3", "老王")
            app.state.observe_incoming_sender("u4", "小白")

            # 按最新时间保证 group:1001 为第 1 群 (m1, m2)、group:2002 第 2 群 (m3)、group:3003 第 3 群 (m4)
            app.db.append_message(
                Message(chat_id="group:1001", chat_type="group", sender_id="u1", sender_name="小明", platform_msg_id="pid_m1", content="晚上吃火锅不", created_at=now - 5),
                chat_name="摸鱼群",
            )
            app.db.append_message(
                Message(chat_id="group:1001", chat_type="group", sender_id="u2", sender_name="阿强", platform_msg_id="pid_m2", content="云主机续费没", created_at=now - 4),
                chat_name="摸鱼群",
            )
            app.db.append_message(
                Message(chat_id="group:2002", chat_type="group", sender_id="u3", sender_name="老王", platform_msg_id="pid_m3", content="SQLite 真稳", created_at=now - 10),
                chat_name="技术群",
            )
            app.db.append_message(
                Message(chat_id="group:3003", chat_type="group", sender_id="u4", sender_name="小白", platform_msg_id="pid_m4", content="十连双金了！", created_at=now - 20),
                chat_name="游戏群",
            )

            outcome = await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, chat_id="group:1001")
            self.assertEqual(outcome.steps, 1)
            self.assertEqual(outcome.close_reason, "model_closed")
            self.assertEqual(outcome.messages_sent, 3)

            # 等待 Plane 1 PacedOutbox 全部异步发射完毕
            idle_ok = await app.outbox.wait_idle(timeout=5.0)
            self.assertTrue(idle_ok)

            self.assertEqual(len(transport.sent_log), 3)
            by_text = {m["text"]: m for m in transport.sent_log}
            self.assertEqual(by_text["九宫格稳的"]["reply_to"], "pid_m1")
            self.assertEqual(by_text["九宫格稳的"]["chat_id"], "group:1001")
            self.assertEqual(by_text["云主机前天续好了"]["reply_to"], "pid_m2")
            self.assertEqual(by_text["单机 SQLite 确实省心"]["reply_to"], "pid_m3")
            self.assertEqual(by_text["单机 SQLite 确实省心"]["chat_id"], "group:2002")

            self.assertEqual(len(transport.reactions), 1)
            self.assertEqual(transport.reactions[0]["platform_msg_id"], "pid_m4")
            self.assertEqual(transport.reactions[0]["emoji_id"], "128077")

            # 校验真实送达后自动更新的互动锚点与 Outbox 遥测
            self.assertIn("云主机前天续好了", app.db.get_chat("group:1001").last_interaction_summary)
            self.assertIn("贴了个表情", app.db.get_chat("group:3003").last_interaction_summary)
            self.assertIn("老王", app.db.get_user_profile("u3").canonical_name)
            self.assertIn("SQLite", app.db.get_user_profile("u3").last_interaction_summary)
            snap = app.outbox.snapshot()
            self.assertEqual(snap["sent_total"], 4)
            self.assertEqual(snap["pending"], 0)
        finally:
            await app.stop()

    async def test_3_outbox_gentle_guard_normal_flow_vs_extreme_flood_and_superseded(self) -> None:
        """验证 PacedOutbox 温和保护：常规 3 条新消息照常发出不误杀；极端刷屏或同群新会话仅取消同群，不影响他群。"""
        cfg = _make_v190_config(self._tmp_dir / "t3", self._repo_root)
        cfg.transport.outbox_same_chat_min_sec = 0.08
        cfg.transport.outbox_same_chat_max_sec = 0.08
        cfg.transport.outbox_extreme_stale_msgs = 8

        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            app.db.upsert_chat("group:A", "group", "群A")
            app.db.upsert_chat("group:B", "group", "群B")
            base_a = app.db.append_message(
                Message(chat_id="group:A", chat_type="group", sender_id="u1", sender_name="甲", content="开场"),
                chat_name="群A",
            ).seq
            app.db.advance_read_cursor("group:A", base_a)

            # 1) 常规流动：等待期间群A只新增 3 条（< 8），不误杀，照常全部发出
            app.outbox.enqueue_batch(
                [
                    OutboxItem(chat_id="group:A", chat_type="group", chat_name="群A", text="正常回复1", base_seq=base_a, delay_sec=0.08),
                    OutboxItem(chat_id="group:A", chat_type="group", chat_name="群A", text="正常回复2", base_seq=base_a, delay_sec=0.08),
                ]
            )
            for i in range(3):
                app.db.append_message(
                    Message(chat_id="group:A", chat_type="group", sender_id="u2", sender_name="乙", content=f"插话{i}"),
                    chat_name="群A",
                )
            self.assertTrue(await app.outbox.wait_idle(timeout=3.0))
            self.assertEqual([m["text"] for m in transport.sent_log], ["正常回复1", "正常回复2"])
            # 排队等待期间群友插进来的 3 条消息绝不能被 Outbox 顺带标为已读
            unreads_after_normal = [u for u in app.db.get_unread_summaries() if u.chat_id == "group:A"]
            self.assertEqual(len(unreads_after_normal), 1)
            self.assertEqual(unreads_after_normal[0].unread_count, 3)

            # 2) 极端刷屏：等待期间群A突然刷屏 9 条 (>= 8) -> 取消群A，但群B丝毫不受影响
            base_a2 = app.db.get_latest_seq("group:A")
            base_b = app.db.get_latest_seq("group:B")
            app.outbox.enqueue_batch(
                [
                    OutboxItem(chat_id="group:A", chat_type="group", chat_name="群A", text="过时废话A", base_seq=base_a2, delay_sec=0.12),
                    OutboxItem(chat_id="group:B", chat_type="group", chat_name="群B", text="独立回复B", base_seq=base_b, delay_sec=0.12),
                ]
            )
            for i in range(9):
                app.db.append_message(
                    Message(chat_id="group:A", chat_type="group", sender_id="u2", sender_name="乙", content=f"刷屏{i}"),
                    chat_name="群A",
                )
            self.assertTrue(await app.outbox.wait_idle(timeout=3.0))
            texts_after = [m["text"] for m in transport.sent_log]
            self.assertNotIn("过时废话A", texts_after)
            self.assertIn("独立回复B", texts_after)
            self.assertGreaterEqual(app.outbox.cancelled_stale, 1)

            # 3) 新会话接管取消：仅取消群A未发草稿，不影响群B
            app.outbox.enqueue_batch(
                [
                    OutboxItem(chat_id="group:A", chat_type="group", chat_name="群A", text="将被取代A", delay_sec=0.25),
                    OutboxItem(chat_id="group:B", chat_type="group", chat_name="群B", text="群B继续发", delay_sec=0.10),
                ]
            )
            dropped = app.outbox.cancel_chat("group:A", reason="superseded")
            self.assertEqual(dropped, 1)
            self.assertTrue(await app.outbox.wait_idle(timeout=3.0))
            self.assertNotIn("将被取代A", [m["text"] for m in transport.sent_log])
            self.assertIn("群B继续发", [m["text"] for m in transport.sent_log])
        finally:
            await app.stop()

    async def test_4_listen_chat_dual_track_hard_cap_and_active_batch_trigger(self) -> None:
        """验证双轨防退化：群聊单轮 listen_chat 限 1 次、私聊限 3 次；ACTIVE 攒满未读提前触发批唤醒。"""
        cfg = _make_v190_config(self._tmp_dir / "t4", self._repo_root)
        cfg.session.max_listen_calls_group = 1
        cfg.session.max_listen_calls_private = 3
        cfg.session.default_listen_wait_sec = 0.05
        cfg.rhythm.active_batch_unread_trigger = 5

        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            app.db.upsert_chat("group:5001", "group", "测试群")
            app.db.upsert_chat("private:6001", "private", "好友私聊")
            # 预先各放一条消息让 listen_chat 立刻命中返回（无需空等）
            app.db.append_message(
                Message(chat_id="group:5001", chat_type="group", sender_id="u1", sender_name="甲", content="hi"),
                chat_name="测试群",
            )
            ctx_g = ToolExecutionContext(session_id="sg")
            r1 = await app.broker.execute("listen_chat", {"chat_id": "group:5001", "max_wait_sec": 3}, ctx_g)
            self.assertIn("刚进来", r1)
            r2 = await app.broker.execute("listen_chat", {"chat_id": "group:5001", "max_wait_sec": 3}, ctx_g)
            self.assertIn("已达上限", r2)

            # 私聊允许 3 次，第 4 次才拦截
            ctx_p = ToolExecutionContext(session_id="sp")
            for k in range(3):
                app.db.append_message(
                    Message(chat_id="private:6001", chat_type="private", sender_id="6001", sender_name="好友", content=f"私聊{k}"),
                    chat_name="好友私聊",
                )
                rp = await app.broker.execute("listen_chat", {"chat_id": "private:6001", "max_wait_sec": 3}, ctx_p)
                self.assertIn("刚进来", rp)
            rp4 = await app.broker.execute("listen_chat", {"chat_id": "private:6001", "max_wait_sec": 3}, ctx_p)
            self.assertIn("已达上限", rp4)

            # ACTIVE 状态下攒满 5 条普通未读 -> 自动提前提交批处理唤醒信号
            app.state.psyche.rhythm.enter_active()
            app.db.advance_read_cursor("group:5001", app.db.get_latest_seq("group:5001"))
            for i in range(4):
                await transport.inject_message(
                    chat_id="group:5001", chat_name="测试群", sender_id="u2", sender_name="乙", content=f"热聊{i}"
                )
            self.assertEqual(app.bus.drain_wakes(), [])
            await transport.inject_message(
                chat_id="group:5001", chat_name="测试群", sender_id="u2", sender_name="乙", content="热聊第5条"
            )
            wakes = app.bus.drain_wakes()
            self.assertEqual(len(wakes), 1)
            self.assertEqual(wakes[0].reason, WakeReason.HEARTBEAT)
            self.assertEqual(wakes[0].chat_id, "group:5001")
        finally:
            await app.stop()

    async def test_5_v190_schema_prompt_webui_outbox_and_config_pack(self) -> None:
        """验证 Schema/Prompt 预算、WebUI /api/overview outbox 字段与配置包往返。"""
        cfg = _make_v190_config(self._tmp_dir / "t5", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        webui = WebUIServer(app)
        try:
            schemas = app.broker.get_openai_tools(ToolExecutionContext(session_id="s_v190"))
            self.assertLess(len(json.dumps(schemas, ensure_ascii=False)), 12000)
            self.assertLess(len(app.context_builder.build_system_prompt()), 2200)

            overview = webui._build_overview()
            self.assertEqual(overview["meta"]["version"], __version__)
            self.assertIn("outbox", overview)
            self.assertEqual(overview["outbox"]["pending"], 0)

            # 校验默认低档位思考限制 + 新模型列表与思考模式映射
            self.assertEqual(cfg.llm.main.thinking_budget, 512)
            self.assertEqual(cfg.llm.main.thinking_effort, "low")
            self.assertEqual(OpenAICompatibleLLMClient._resolve_thinking_mode("qwen3.8-omni-flash", "auto"), "qwen")
            self.assertEqual(OpenAICompatibleLLMClient._resolve_thinking_mode("gpt-6-luna", "auto"), "openai")
            self.assertEqual(OpenAICompatibleLLMClient._resolve_thinking_mode("claude-haiku-5-5", "auto"), "openai")
            self.assertEqual(OpenAICompatibleLLMClient._resolve_thinking_mode("deepseek-v4.1-flash", "auto"), "openai")
            cfg_ov = webui._build_config_state()
            catalog_models = {m["model"] for m in cfg_ov["pricing_catalog"]}
            self.assertTrue({"qwen3.8-omni-flash", "gpt-6-luna", "claude-haiku-5-5"}.issubset(catalog_models))

            cfg.horizon.wake_preview_max_chats = 2
            cfg.horizon.wake_preview_total_max_chars = 1400
            cfg.session.rest_batch_max_messages = 5
            cfg.session.max_listen_calls_group = 0
            cfg.session.max_listen_calls_private = 4
            cfg.rhythm.active_batch_unread_trigger = 12
            snap = snapshot_config_dict(cfg)
            cfg2 = _make_v190_config(self._tmp_dir / "t5_copy", self._repo_root)
            apply_sanitized_payload_to_config(cfg2, snap)
            self.assertEqual(cfg2.horizon.wake_preview_max_chats, 2)
            self.assertEqual(cfg2.horizon.wake_preview_total_max_chars, 1400)
            self.assertEqual(cfg2.session.rest_batch_max_messages, 5)
            self.assertEqual(cfg2.session.max_listen_calls_group, 0)
            self.assertEqual(cfg2.session.max_listen_calls_private, 4)
            self.assertEqual(cfg2.rhythm.active_batch_unread_trigger, 12)
        finally:
            await app.stop()

    async def test_6_audit_p0_p1_regressions(self) -> None:
        """审计回归：Outbox 不吞并行未读、取消正在 sleep 的项、疲惫刹车不可被批量绕过、配置/状态往返、低余弦不绕过语义门。"""
        cfg = _make_v190_config(self._tmp_dir / "t6", self._repo_root)
        cfg.transport.outbox_same_chat_min_sec = 0.08
        cfg.transport.outbox_same_chat_max_sec = 0.08
        cfg.session.max_messages_sent = 2
        cfg.session.rest_batch_max_messages = 4

        class _OrthogonalEmbedLLM(MockLLMClient):
            async def embed(self, texts: list[str]) -> list[list[float]] | None:
                # 记忆存 [1, 0]，查询返回正交向量 [0, 1]，确保真实余弦相似度为 0.0
                out: list[list[float]] = []
                for t in texts:
                    if "火锅" in t and "记得" in t:
                        out.append([1.0, 0.0])
                    else:
                        out.append([0.0, 1.0])
                return out

        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=_OrthogonalEmbedLLM(), capabilities=[])
        try:
            # 1) P0-1：Outbox 延迟送达不吞并等待期间群里新来的未读消息
            app.db.upsert_chat("group:A", "group", "测试群A")
            m0 = app.db.append_message(
                Message(chat_id="group:A", chat_type="group", sender_id="u1", sender_name="甲", content="开场白"),
                chat_name="测试群A",
            )
            app.db.advance_read_cursor("group:A", m0.seq)
            app.outbox.enqueue_batch(
                [OutboxItem(chat_id="group:A", chat_type="group", chat_name="测试群A", text="延迟回复", base_seq=m0.seq, delay_sec=0.06)]
            )
            await asyncio.sleep(0.01)
            app.db.append_message(
                Message(chat_id="group:A", chat_type="group", sender_id="u2", sender_name="乙", content="并发新消息"),
                chat_name="测试群A",
            )
            self.assertTrue(await app.outbox.wait_idle(timeout=3.0))
            unreads_a = [u for u in app.db.get_unread_summaries() if u.chat_id == "group:A"]
            self.assertEqual(len(unreads_a), 1)
            self.assertEqual(unreads_a[0].unread_count, 1)

            # 2) P0-2：cancel_chat 精准取消正在 sleep 的在途项，且后续 enqueue_batch 照常工作
            app.outbox.enqueue_batch(
                [OutboxItem(chat_id="group:A", chat_type="group", chat_name="测试群A", text="睡眠中被取消", delay_sec=0.40)]
            )
            await asyncio.sleep(0.03)
            self.assertEqual(app.outbox.pending_count(), 1)
            dropped = app.outbox.cancel_chat("group:A", reason="superseded")
            self.assertEqual(dropped, 1)
            self.assertTrue(await app.outbox.wait_idle(timeout=2.0))
            self.assertNotIn("睡眠中被取消", [m["text"] for m in transport.sent_log])
            app.outbox.enqueue_batch(
                [OutboxItem(chat_id="group:A", chat_type="group", chat_name="测试群A", text="取消后新消息", delay_sec=0.02)]
            )
            self.assertTrue(await app.outbox.wait_idle(timeout=2.0))
            self.assertIn("取消后新消息", [m["text"] for m in transport.sent_log])

            # 3) P0-4：疲惫/防话痨刹车（max_messages_override=1 < max_messages_sent=2）不可被 rest_batch_max_messages 绕过
            app.db.upsert_chat("group:B", "group", "测试群B")
            ctx_brake = ToolExecutionContext(session_id="s_brake", max_messages_override=1)
            res_brake = await app.broker.execute(
                "send_message",
                {
                    "messages": [
                        {"chat_id": "group:A", "text": "第一条允许"},
                        {"chat_id": "group:B", "text": "第二条应被刹车截断"},
                    ]
                },
                ctx_brake,
            )
            self.assertIn("达到本轮总配额(1条)", res_brake)
            self.assertEqual(ctx_brake.messages_sent_count, 1)

            # 4) P1-4：rest_max_unread_age_sec=0.0 不被钳制为 1.0，且 enable_thinking/thinking_budget 完整往返
            cfg.rhythm.rest_max_unread_age_sec = 0.0
            cfg.llm.main.enable_thinking = True
            cfg.llm.main.thinking_budget = 2048
            cfg.llm.main.thinking_param_mode = "qwen"
            snap = snapshot_config_dict(cfg)
            cfg_rt = _make_v190_config(self._tmp_dir / "t6_rt", self._repo_root)
            apply_sanitized_payload_to_config(cfg_rt, snap)
            self.assertEqual(cfg_rt.rhythm.rest_max_unread_age_sec, 0.0)
            self.assertIs(cfg_rt.llm.main.enable_thinking, True)
            self.assertEqual(cfg_rt.llm.main.thinking_budget, 2048)
            self.assertEqual(cfg_rt.llm.main.thinking_param_mode, "qwen")

            # 5) P1-6：正交低余弦（sim=0.0）记忆即便 FTS 命中也不绕过 wake_rag_min_vec_sim=0.50
            from katbot.store.models import MemoryItem

            app.db.add_memory(
                MemoryItem(
                    scope_type="group",
                    scope_id="group:A",
                    category="fact",
                    content="记得大家聊过火锅底料",
                    keywords="火锅 底料",
                ),
                embedding=[1.0, 0.0],
            )
            app.cfg.memory.wake_rag_min_vec_sim = 0.50
            app.cfg.memory.wake_rag_min_fts_rel = 0.30
            hits_single = await app.state.long_term.recall_for_wake_preload("今晚吃火锅底料吗")
            self.assertEqual(hits_single, [])
            hits_batch = await app.state.long_term.recall_for_wake_preload_batch(
                ["今晚吃火锅底料吗", "周末吃火锅底料"]
            )
            self.assertEqual(hits_batch, [])

            # 6) P1-8：状态包导出/导入无损保留 chats.last_interaction_* 与 psyche.energy_recharging
            app.db.update_chat_last_interaction("group:A", "聊了延迟队列", at=1700000123.0)
            app.db.set_state("energy_recharging", {"active": True, "entered_at": 1700000100.0})
            bundle = export_state_bundle_dict(cfg, db=app.db)
            app2 = KatBotApp(
                _make_v190_config(self._tmp_dir / "t6_imp", self._repo_root),
                transport=MockTransport(),
                llm=MockLLMClient(),
                capabilities=[],
            )
            try:
                await import_state_bundle_dict(app2.cfg, bundle, replace=True, db=app2.db)
                restored_chat = app2.db.get_chat("group:A")
                self.assertIsNotNone(restored_chat)
                self.assertEqual(restored_chat.last_interaction_summary, "聊了延迟队列")
                self.assertEqual(app2.db.get_state("energy_recharging"), {"active": True, "entered_at": 1700000100.0})
            finally:
                await app2.stop()
        finally:
            await app.stop()

    async def test_7_fault_boundaries_step1_llm_fail_and_scheduler_recovery(self) -> None:
        """故障状态边界回归：Step 1 LLM 失败不推游标/不触发记忆巩固；调度器单轮异常后自动恢复且不死掉。"""
        cfg = _make_v190_config(self._tmp_dir / "t7", self._repo_root)
        cfg.memory.enable_background_consolidation = False
        cfg.memory.wake_rag_enabled = False
        cfg.memory.serendipity_count = 0

        class _FlakyOnceLLM(MockLLMClient):
            def __init__(self) -> None:
                super().__init__(
                    scripted_responses=[
                        LLMResponse(tool_calls=[ToolCall("c_ok", "close_session", {})]),
                        LLMResponse(tool_calls=[ToolCall("c_rec", "close_session", {})]),
                    ]
                )
                self.fail_first = True

            async def chat(self, *args, **kwargs):  # type: ignore[override]
                if self.fail_first:
                    self.fail_first = False
                    raise RuntimeError("502 Bad Gateway")
                return await super().chat(*args, **kwargs)

        llm = _FlakyOnceLLM()
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        closed_events = []

        async def _on_closed(ev):
            closed_events.append(ev)

        app.bus.on_session_closed(_on_closed)
        try:
            now = time.time()
            for i in range(1, 4):
                app.db.append_message(
                    Message(
                        chat_id="group:7001",
                        chat_type="group",
                        sender_id="u1",
                        sender_name="阿明",
                        content=f"重要未读第 {i} 条",
                        created_at=now - (10 - i),
                    ),
                    chat_name="故障测试群",
                )

            # 1) Step 1 模型调用抛 502：游标绝不推进、未读不丢失、绝不发射 SessionClosedEvent 送去巩固
            out_fail = await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, chat_id="group:7001")
            await asyncio.sleep(0.03)
            self.assertEqual(out_fail.close_reason, "error")
            self.assertEqual(app.db.get_read_cursor("group:7001"), 0)
            unreads_after_fail = [u for u in app.db.get_unread_summaries() if u.chat_id == "group:7001"]
            self.assertEqual(len(unreads_after_fail), 1)
            self.assertEqual(unreads_after_fail[0].unread_count, 3)
            self.assertEqual(len(closed_events), 0)

            # 2) 下一次唤醒模型恢复：正常看到全部 3 条未读、推进游标并登记 observed_spans
            out_ok = await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, chat_id="group:7001")
            await asyncio.sleep(0.03)
            self.assertEqual(out_ok.close_reason, "model_closed")
            self.assertEqual(app.db.get_read_cursor("group:7001"), 3)
            self.assertEqual(app.db.get_unread_summaries(), [])
            self.assertEqual(len(closed_events), 1)
            self.assertEqual(len(closed_events[0].observed_spans), 1)
            self.assertEqual(
                (closed_events[0].observed_spans[0].start_seq, closed_events[0].observed_spans[0].end_seq),
                (1, 3),
            )

            # 3) 调度器 _loop 单轮异常自动恢复：首次触发抛异常后不退出，随后新信号照常唤醒并清零错误计数
            app.scheduler._error_backoff_base_sec = 0.02
            orig_run = app.scheduler.run_session_once
            calls = {"n": 0, "ok": asyncio.Event()}

            async def _flaky_run_once(sig):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("transient sqlite busy")
                res = await orig_run(sig)
                calls["ok"].set()
                return res

            app.scheduler.run_session_once = _flaky_run_once  # type: ignore[method-assign]
            await app.scheduler.start()
            from katbot.store.models import WakeSignal

            app.scheduler.submit_signal(WakeSignal(reason=WakeReason.HEARTBEAT, priority=50, chat_id="group:7001"))
            await asyncio.sleep(0.06)
            self.assertTrue(app.scheduler.is_alive)
            self.assertFalse(app.scheduler.fatal_event.is_set())
            self.assertIn("transient sqlite busy", app.scheduler.health_snapshot()["last_error"])

            # 恢复后再次投递信号能正常执行并重置 consecutive_errors
            app.scheduler.submit_signal(WakeSignal(reason=WakeReason.HEARTBEAT, priority=50, chat_id="group:7001"))
            await asyncio.wait_for(calls["ok"].wait(), timeout=2.0)
            await asyncio.sleep(0.02)
            self.assertTrue(app.scheduler.is_alive)
            self.assertEqual(app.scheduler.health_snapshot()["consecutive_errors"], 0)
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
