"""KatBot v1.8.1 专项端到端测试：
1. 醒来快照自动内联首群/目标群轻量预览（单步潜水、游标推进、Observed-Only 区间、直接上翻免 open）；
2. 兼容显式 open_chat + skim_chat(earlier_unread) 零退化，以及 wake_preview_enabled=False 关闭开关；
3. send_message(..., and_close=True) 单步合并发信退场（自动复用 memo / session_vibe / next_mode 及同回合连发）；
4. 过时检查/发信失败时不误关 Session、Core Tool Schema/Prompt 紧凑度及配置包往返校验。
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from katbot import __version__
from katbot.app import KatBotApp
from katbot.config import (
    BotIdentityConfig,
    KatBotConfig,
    LLMConfig,
    PromptsConfig,
    TransportConfig,
    WebUIConfig,
)
from katbot.config_packs import apply_sanitized_payload_to_config, snapshot_config_dict
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.store.models import Message, SessionClosedEvent, WakeReason
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport


def _make_v181_config(tmp_dir: Path, repo_root: Path) -> KatBotConfig:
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
        transport=TransportConfig(mode="mock", send_interval_min_sec=0.0, send_interval_max_sec=0.0),
        llm=LLMConfig(provider="mock"),
        webui=WebUIConfig(enabled=False),
    )


class V181FeaturesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parents[1]
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="katbot_v181_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    async def test_1_wake_preview_one_step_lurk_cursor_observed_and_scroll_up(self) -> None:
        """验证醒来自动内联目标会话最新 5 条：1 步直接潜水并推进已读游标、记录观察区间、支持首步直接上翻。"""
        cfg = _make_v181_config(self._tmp_dir / "t1", self._repo_root)
        cfg.horizon.wake_preview_enabled = True
        cfg.horizon.wake_preview_messages = 5
        cfg.horizon.open_chat_latest_count = 8
        cfg.horizon.scroll_page_size = 5
        cfg.memory.enable_background_consolidation = False

        llm = MockLLMClient(
            scripted_responses=[
                # 唤醒 1：看完醒来内联预览直接 1 步潜水（零 read_chat 往返）
                LLMResponse(
                    content="看了眼内联预览，大家在聊游戏，先潜水",
                    tool_calls=[
                        ToolCall(
                            "c1",
                            "close_session",
                            {"short_term_memo": "瞄了眼摸鱼群，先潜水", "session_vibe": "neutral", "next_mode": "rest"},
                        )
                    ],
                ),
                # 唤醒 2：看完内联预览，Step 1 直接 read_chat(action="up") 无需先 open
                LLMResponse(
                    content="往前翻一屏看看上下文",
                    tool_calls=[ToolCall("c2", "read_chat", {"action": "up"})],
                ),
                LLMResponse(
                    content="翻完了，撤",
                    tool_calls=[
                        ToolCall(
                            "c3",
                            "close_session",
                            {"short_term_memo": "翻了一屏前文后退场", "session_vibe": "neutral", "next_mode": "rest"},
                        )
                    ],
                ),
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        closed_events: list[SessionClosedEvent] = []

        async def _on_closed(ev: SessionClosedEvent) -> None:
            closed_events.append(ev)

        app.bus.on_session_closed(_on_closed)
        try:
            now = time.time()
            for i in range(1, 13):
                app.db.append_message(
                    Message(
                        chat_id="group:1001",
                        chat_type="group",
                        sender_id=f"u{i % 3}",
                        sender_name=f"群友{i % 3}",
                        content=f"摸鱼消息第 {i} 条",
                        created_at=now - (12 - i) * 20,
                    ),
                    chat_name="摸鱼群",
                )

            outcome1 = await app.trigger_manual_wake(
                reason=WakeReason.HEARTBEAT,
                summary="有 1 个会话共 12 条未读",
                chat_id="group:1001",
            )
            self.assertEqual(outcome1.steps, 1)
            self.assertEqual(outcome1.messages_sent, 0)
            self.assertEqual(outcome1.close_reason, "model_closed")

            # 验证醒来快照自动内联了最新 5 条 (8..12) 且标注了更早 7 条未读
            wake_msg1 = llm.call_history[0]["messages"][1]["content"]
            self.assertIn("【醒来自动预览：摸鱼群 (group:1001) · 最新 5 条】", wake_msg1)
            self.assertIn("上面还有约 7 条更早未读", wake_msg1)
            self.assertIn("摸鱼消息第 12 条", wake_msg1)
            self.assertIn("摸鱼消息第 8 条", wake_msg1)
            self.assertNotIn("摸鱼消息第 7 条", wake_msg1)

            # 已读游标已自动推进至 12（下次心跳不会重复唤醒）
            self.assertEqual(app.db.get_read_cursor("group:1001"), 12)
            self.assertEqual(app.db.get_unread_summaries(), [])

            # 所见即所记：观察区间仅覆盖实际预览的 8..12
            await asyncio.sleep(0.05)
            self.assertTrue(closed_events)
            spans1 = closed_events[-1].observed_spans
            self.assertEqual(len(spans1), 1)
            self.assertEqual((spans1[0].chat_id, spans1[0].start_seq, spans1[0].end_seq), ("group:1001", 8, 12))

            # 唤醒 2：再灌入 6 条新消息，Step 1 不调 open 直接 read_chat(action="up") 即可上翻
            for i in range(13, 19):
                app.db.append_message(
                    Message(
                        chat_id="group:1001",
                        chat_type="group",
                        sender_id="u1",
                        sender_name="群友1",
                        content=f"第二波消息第 {i} 条",
                        created_at=now + i,
                    ),
                    chat_name="摸鱼群",
                )
            outcome2 = await app.trigger_manual_wake(
                reason=WakeReason.HEARTBEAT,
                chat_id="group:1001",
            )
            self.assertEqual(outcome2.steps, 2)
            step2_tool_result = llm.call_history[2]["messages"][-1]["content"]
            self.assertIn("往上翻了一屏", step2_tool_result)
            self.assertIn("摸鱼消息第 12 条", step2_tool_result)
        finally:
            await app.stop()

    async def test_2_wake_preview_preserves_explicit_open_chat_and_disable_switch(self) -> None:
        """验证醒来预览后显式 open_chat 仍完整保留 earlier_unread 供 skim_chat，且可关闭预览。"""
        cfg = _make_v181_config(self._tmp_dir / "t2", self._repo_root)
        cfg.horizon.wake_preview_enabled = True
        cfg.horizon.wake_preview_messages = 5
        cfg.horizon.open_chat_latest_count = 8
        cfg.memory.enable_background_consolidation = False

        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(
                    content="显式点进群看 8 条",
                    tool_calls=[ToolCall("o1", "read_chat", {"action": "open", "chat_id": "group:2002"})],
                ),
                LLMResponse(
                    content="速览前面跳过的未读",
                    tool_calls=[
                        ToolCall("o2", "read_chat", {"action": "skim", "chat_id": "group:2002", "target": "earlier_unread"})
                    ],
                ),
                LLMResponse(
                    content="扫完了",
                    tool_calls=[ToolCall("o3", "close_session", {"short_term_memo": "扫完群"})],
                ),
            ]
        )
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            now = time.time()
            for i in range(1, 21):
                app.db.append_message(
                    Message(
                        chat_id="group:2002",
                        chat_type="group",
                        sender_id="u1",
                        sender_name="小明",
                        content=f"积压聊天第 {i} 条",
                        created_at=now - (20 - i) * 15,
                    ),
                    chat_name="积压群",
                )
            outcome = await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, chat_id="group:2002")
            self.assertEqual(outcome.close_reason, "model_closed")

            main_calls = [c for c in llm.call_history if c["role"] == "main"]
            # Step 2 收到 open_chat 返回，仍保留原始的 12 条更早未读（20 - 8 = 12）
            open_ret = main_calls[1]["messages"][-1]["content"]
            self.assertIn("上面还有约 12 条更早的未读消息未展开", open_ret)
            # Step 3 收到 skim 返回，说明 Skim Subagent 正常触发（未提示“前面没有积压未读”）
            skim_ret = main_calls[2]["messages"][-1]["content"]
            self.assertIn("快速扫过 积压群", skim_ret)

            # 关闭 wake_preview_enabled 后不再自动内联，且不推进未读游标
            cfg.horizon.wake_preview_enabled = False
            app.db.append_message(
                Message(chat_id="group:2003", chat_type="group", sender_id="u2", sender_name="小红", content="新消息"),
                chat_name="安静群",
            )
            llm_off = MockLLMClient(
                scripted_responses=[
                    LLMResponse(
                        content="直接撤",
                        tool_calls=[ToolCall("x1", "close_session", {"short_term_memo": "没点开直接撤"})],
                    )
                ]
            )
            app2 = KatBotApp(cfg, transport=MockTransport(), llm=llm_off, capabilities=[])
            try:
                await app2.trigger_manual_wake(reason=WakeReason.HEARTBEAT, chat_id="group:2003")
                wake_txt = llm_off.call_history[0]["messages"][1]["content"]
                self.assertNotIn("【醒来自动预览", wake_txt)
                self.assertEqual(app2.db.get_read_cursor("group:2003"), 0)
            finally:
                await app2.stop()
        finally:
            await app.stop()

    async def test_3_send_message_and_close_one_step_reply_and_multi_burst(self) -> None:
        """验证 send_message(and_close=True)：1 步完成看预览+回消息+交接退场，并支持同回合连发 2 句收尾。"""
        cfg = _make_v181_config(self._tmp_dir / "t3", self._repo_root)
        cfg.memory.enable_background_consolidation = False

        llm = MockLLMClient(
            scripted_responses=[
                # 唤醒 1：单步回复并直接退场（复用 memo / session_vibe / next_mode）
                LLMResponse(
                    content="小红叫我，回一句就歇",
                    tool_calls=[
                        ToolCall(
                            "s1",
                            "send_message",
                            {
                                "chat_id": "group:3003",
                                "text": "哈哈这就来凑热闹",
                                "and_close": True,
                                "next_mode": "rest",
                                "session_vibe": "good",
                                "memo": "随口回复了小红一句就继续歇着",
                            },
                        )
                    ],
                ),
                # 唤醒 2：同回合连发两句，第二句带 and_close=True & enter_active=True
                LLMResponse(
                    content="话题挺有趣，连发两句顺便切进活跃态",
                    tool_calls=[
                        ToolCall("b1", "send_message", {"chat_id": "group:3003", "text": "等等我先笑一会"}),
                        ToolCall(
                            "b2",
                            "send_message",
                            {
                                "chat_id": "group:3003",
                                "text": "这梗太离谱了",
                                "enter_active": True,
                                "and_close": True,
                                "session_vibe": "great",
                            },
                        ),
                    ],
                ),
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            app.db.append_message(
                Message(
                    chat_id="group:3003",
                    chat_type="group",
                    sender_id="u2",
                    sender_name="小红",
                    content="@Kat 出来聊两句",
                    is_at_bot=True,
                ),
                chat_name="欢脱群",
            )
            mood_before = app.state.psyche.mood.evaluate().score
            out1 = await app.trigger_manual_wake(
                reason=WakeReason.AT_BOT,
                summary="小红在欢脱群 @ 了你",
                chat_id="group:3003",
            )
            self.assertEqual(out1.steps, 1)
            self.assertEqual(out1.messages_sent, 1)
            self.assertEqual(out1.close_reason, "model_closed")
            self.assertEqual(out1.next_wake_hint, "rest")
            self.assertEqual(len(transport.sent_log), 1)
            self.assertEqual(transport.sent_log[0]["text"], "哈哈这就来凑热闹")

            handoff = app.state.short_term.load_handoff()
            self.assertEqual(handoff.short_term_memo, "随口回复了小红一句就继续歇着")
            self.assertEqual(handoff.mood, "愉快")
            self.assertGreater(app.state.psyche.mood.evaluate().score, mood_before)

            # 唤醒 2：同回合 2 条连发 + 第二条 and_close=True & enter_active=True -> 1 步完成且 next_mode 自动为 active
            app.db.append_message(
                Message(chat_id="group:3003", chat_type="group", sender_id="u3", sender_name="阿强", content="哈哈刚才那个梗笑死"),
                chat_name="欢脱群",
            )
            out2 = await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, chat_id="group:3003")
            self.assertEqual(out2.steps, 1)
            self.assertEqual(out2.messages_sent, 2)
            self.assertEqual(out2.close_reason, "model_closed")
            self.assertEqual(out2.next_wake_hint, "active")
            self.assertEqual([m["text"] for m in transport.sent_log[1:]], ["等等我先笑一会", "这梗太离谱了"])
        finally:
            await app.stop()

    async def test_4_and_close_guarded_on_stale_and_schema_config_pack_compat(self) -> None:
        """验证过时检查拦下 send_message(and_close=True) 时绝不误关 Session，并验证 Schema 大小、版本号与配置包往返。"""
        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (1, 8, 1))

        cfg = _make_v181_config(self._tmp_dir / "t4", self._repo_root)
        cfg.session.stale_check_threshold = 2
        cfg.memory.enable_background_consolidation = False

        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            # 1. Core Tool Schema 与 System Prompt 仍保持极简预算
            ctx_schema = ToolExecutionContext(session_id="s_v181")
            core_schemas = app.broker.get_openai_tools(ctx_schema)
            self.assertLess(len(json.dumps(core_schemas, ensure_ascii=False)), 12000)
            self.assertLess(len(app.context_builder.build_system_prompt()), 2200)

            # 2. 配置包序列化与反序列化包含 wake_preview_enabled / wake_preview_messages
            cfg.horizon.wake_preview_enabled = False
            cfg.horizon.wake_preview_messages = 3
            sanitized = snapshot_config_dict(cfg)
            self.assertIs(sanitized["horizon"]["wake_preview_enabled"], False)
            self.assertEqual(sanitized["horizon"]["wake_preview_messages"], 3)
            cfg2 = _make_v181_config(self._tmp_dir / "t4_copy", self._repo_root)
            apply_sanitized_payload_to_config(cfg2, sanitized)
            self.assertIs(cfg2.horizon.wake_preview_enabled, False)
            self.assertEqual(cfg2.horizon.wake_preview_messages, 3)

            # 3. send_message(and_close=True) 撞过时检查时，不得把 ctx.should_close 误设为 True
            cfg.horizon.wake_preview_enabled = True
            app.db.append_message(
                Message(chat_id="group:4004", chat_type="group", sender_id="u1", sender_name="路人A", content="旧话题"),
                chat_name="过时测试群",
            )
            ctx = ToolExecutionContext(session_id="s_stale")
            await app.broker.execute("read_chat", {"action": "open", "chat_id": "group:4004"}, ctx)
            # 在发消息前突然刷入 2 条新消息触发 stale_check
            app.db.append_message(
                Message(chat_id="group:4004", chat_type="group", sender_id="u2", sender_name="路人B", content="新话题1"),
                chat_name="过时测试群",
            )
            app.db.append_message(
                Message(chat_id="group:4004", chat_type="group", sender_id="u3", sender_name="路人C", content="新话题2"),
                chat_name="过时测试群",
            )
            ret = await app.broker.execute(
                "send_message",
                {"chat_id": "group:4004", "text": "旧回复", "and_close": True},
                ctx,
            )
            self.assertIn("话题可能变了", ret)
            self.assertFalse(ctx.should_close)
            self.assertEqual(ctx.messages_sent_count, 0)
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
