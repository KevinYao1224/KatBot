"""KatBot v1.8.1 专项端到端测试：
1. 醒来快照自动内联首群/目标群轻量预览（单步潜水、游标推进、Observed-Only 区间、直接上翻免 open）；
2. 兼容显式 open_chat + skim_chat(earlier_unread) 零退化，以及 wake_preview_enabled=False 关闭开关；
3. send_message(..., and_close=True) 单步合并发信退场（自动复用 memo / session_vibe / next_mode 及同回合连发）；
4. 过时检查/发信失败时不误关 Session、Core Tool Schema/Prompt 紧凑度及配置包往返校验。
"""

from __future__ import annotations
import asyncio
from katbot.capabilities.fun_dice import FunDiceCapability
from katbot.tools.registry import ToolExecutionContext
from katbot.llm.base import BaseLLMClient
from katbot.store.models import WakeSignal
from katbot.transport.onebot_ws import OneBotReverseWSTransport, parse_onebot_message_rich
from katbot.transport.qq_faces import resolve_emoji_like, resolve_qq_face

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


from tests.helpers import AsyncTestCase, collect_tool_outputs, make_test_config


class HorizonAndToolsTests(AsyncTestCase):
    def _build_app(self, llm: MockLLMClient):
        cfg = make_test_config(self._tmp_dir / "ht_core")
        cfg.horizon.handoff_tail_count = 6
        cfg.horizon.open_chat_latest_count = 5
        cfg.horizon.scroll_page_size = 5
        cfg.horizon.near_max_messages = 12
        cfg.horizon.near_max_age_sec = 3600
        cfg.horizon.mid_max_messages = 25
        cfg.horizon.mid_max_age_sec = 86400
        cfg.horizon.dynamic_unread_near_ratio = 0.0
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        return app, transport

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
                # 唤醒 1：单步回复并直接退场，显式交接和设置状态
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
                                "short_term_memo": "随口回复了小红一句就继续歇着",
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
        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (0, 8, 1))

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



    async def test_horizon_three_tiers_and_skim_subagent(self) -> None:
        """验证三层视野分辨率：进群只看最新 5 条 -> 相对上翻近景 -> 中景引导速览 -> 远景返回翻不到。"""
        llm = MockLLMClient(
            scripted_responses=[
                # 1. 打开高频群
                LLMResponse(
                    content="看看群里聊啥",
                    tool_calls=[ToolCall("c1", "read_chat", {"action": "open", "chat_id": "group:1001"})],
                ),
                # 2. 往上翻 1 屏（近景内，返回原文）
                LLMResponse(
                    content="再往上翻一屏看看前文",
                    tool_calls=[ToolCall("c2", "read_chat", {"action": "scroll_up", "chat_id": "group:1001", "steps": 1})],
                ),
                # 3. 继续往上翻（跨入中景，提示改用 skim_chat）
                LLMResponse(
                    content="继续往上翻",
                    tool_calls=[ToolCall("c3", "read_chat", {"action": "scroll_up", "chat_id": "group:1001", "steps": 2})],
                ),
                # 4. 用 skim_chat 速览前面未读（触发 Skim Subagent + 缓存）
                LLMResponse(
                    content="扫一眼前面跳过的未读",
                    tool_calls=[
                        ToolCall(
                            "c4",
                            "skim_chat",
                            {"chat_id": "group:1001", "target": "earlier_unread"},
                        )
                    ],
                ),
                # 5. 查询 10 天前的远古时间点（撞远景界，直接返回翻不到）
                LLMResponse(
                    content="试试找 10 天前",
                    tool_calls=[
                        ToolCall("c5", "skim_chat", {"chat_id": "group:1001", "target": "10天前"})
                    ],
                ),
                # 6. 潜水不发消息，直接收尾交接
                LLMResponse(
                    content="逛完了不说话，直接撤",
                    tool_calls=[
                        ToolCall(
                            "c6",
                            "close_session",
                            {"short_term_memo": "进群逛了一圈，没啥想接的话。", "mood": "淡定"},
                        )
                    ],
                ),
            ]
        )
        app, transport = self._build_app(llm)
        try:
            now = time.time()
            # 灌入 30 条测试消息（超过 open_chat_latest_count=5 和 near_max_messages=12）
            for i in range(1, 31):
                await transport.inject_message(
                    chat_id="group:1001",
                    chat_name="高频乐子群",
                    sender_id=f"u{i % 3}",
                    sender_name=f"群友{i % 3}",
                    content=f"测试闲聊第 {i} 条",
                    created_at=now - (30 - i) * 30,
                )

            outcome = await app.trigger_manual_wake()
            self.assertEqual(outcome.close_reason, "model_closed")
            self.assertEqual(outcome.messages_sent, 0)  # 验证允许“已读潜水”

            # 检查各步 tool 返回结果是否精准命中三层视野
            tool_outputs = collect_tool_outputs(llm.call_history)

            self.assertIn("最新 5 条消息", tool_outputs[0])
            self.assertIn("25 条更早的未读", tool_outputs[0])
            self.assertIn("往上翻了一屏", tool_outputs[1])
            self.assertIn("read_chat(action='skim')", tool_outputs[2])
            self.assertIn("大概印象", tool_outputs[3])
            self.assertIn("翻不到", tool_outputs[4])

            # 验证 Skim Subagent 确实被独立路由调用了 1 次
            skim_calls = [c for c in llm.call_history if c["role"] == "skim"]
            self.assertEqual(len(skim_calls), 1)
            # 验证进群后未读红点已清零
            self.assertEqual(app.db.get_unread_summaries(), [])
        finally:
            await app.stop()

    async def test_casual_games_sample_skill_and_roll_or_pick_tool(self) -> None:
        """验证按需样板 Skill（casual_games）动态加载并解锁 roll_or_pick 工具。"""
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(
                    tool_calls=[ToolCall("cg1", "load_skill", {"skill_name": "casual_games"})]
                ),
                LLMResponse(
                    tool_calls=[ToolCall("cg2", "roll_or_pick", {"mode": "coin"})]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall("cg3", "close_session", {"short_term_memo": "顺手抛了个硬币"})
                    ]
                ),
            ]
        )
        app, _transport = self._build_app(llm)
        try:
            outcome = await app.trigger_manual_wake()
            self.assertEqual(outcome.close_reason, "model_closed")

            wake_msg = llm.call_history[0]["messages"][1]["content"]
            self.assertIn("casual_games", wake_msg)
            self.assertNotIn("self_architecture", wake_msg)

            tool_outputs = collect_tool_outputs(llm.call_history)
            self.assertIn("已为你解锁专属工具：roll_or_pick", tool_outputs[0])
            self.assertIn("硬币抛出来了", tool_outputs[1])
        finally:
            await app.stop()

    async def test_group_join_leave_sync_and_list_chats(self) -> None:
        """验证启动群列表同步、进新群感知、退群标记与禁发保护以及 list_chats 工具。"""
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(tool_calls=[ToolCall("g1", "read_chat", {"action": "list"})]),
                LLMResponse(
                    tool_calls=[ToolCall("g2", "send_message", {"chat_id": "group:8001", "text": "旧群还能发吗"})]
                ),
                LLMResponse(
                    tool_calls=[ToolCall("g3", "read_chat", {"action": "open", "chat_id": "group:8003"})]
                ),
                LLMResponse(
                    tool_calls=[ToolCall("g4", "close_session", {"short_term_memo": "看过群列表和新群"})]
                ),
            ]
        )
        app, transport = self._build_app(llm)
        try:
            # 1. 启动同步：当前在 group:8001 与 group:8002
            await transport.inject_groups_sync([("group:8001", "老群A"), ("group:8002", "老群B")])
            self.assertEqual(len(app.db.list_chats()), 2)

            # 2. 模拟退出老群A（并给老群A先塞一条未读验证红点会被清零）
            await transport.inject_message(
                chat_id="group:8001",
                chat_name="老群A",
                sender_id="u1",
                sender_name="路人",
                content="再见",
            )
            await transport.inject_group_left("group:8001", "老群A")
            self.assertEqual(app.db.get_chat("group:8001").status, "left")
            self.assertEqual(app.db.get_unread_summaries(), [])

            # 3. 模拟刚被拉进新群C
            await transport.inject_group_joined("group:8003", "新群C")
            self.assertEqual(app.db.get_chat("group:8003").status, "active")

            await app.trigger_manual_wake()
            tool_outputs = collect_tool_outputs(llm.call_history)

            # list_chats 应包含老群B与新群C，不含已退出的老群A
            self.assertIn("老群B", tool_outputs[0])
            self.assertIn("新群C", tool_outputs[0])
            self.assertNotIn("老群A", tool_outputs[0])
            # 向已退出的老群A发消息应直接被拦截提示
            self.assertIn("已经不在群", tool_outputs[1])
            # 打开新群C能看到刚入群的系统动态
            self.assertIn("刚刚加入了群【新群C】", tool_outputs[2])
        finally:
            await app.stop()

    async def test_dynamic_horizon_and_catchup_steps_from_unread_and_wake_gap(self) -> None:
        """验证：未读较多与距上次唤醒间隔较长时，自动提升本轮工具调用步数上限并动态放宽可翻阅历史视野。"""
        from katbot.store.models import LastWakeRecord

        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(tool_calls=[ToolCall("dh1", "read_chat", {"action": "open", "chat_id": "group:9600"})]),
                # 往上翻 4 屏（每屏 5 条 = 20 条，加上进群 5 条 = 25 条 > 基础 near_max_messages=12 且时间跨越 5h > 基础 1h）
                LLMResponse(
                    tool_calls=[ToolCall("dh2", "read_chat", {"action": "scroll_up", "chat_id": "group:9600", "steps": 4})]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall("dh3", "close_session", {"short_term_memo": "翻完了睡醒后的积压消息"})
                    ]
                ),
            ]
        )
        cfg = make_test_config(self._tmp_dir / 'ht_dyn')
        cfg.data_dir = self._tmp_dir
        cfg.rhythm.sleep_start_hour = cfg.rhythm.sleep_end_hour = 0
        cfg.horizon.open_chat_latest_count = 5
        cfg.horizon.scroll_page_size = 5
        cfg.horizon.near_max_messages = 12
        cfg.horizon.near_max_age_sec = 3600  # 1 小时基线
        cfg.horizon.mid_max_messages = 60
        cfg.horizon.mid_max_age_sec = 86400
        cfg.horizon.dynamic_unread_near_ratio = 1.0
        cfg.horizon.dynamic_near_max_mult = 3.0  # 动态最高 36 条
        cfg.horizon.dynamic_near_age_max_mult = 8.0  # 动态最高 8 小时

        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        try:
            now = time.time()
            # 模拟上一次唤醒结束于 5 小时前
            app.db.save_last_wake(
                LastWakeRecord(
                    session_id="sess_old",
                    wake_reason="heartbeat",
                    close_reason="model_closed",
                    steps=2,
                    messages_sent=0,
                    started_at=now - 5 * 3600 - 20,
                    ended_at=now - 5 * 3600,
                )
            )
            # 灌入过去 4.5 小时内积累的 30 条未读消息
            for i in range(1, 31):
                await transport.inject_message(
                    chat_id="group:9600",
                    chat_name="久别重逢群",
                    sender_id=f"4100{i % 3}",
                    sender_name=f"夜猫{i % 3}",
                    content=f"积压消息 #{i}",
                    created_at=now - 4.5 * 3600 + i * 500,
                )

            # 1. 验证 BotState.compute_catchup_bonus 确实给出了步数与时长补偿
            bonus = app.state.compute_catchup_bonus(now)
            self.assertEqual(bonus["total_unread"], 30)
            self.assertGreaterEqual(bonus["extra_steps"], 5)  # 30//12=2 + 5h cap=4 -> +6
            self.assertGreater(bonus["extra_duration_sec"], 0.0)

            # 休息期普通巡检（HEARTBEAT）不吃 catchup 步数与时长膨胀
            patrol_budget = app.state.begin_session(WakeSignal(reason=WakeReason.HEARTBEAT), now)
            self.assertEqual(patrol_budget.max_steps, cfg.energy.rest_patrol_max_steps)
            self.assertEqual(patrol_budget.max_duration, cfg.session.max_duration_sec)
            # 直接强触发（如 @Bot）仍正常享受 catchup 步数与时长补偿
            direct_budget = app.state.begin_session(WakeSignal(reason=WakeReason.AT_BOT, chat_id="group:9600"), now)
            self.assertGreater(direct_budget.max_steps, cfg.session.max_steps)
            self.assertGreater(direct_budget.max_duration, cfg.session.max_duration_sec)

            # 2. 验证 scroll_up(steps=4) 在动态放宽视野后能直接高清翻出原文（不会在基线 12 条 / 1 小时处被拦）
            await app.trigger_manual_wake()
            tool_outputs = collect_tool_outputs(llm.call_history)
            self.assertIn("往上翻了一屏（20 条更早消息）", tool_outputs[1])
            self.assertIn("积压消息 #6", tool_outputs[1])
        finally:
            await app.stop()

    async def test_1_slim_core_tool_schema_and_skill_unlocking(self) -> None:
        """验证 Core Tools 合并收敛（12 核心工具 + 自然语言 Schema）、System Prompt 精简与按需 Skill（casual_games）解锁。"""
        from katbot.capabilities import FunDiceCapability

        cfg = make_test_config(self._tmp_dir / "t1")
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[FunDiceCapability()])
        try:
            ctx = ToolExecutionContext(session_id="s_schema")
            core_schemas = app.broker.get_openai_tools(ctx)
            core_names = {t["function"]["name"] for t in core_schemas}
            serialized = json.dumps(core_schemas, ensure_ascii=False)

            # 12 个常驻核心工具（含原 chat_extras 与 person_profile 工具全部直入核心库）
            self.assertEqual(
                core_names,
                {
                    "read_chat",
                    "glance_keyword",
                    "send_message",
                    "react_or_poke",
                    "listen_chat",
                    "close_session",
                    "memory",
                    "note_impression",
                    "check_person",
                    "update_person_impression",
                    "rename_person",
                    "load_skill",
                },
            )
            self.assertLess(len(serialized), 12000)

            # System Prompt 预算验证（Basic 包在合理预算内 < 2,200 字符）
            sys_prompt = app.context_builder.build_system_prompt()
            self.assertLess(len(sys_prompt), 2200)

            # 仅保留 casual_games 作为按需样板 Skill，roll_or_pick 默认隐藏
            self.assertNotIn("roll_or_pick", core_names)
            denied = await app.broker.execute("roll_or_pick", {"mode": "coin"}, ctx)
            self.assertIn("尚未启用", denied)

            loaded = await app.broker.execute("load_skill", {"skill_name": "casual_games"}, ctx)
            self.assertIn("roll_or_pick", loaded)
            self.assertIn("roll_or_pick", ctx.active_dynamic_tools)

            # 合并后的 memory 与 read_chat 正常执行，且旧工具名零 Schema 成本向后兼容
            res_mem = await app.broker.execute("memory", {"action": "list"}, ctx)
            self.assertIn("中期记忆池", res_mem)
            res_list = await app.broker.execute("read_chat", {"action": "list"}, ctx)
            self.assertIn("通讯录", res_list)
            self.assertNotIn("manage_plan", core_names)
            res_alias = await app.broker.execute("manage_plan", {"action": "list"}, ctx)
            self.assertIn("中期记忆池", res_alias)
        finally:
            await app.stop()

    async def test_4_qq_faces_reply_forward_poke_emoji_like_and_inspect_ref(self) -> None:
        """验证 QQ 小黄脸/大表情/Emoji、回复引用跳转/速览、合并转发翻页/速览、被戳一戳与被贴表情。"""
        # 1. 静态表情与 OneBot 消息段解析
        self.assertEqual(resolve_qq_face(179), "[表情:doge]")
        self.assertEqual(resolve_emoji_like("128077"), "👍")
        self.assertEqual(resolve_emoji_like("66"), "[爱心]")

        txt, is_at, meta = parse_onebot_message_rich(
            [
                {"type": "reply", "data": {"id": "pid_100"}},
                {"type": "at", "data": {"qq": "999999"}},
                {"type": "text", "data": {"text": " 哈哈哈😂 "}},
                {"type": "face", "data": {"id": "179"}},
                {"type": "mface", "data": {"summary": "[开心打滚]"}},
            ],
            "999999",
        )
        self.assertTrue(is_at)
        self.assertEqual(meta.get("reply_to_pid"), "pid_100")
        self.assertIn("😂", txt)
        self.assertIn("[表情:doge]", txt)
        self.assertIn("[大表情:开心打滚]", txt)

        # 2. 端到端测试：回复引用、合并转发（browse/skim）、被戳一戳、被贴表情
        cfg = make_test_config(self._tmp_dir / "t4")
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(content="这是合并转发的概括印象：大家讨论了周末聚餐。"),
                LLMResponse(content="这是引用原话前后文的概括印象：刚才在约定火锅时间。"),
            ]
        )
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            now = time.time()
            app.state.people.observe_sender("u1", "小明")
            app.state.people.observe_sender("u2", "小红")
            # 构造群聊记录：前情 -> 被引用原话(pid_100) -> bot 自己发的消息(pid_self) -> 引用回复 -> 合并转发(10条)
            app.db.append_message(
                Message(chat_id="group:900", chat_type="group", sender_id="u1", sender_name="小明", content="大家饿了吗", created_at=now - 300),
                chat_name="饭搭子群",
            )
            app.db.append_message(
                Message(
                    chat_id="group:900",
                    chat_type="group",
                    platform_msg_id="pid_100",
                    sender_id="u1",
                    sender_name="小明",
                    content="今晚七点去吃重庆火锅怎么样 [表情:doge]",
                    created_at=now - 240,
                ),
                chat_name="饭搭子群",
            )
            app.db.append_message(
                Message(
                    chat_id="group:900",
                    chat_type="group",
                    platform_msg_id="pid_self",
                    sender_id="999999",
                    sender_name="Kat",
                    content="听起来很香啊",
                    is_self=True,
                    created_at=now - 180,
                ),
                chat_name="饭搭子群",
            )
            app.db.append_message(
                Message(
                    chat_id="group:900",
                    chat_type="group",
                    platform_msg_id="pid_101",
                    sender_id="u2",
                    sender_name="小红",
                    content="我举双手赞成！",
                    raw={"_katbot_meta": {"reply_to_pid": "pid_100"}},
                    created_at=now - 120,
                ),
                chat_name="饭搭子群",
            )
            fwd_items = [
                {"sender_id": f"u{i}", "sender_name": f"路人{i}", "content": f"转发里的第{i}句话", "time": now - 100 + i}
                for i in range(1, 11)
            ]
            app.db.append_message(
                Message(
                    chat_id="group:900",
                    chat_type="group",
                    platform_msg_id="pid_102",
                    sender_id="u2",
                    sender_name="小红",
                    content="[合并转发(10条)]",
                    raw={"_katbot_meta": {"forwards": [{"forward_id": "fwd_abc", "count": 10, "items": fwd_items}]}},
                    created_at=now - 60,
                ),
                chat_name="饭搭子群",
            )

            # 3. 模拟 OneBot 被戳一戳 & 被贴表情通知
            ob = OneBotReverseWSTransport(cfg.transport, cfg.bot)
            ob._group_names["900"] = "饭搭子群"
            ob.set_on_message(app._handle_incoming_message)
            # 3a. 群友戳了 Bot
            await ob._handle_notice_event(
                {"notice_type": "notify", "sub_type": "poke", "group_id": 900, "user_id": "u1", "target_id": "999999"},
                "999999",
            )
            # 3b. 群友给 Bot 的消息 pid_self 贴了 👍 (128077)
            await ob._handle_notice_event(
                {
                    "notice_type": "group_msg_emoji_like",
                    "group_id": 900,
                    "user_id": "u2",
                    "message_id": "pid_self",
                    "is_add": True,
                    "likes": [{"emoji_id": "128077", "count": 1}],
                },
                "999999",
            )
            # 3c. 群友给别人消息 pid_100 贴表情 -> 应忽略不落库
            await ob._handle_notice_event(
                {
                    "notice_type": "group_msg_emoji_like",
                    "group_id": 900,
                    "user_id": "u2",
                    "message_id": "pid_100",
                    "is_add": True,
                    "likes": [{"emoji_id": "128077", "count": 1}],
                },
                "999999",
            )

            # 4. read_chat(action="open") 渲染检验：引用预览 + #r1、合并转发(10条) + #f1、被戳一戳、被贴表情👍
            ctx = ToolExecutionContext(session_id="s_ref")
            chat_out = await app.broker.execute("read_chat", {"action": "open", "chat_id": "group:900"}, ctx)
            self.assertIn('[回复 小明:"今晚七点去吃重庆火锅怎么样 [表情:doge…" | #r1]', chat_out)
            self.assertIn("[合并转发(10条) | #f1]", chat_out)
            self.assertNotIn("转发里的第1句话", chat_out)  # 默认不展开刷屏
            self.assertIn("[戳了戳你]", chat_out)
            self.assertIn("[给你的消息「听起来很香啊」贴了表情 👍]", chat_out)

            # 5. read_chat(action="ref", target="f1", mode="browse"|"skim")
            f_p1 = await app.broker.execute(
                "read_chat", {"action": "ref", "target": "f1", "mode": "browse", "page": 1}, ctx
            )
            self.assertIn("第 1/2 页（共 10 条）", f_p1)
            self.assertIn("转发里的第1句话", f_p1)
            self.assertIn("转发里的第8句话", f_p1)
            f_p2 = await app.broker.execute(
                "read_chat", {"action": "ref", "target": "f1", "mode": "browse", "page": 2}, ctx
            )
            self.assertIn("第 2/2 页（共 10 条）", f_p2)
            self.assertIn("转发里的第10句话", f_p2)

            f_skim = await app.broker.execute(
                "read_chat", {"action": "ref", "target": "f1", "mode": "skim"}, ctx
            )
            self.assertIn("合并转发 #f1（共 10 条）速览印象", f_skim)
            self.assertIn("转发里的第1句话", f_skim)

            # 6. read_chat(action="ref", target="r1") 跳转查看被引用原话前后文 + skim 概括
            r_browse = await app.broker.execute(
                "read_chat", {"action": "ref", "target": "r1", "mode": "browse"}, ctx
            )
            self.assertIn(">>> ", r_browse)
            self.assertIn("今晚七点去吃重庆火锅", r_browse)
            self.assertIn("大家饿了吗", r_browse)
            r_skim = await app.broker.execute(
                "read_chat", {"action": "ref", "target": "r1", "mode": "skim"}, ctx
            )
            self.assertIn("引用原话 #r1 前后文速览", r_skim)
            skim_calls = [c for c in llm.call_history if c["role"] == "skim"]
            self.assertEqual(len(skim_calls), 2)
        finally:
            await app.stop()

    async def test_7_unified_resting_preview_list_snippets_batch_read_and_concurrent_reads(self) -> None:
        """验证非活跃/活跃视野一致化（含群@与私聊唤醒）、空池提示、红点与 list 末尾消息预览、read_chat(chat_ids) 批量并发及同一步只读并发。"""
        import asyncio
        from katbot import __version__

        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (0, 11, 2))
        cfg = make_test_config(self._tmp_dir / 'ht_t7')
        self.assertEqual(cfg.horizon.wake_preview_messages, cfg.horizon.wake_preview_active_messages)
        self.assertEqual(cfg.horizon.wake_preview_max_chars, cfg.horizon.wake_preview_active_max_chars)

        skim_active = 0
        skim_max_concurrency = 0

        class _ConcurrentSkimLLM(BaseLLMClient):
            def __init__(self) -> None:
                super().__init__()
                self.main_step = 0

            async def chat(
                self,
                messages: list[dict[str, Any]],
                *,
                tools: list[dict[str, Any]] | None = None,
                role: str = "main",
                temperature: float | None = None,
                max_tokens: int | None = None,
                enable_thinking: bool | None = None,
                usage_meta: dict[str, Any] | None = None,
            ) -> LLMResponse:
                nonlocal skim_active, skim_max_concurrency
                if role == "skim":
                    skim_active += 1
                    skim_max_concurrency = max(skim_max_concurrency, skim_active)
                    try:
                        await asyncio.sleep(0.08)
                        return LLMResponse(content="大家在聊周末安排和游戏梗。")
                    finally:
                        skim_active -= 1
                self.main_step += 1
                if self.main_step == 1:
                    # 同一步并行发出两个不同群的 read_chat(skim)，应真并发执行
                    return LLMResponse(
                        tool_calls=[
                            ToolCall("sk1", "read_chat", {"action": "skim", "chat_id": "group:701"}),
                            ToolCall("sk2", "read_chat", {"action": "skim", "chat_id": "group:702"}),
                        ]
                    )
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "cl1",
                            "close_session",
                            {"notes": {"add": [{"text": "四个群都在聊周末活动", "priority": "mid"}]}},
                        )
                    ]
                )

        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=_ConcurrentSkimLLM(), capabilities=[])
        try:
            # 按 704 -> 703 -> 702 -> 701 顺序注入，使 701/702/703 位于前 3 优先预览，704 位于红点栏第 4 位
            for idx, gid in ((4, "704"), (3, "703"), (2, "702"), (1, "701")):
                cnt = 14 if idx <= 2 else 2
                for j in range(1, cnt + 1):
                    await transport.inject_message(
                        chat_id=f"group:{gid}",
                        chat_name=f"测试群{idx}",
                        sender_id=f"u_{idx}",
                        sender_name=f"群友{idx}",
                        content=f"群{idx}消息第{j}条内容",
                        raw={"sender": {"nickname": f"群友{idx}"}},
                    )

            # 1. 验证空池不再隐身 + 红点栏第 4 群附带末尾消息摘要且不推进游标
            obs = await app.context_builder.build_wake_observation_async(
                WakeSignal(reason=WakeReason.HEARTBEAT, priority=10)
            )
            self.assertIn("中期记忆池 · 空（0/8 条）", obs)
            self.assertIn("最新:", obs)
            self.assertIn("群4消息第2条内容", obs)
            self.assertEqual(app.db.get_read_cursor("group:704"), 0)

            # 1b. 验证群 @ 与私聊唤醒同样同步了多群展开、跨群批处理与退场 notes 引导
            await transport.inject_message(
                chat_id="private:8888",
                chat_name="老朋友",
                sender_id="8888",
                sender_name="老朋友",
                content="在吗，周末有空吗",
                raw={"sender": {"nickname": "老朋友"}},
            )
            obs_at = await app.context_builder.build_wake_observation_async(
                WakeSignal(reason=WakeReason.AT_BOT, priority=50, chat_id="group:701", meta={"sender_id": "u_1"})
            )
            self.assertIn("有人在群里直接 @ 了你", obs_at)
            self.assertIn("优先回应主触发会话", obs_at)
            self.assertIn("当前节律 · 休息期", obs_at)
            self.assertIn("测试群1", obs_at)
            self.assertIn("测试群2", obs_at)

            obs_dm = await app.context_builder.build_wake_observation_async(
                WakeSignal(
                    reason=WakeReason.AT_BOT,
                    priority=50,
                    chat_id="private:8888",
                    meta={"sender_id": "8888", "is_private_dm": True},
                )
            )
            self.assertIn("有人发来私聊找你", obs_dm)
            self.assertIn("优先回应主触发会话", obs_dm)
            self.assertIn("当前节律 · 休息期", obs_dm)
            self.assertIn("老朋友", obs_dm)
            self.assertIn("测试群1", obs_dm)

            # 2. 验证 read_chat(action="list") 附带各群最新消息预览，且不推进第 4 群游标
            ctx = ToolExecutionContext(session_id="s_batch")
            list_out = await app.broker.execute("read_chat", {"action": "list"}, ctx)
            self.assertIn("最新:", list_out)
            self.assertIn("群4消息第2条内容", list_out)
            self.assertEqual(app.db.get_read_cursor("group:704"), 0)

            # 3. 验证 read_chat(action="open", chat_ids=[...]) 一次打开多个群
            open_out = await app.broker.execute(
                "read_chat", {"action": "open", "chat_ids": ["group:703", "group:704"]}, ctx
            )
            self.assertIn("测试群3", open_out)
            self.assertIn("测试群4", open_out)
            self.assertIn("group:703", ctx.viewports)
            self.assertIn("group:704", ctx.viewports)

            # 4. 验证 read_chat(action="skim", chat_ids=[...]) 并发执行
            skim_max_concurrency = 0
            await app.broker.execute(
                "read_chat", {"action": "open", "chat_ids": ["group:701", "group:702"]}, ctx
            )
            # 重置游标让 701/702 保留 earlier_unread
            app.db.advance_read_cursor("group:701", 0)
            app.db.advance_read_cursor("group:702", 0)
            ctx_skim = ToolExecutionContext(session_id="s_skim")
            # 直接在 ctx_skim 中模拟已有 earlier_unread 视口
            m701 = app.db.get_latest_messages("group:701", 14)
            m702 = app.db.get_latest_messages("group:702", 14)
            from katbot.tools.registry import ChatViewport
            ctx_skim.viewports["group:701"] = ChatViewport(
                chat_id="group:701", chat_type="group",
                top_seq=m701[-5].seq, bottom_seq=m701[-1].seq,
                earlier_unread_start_seq=m701[0].seq, earlier_unread_end_seq=m701[-6].seq,
            )
            ctx_skim.viewports["group:702"] = ChatViewport(
                chat_id="group:702", chat_type="group",
                top_seq=m702[-5].seq, bottom_seq=m702[-1].seq,
                earlier_unread_start_seq=m702[0].seq, earlier_unread_end_seq=m702[-6].seq,
            )
            skim_batch_out = await app.broker.execute(
                "read_chat", {"action": "skim", "chat_ids": ["group:701", "group:702"]}, ctx_skim
            )
            self.assertIn("测试群1", skim_batch_out)
            self.assertIn("测试群2", skim_batch_out)
            self.assertEqual(skim_max_concurrency, 2)

            # 5. 验证 SessionRunner 同一步多只读 Tool Call 真并发（清 skim_cache 后重测）
            app.db._conn.execute("DELETE FROM skim_cache")
            app.db._conn.commit()
            app.db._conn.execute("UPDATE chat_cursors SET last_read_seq = 0")
            app.db._conn.commit()
            skim_max_concurrency = 0
            out = await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.HEARTBEAT, priority=10)
            )
            self.assertEqual(out.close_reason, "model_closed")
            self.assertEqual(skim_max_concurrency, 2)
            # 并且非活跃期退场通过 notes.add 0 额外步数记入了中期记忆池
            self.assertEqual(len(app.state.plans.list_pending()), 1)
        finally:
            await app.stop()

    async def test_bare_ids_route_only_to_unique_known_conversations(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = KatBotConfig()
            cfg.data_dir = Path(tmp)
            cfg.prompts.base_dir = self._repo_root / 'prompts'
            cfg.transport.outbox_cross_chat_min_sec = cfg.transport.outbox_cross_chat_max_sec = 0
            transport = MockTransport()
            app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
            try:
                app.db.upsert_chat('group:120', 'group', '测试群')
                app.db.upsert_chat('private:340', 'private', '测试好友')
                app.db.upsert_chat('group:123', 'group', '3400')
                await app.broker.execute('send_message', {'messages': [
                    {'chat_id': '120', 'text': '给群'}, {'chat_id': '340', 'text': '给好友'},
                ]}, ToolExecutionContext('batch'))
                self.assertTrue(await app.outbox.wait_idle(timeout=3))
                app.db.upsert_chat('private:120', 'private', '同号好友')
                for ref in ('120', '34', '3400', 'group:120'):
                    await app.broker.execute('send_message', {'chat_id': ref, 'text': ref}, ToolExecutionContext(ref))
                self.assertCountEqual([(m['chat_id'], m['text']) for m in transport.sent_log], [
                    ('group:120', '给群'), ('private:340', '给好友'), ('group:120', 'group:120'),
                ])
            finally:
                await app.stop()

    async def test_p1_9_glance_keyword_per_chat_offset_and_newest_unread(self) -> None:
        tmp = self._tmp_dir / "p1_9"
        cfg = make_test_config(tmp)
        cfg.horizon.mid_max_messages = 30
        cfg.horizon.dynamic_unread_near_ratio = 0.0
        cfg.horizon.open_chat_latest_count = 5

        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(
                    tool_calls=[
                        ToolCall("g1", "glance_keyword", {"chat_id": "group:quiet", "keyword": "秘密暗号"})
                    ]
                ),
                LLMResponse(tool_calls=[ToolCall("o1", "open_chat", {"chat_id": "group:busy"})]),
                LLMResponse(tool_calls=[ToolCall("c1", "close_session", {"short_term_memo": "done"})]),
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            # 1. Put 3 messages in quiet group including keyword
            await transport.inject_message(
                chat_id="group:quiet",
                chat_name="安静群",
                sender_id="u1",
                sender_name="阿静",
                content="这是秘密暗号123",
            )
            # Flood 520 messages into busy group to push global seq way ahead!
            for i in range(520):
                app.db.append_message(
                    Message(
                        chat_id="group:busy",
                        chat_type="group",
                        sender_id="u2",
                        sender_name="话痨",
                        content=f"刷屏消息 #{i}",
                    ),
                    chat_name="刷屏大群",
                )
            # Add 1 more message in quiet group so quiet's latest_seq is > 520 while quiet only has 2 msgs
            await transport.inject_message(
                chat_id="group:quiet",
                chat_name="安静群",
                sender_id="u1",
                sender_name="阿静",
                content="安静群最新一句",
            )

            await app.trigger_manual_wake()
            tool_outputs = {
                m["tool_call_id"]: m["content"]
                for c in llm.call_history
                if c["role"] == "main"
                for m in c["messages"]
                if m["role"] == "tool"
            }
            self.assertIn("秘密暗号123", tool_outputs["g1"])
            # And in busy group (520 msgs, latest 5 shown, 515 skipped), earlier_unread_cnt capped at newest 500
            self.assertIn("约 500 条更早的未读消息", tool_outputs["o1"])
        finally:
            await app.stop()

if __name__ == "__main__":
    unittest.main()
