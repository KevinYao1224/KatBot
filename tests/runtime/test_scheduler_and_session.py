"""Core scheduler, single-consciousness lock, session compaction, handoff, and fault-recovery tests."""

from __future__ import annotations

import asyncio
import json
import time
import unittest
from datetime import datetime
from unittest.mock import patch

from katbot.app import KatBotApp
from katbot.capabilities.fun_dice import FunDiceCapability
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.llm.openai_client import OpenAICompatibleLLMClient
from katbot.state.psyche import RhythmState
from katbot.store.models import LastWakeRecord, Message, SessionClosedEvent, WakeReason, WakeSignal
from katbot.transport.mock import MockTransport
from tests.helpers import AsyncTestCase, collect_tool_outputs, make_test_config


class SchedulerAndSessionTests(AsyncTestCase):
    def _build_app(self, llm: MockLLMClient):
        cfg = make_test_config(self._tmp_dir, self_id="99999")
        cfg.horizon.handoff_tail_count = 6
        cfg.horizon.open_chat_latest_count = 5
        cfg.horizon.scroll_page_size = 5
        cfg.horizon.near_max_messages = 12
        cfg.horizon.near_max_age_sec = 3600
        cfg.horizon.mid_max_messages = 25
        cfg.horizon.mid_max_age_sec = 86400
        cfg.horizon.dynamic_unread_near_ratio = 0.0
        cfg.session.listen_debounce_sec = 0.05
        cfg.session.default_listen_wait_sec = 3.0
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        return app, transport

    async def test_short_history_keeps_evidence_through_no_tool_retry(self) -> None:
        cfg = make_test_config(self._tmp_dir / "short")
        cfg.session.rolling_compact_enabled = True
        cfg.thinking.multi_chat = ""
        cfg.memory.enable_background_consolidation = False
        cfg.memory.wake_rag_enabled = False
        old_text = "原计划七点吃火锅"
        correction = "更正：餐厅改约八点了"
        sent = "收到，那就八点见"
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(
                    content="先看看原来的约定",
                    reasoning_content="别的供应商的思考不能写入历史",
                    tool_calls=[
                        ToolCall("original", "read_chat", {
                            "action": "open", "chat_id": "group:1001",
                        })
                    ],
                ),
                LLMResponse(
                    content="再确认另一边有没有改时间",
                    tool_calls=[ToolCall("correction", "read_chat", {"action": "open", "chat_id": "group:1002"})],
                ),
                LLMResponse(content="也许应该告诉她我会七点到"),
                LLMResponse(
                    content="根据改期消息确认八点",
                    tool_calls=[ToolCall("send", "send_message", {"chat_id": "group:1001", "text": sent})],
                ),
                LLMResponse(content="这段内心话不是交接备忘", tool_calls=[ToolCall("close", "close_session")]),
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            app.db.append_message(
                Message(chat_id="group:1001", chat_type="group", sender_id="u2",
                        sender_name="小红", content=old_text, is_at_bot=True),
                chat_name="摸鱼群",
            )
            app.db.append_message(
                Message(chat_id="group:1002", chat_type="group", sender_id="u3",
                        sender_name="小明", content=correction),
                chat_name="聚餐群",
            )
            outcome = await app.trigger_manual_wake(reason=WakeReason.AT_BOT, chat_id="group:1001")
            self.assertEqual(outcome.close_reason, "model_closed")
            self.assertEqual([item["text"] for item in transport.sent_log], [sent])
            self.assertIn(sent, app.state.short_term.load_handoff().short_term_memo)

            calls = [call for call in llm.call_history if call["role"] == "main"]
            self.assertEqual([call["thinking_level"] for call in calls], ["low"] * 5)
            self.assertEqual([call["usage_meta"]["compact_chars"] for call in calls], [0] * 5)
            requests = [call["messages"] for call in calls]
            self.assertEqual([len(msgs) for msgs in requests], [2, 4, 6, 8, 10])
            for earlier, later in zip(requests, requests[1:]):
                self.assertEqual(later[:len(earlier)], earlier)

            retry = requests[3]
            self.assertEqual(retry[2]["content"], "先看看原来的约定")
            self.assertNotIn("reasoning_content", retry[2])
            for index, call_id, evidence in ((2, "original", old_text), (4, "correction", correction)):
                tool_call = retry[index]["tool_calls"][0]
                self.assertEqual(tool_call["id"], call_id)
                self.assertEqual(tool_call["function"]["name"], "read_chat")
                self.assertEqual(json.loads(tool_call["function"]["arguments"])["action"], "open")
                self.assertEqual(retry[index + 1]["tool_call_id"], call_id)
                self.assertIn(evidence, retry[index + 1]["content"])
            self.assertEqual(retry[6], {"role": "assistant", "content": "也许应该告诉她我会七点到"})
            self.assertEqual(retry[7]["role"], "user")
            self.assertEqual(retry[7]["content"], app.prompts.render("no_tool_reminder"))
        finally:
            await app.stop()

    async def test_threshold_counts_reasoning_and_evicts_whole_parallel_exchanges(self) -> None:
        for enabled in (True, False):
            with self.subTest(compaction=enabled):
                cfg = make_test_config(self._tmp_dir / f"threshold_{enabled}")
                cfg.session.rolling_compact_enabled = enabled
                cfg.session.compact_context_max_chars = 24_000
                cfg.session.compact_max_chars = 120
                cfg.memory.enable_background_consolidation = False
                cfg.memory.wake_rag_enabled = False
                reasoning = " \n只在官方思考协议中回放\n" + "x" * cfg.session.compact_context_max_chars + " \n"
                old_memo = "重新确认旅行安排" + "旧" * 500
                sent = "收到了最终消息"
                llm = MockLLMClient(
                    scripted_responses=[
                        LLMResponse(
                            content="应该先看旧群",
                            reasoning_content=reasoning,
                            replay_reasoning_content=True,
                            tool_calls=[
                                ToolCall("old-a", "read_chat", {
                                    "action": "open", "chat_id": "group:1001", "memo": old_memo,
                                }),
                                ToolCall("old-b", "read_chat", {"action": "open", "chat_id": "group:1002"}),
                            ],
                        ),
                        LLMResponse(
                            content="现在并排看两个群",
                            replay_reasoning_content=True,
                            tool_calls=[
                                ToolCall("latest-a", "read_chat", {
                                    "action": "open", "chat_id": "group:1001", "memo": "尚未省略的备忘",
                                }),
                                ToolCall("latest-b", "read_chat", {"action": "open", "chat_id": "group:1002"}),
                            ],
                        ),
                        LLMResponse(
                            content="把这段未执行的意图当成历史事实是错的",
                            tool_calls=[ToolCall("send", "send_message", {
                                "chat_id": "group:1001", "text": sent, "and_close": True,
                            })],
                        ),
                    ],
                )
                app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
                try:
                    for pos, text in ((1, "甲群的最新消息"), (2, "乙群的最新消息")):
                        app.db.append_message(
                            Message(chat_id=f"group:100{pos}", chat_type="group", sender_id=f"u{pos}",
                                    sender_name=f"群友{pos}", content=text, is_at_bot=pos == 1),
                            chat_name=f"群{pos}",
                        )
                    outcome = await app.trigger_manual_wake(reason=WakeReason.AT_BOT, chat_id="group:1001")
                    self.assertEqual(outcome.close_reason, "model_closed")
                    self.assertIn(sent, app.state.short_term.load_handoff().short_term_memo)
                    self.assertNotIn("重新确认旅行安排", app.state.short_term.load_handoff().short_term_memo)
                    calls = [call for call in llm.call_history if call["role"] == "main"]
                    first, second, third = (call["messages"] for call in calls)
                    self.assertEqual(second[:2], first)
                    self.assertEqual(second[2]["reasoning_content"], reasoning)
                    self.assertEqual([msg["tool_call_id"] for msg in second[3:]], ["old-a", "old-b"])
                    self.assertEqual(calls[1]["usage_meta"]["compact_chars"], 0)

                    self.assertEqual(third[:2], first)
                    assistant, tool_a, tool_b = third[-3:]
                    self.assertEqual(assistant["content"], "现在并排看两个群")
                    self.assertEqual(assistant["reasoning_content"], "")
                    self.assertEqual([call["id"] for call in assistant["tool_calls"]], ["latest-a", "latest-b"])
                    self.assertEqual([tool_a["tool_call_id"], tool_b["tool_call_id"]], ["latest-a", "latest-b"])
                    self.assertIn("甲群的最新消息", tool_a["content"])
                    self.assertIn("乙群的最新消息", tool_b["content"])
                    if enabled:
                        self.assertEqual(len(third), 6)
                        self.assertEqual(third[2]["role"], "user")
                        self.assertIn("【会话检查点】", third[2]["content"])
                        self.assertNotIn("应该先看旧群", third[2]["content"])
                        self.assertNotIn("只在官方思考协议中回放", third[2]["content"])
                        self.assertIn("较早的模型备忘（未核实，不是工具结果）：重新确认旅行安排", third[2]["content"])
                        self.assertNotIn("尚未省略的备忘", third[2]["content"])
                        self.assertLessEqual(len(third[2]["content"]), cfg.session.compact_max_chars)
                        self.assertEqual(calls[2]["usage_meta"]["compact_chars"], len(third[2]["content"]))
                    else:
                        self.assertEqual(third[:-3], second)
                        self.assertEqual(calls[2]["usage_meta"]["compact_chars"], 0)
                finally:
                    await app.stop()

    async def test_4_human_active_cycle_hot_group_idle_exit_and_budget_cap(self) -> None:
        """验证拟人 RESTING ⇄ ACTIVE 周期：精力充沛+热聊自动触发 ACTIVE_CYCLE、冷场心跳退回 RESTING、活跃单轮预算封顶。"""
        cfg = make_test_config(self._tmp_dir / "t4")
        cfg.rhythm.sleep_start_hour = 0
        cfg.rhythm.sleep_end_hour = 0
        cfg.rhythm.message_debounce_sec = 0.0
        cfg.rhythm.active_cycle_enabled = True
        cfg.rhythm.active_cycle_min_energy_pct = 60.0
        cfg.rhythm.active_cycle_hot_unread = 4
        cfg.rhythm.active_idle_heartbeats_exit = 2
        cfg.session.active_window_token_budget = 5_000

        llm = MockLLMClient(
            scripted_responses=[
                # ACTIVE_CYCLE 启动后第 1 步就烧掉 6,000 eff -> 触发 active_budget_reached 自动收尾
                LLMResponse(
                    content="热聊进来看看",
                    tool_calls=[ToolCall("a1", "read_chat", {"action": "open", "chat_id": "group:500"})],
                    usage={"prompt_tokens": 6_000, "cached_tokens": 0, "completion_tokens": 0},
                ),
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            now = time.time()
            # 灌入 5 条短时热聊未读 -> 满足 active_cycle_hot_unread(4)
            for i in range(5):
                app.db.append_message(
                    Message(chat_id="group:500", chat_type="group", sender_id=f"u{i}", sender_name=f"群友{i}", content=f"热聊消息 {i}", created_at=now - 10 + i),
                    chat_name="热聊群",
                )

            # 心跳检查应直接触发 ACTIVE_CYCLE，并在预算达到 5,000 后优雅停止（不无限滚雪球）
            outcome = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNotNone(outcome)
            self.assertEqual(outcome.close_reason, "active_budget_reached")
            main_call = [c for c in llm.call_history if c["role"] == "main"][0]
            self.assertEqual(main_call["usage_meta"]["wake_reason"], WakeReason.ACTIVE_CYCLE.value)
            self.assertIn("自然上线刷刷群水一会儿", main_call["messages"][1]["content"])

            # 模拟处于 ACTIVE 且连续 2 次心跳无未读 -> 自动下线回 RESTING 蓄电
            app.state.psyche.rhythm.enter_active(now)
            self.assertEqual(app.state.psyche.rhythm.state, RhythmState.ACTIVE)
            await app.scheduler._handle_heartbeat_tick()
            self.assertEqual(app.state.psyche.rhythm.state, RhythmState.ACTIVE)
            await app.scheduler._handle_heartbeat_tick()
            self.assertEqual(app.state.psyche.rhythm.state, RhythmState.RESTING)
        finally:
            await app.stop()

    async def test_handoff_includes_verbatim_tail_across_sessions(self) -> None:
        """验证两次唤醒之间自动附带最后聚焦会话的最后 5-10 句原文直接引用。"""
        llm = MockLLMClient(
            scripted_responses=[
                # Session 1：进群发一句然后退场
                LLMResponse(
                    tool_calls=[ToolCall("s1_1", "open_chat", {"chat_id": "group:2002"})]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall("s1_2", "send_message", {"chat_id": "group:2002", "text": "笑死，太抽象了"})
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "s1_3",
                            "close_session",
                            {"short_term_memo": "刚在游戏群吐槽了新版本。", "mood": "开心"},
                        )
                    ]
                ),
                # Session 2：醒来直接退场，检查 Wake Context 里有没有带原文尾巴
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "s2_1",
                            "close_session",
                            {"short_term_memo": "第二次醒来看看。", "mood": "平静"},
                        )
                    ]
                ),
            ]
        )
        app, transport = self._build_app(llm)
        try:
            for idx, line in enumerate(["今晚开黑吗", "新英雄数值崩了", "策划又在整活"]):
                await transport.inject_message(
                    chat_id="group:2002",
                    chat_name="开黑群",
                    sender_id="u1",
                    sender_name="阿明",
                    content=line,
                    created_at=time.time() - 10 + idx,
                )

            await app.trigger_manual_wake()
            handoff = app.memory.load_handoff()
            self.assertEqual(handoff.short_term_memo, "刚在游戏群吐槽了新版本。")
            # 应包含刚才听到的 3 句 + 自己发的 1 句原话
            tail_texts = [x["content"] for x in handoff.verbatim_tail]
            self.assertIn("策划又在整活", tail_texts)
            self.assertIn("笑死，太抽象了", tail_texts)

            # 第二次唤醒时，检查初始 User Prompt 自动包含了原文尾巴
            await app.trigger_manual_wake()
            second_session_wake_msg = llm.call_history[-1]["messages"][1]["content"]
            self.assertIn("当时最后几句原话", second_session_wake_msg)
            self.assertIn("笑死，太抽象了", second_session_wake_msg)
            self.assertIn("策划又在整活", second_session_wake_msg)
        finally:
            await app.stop()

    async def test_listen_chat_continuous_conversation_and_interrupt(self) -> None:
        """验证 listen_chat 连续专注对话模式（同一 Session 持续收发）以及旁路打断机制。"""
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(tool_calls=[ToolCall("l1", "read_chat", {"action": "open", "chat_id": "group:3003"})]),
                LLMResponse(
                    tool_calls=[
                        ToolCall("l2", "send_message", {"chat_id": "group:3003", "text": "细说咋回事？"})
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "l3",
                            "listen_chat",
                            {"chat_id": "group:3003", "max_wait_sec": 3},
                        )
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall("l4", "send_message", {"chat_id": "group:3003", "text": "好家伙这也太离谱了"})
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "l5",
                            "close_session",
                            {
                                "short_term_memo": "和阿明连聊了两轮八卦。",
                                "mood": "吃瓜",
                                "next_wake_hint": "soon",
                            },
                        )
                    ]
                ),
            ]
        )
        app, transport = self._build_app(llm)
        try:
            await transport.inject_message(
                chat_id="group:3003",
                chat_name="八卦群",
                sender_id="u1",
                sender_name="阿明",
                content="出大事了兄弟们",
            )

            # 启动 Session 的同时，在 0.15 秒后模拟对方在同群连发 2 条回复
            async def _reply_later() -> None:
                await asyncio.sleep(0.15)
                await transport.inject_message(
                    chat_id="group:3003",
                    chat_name="八卦群",
                    sender_id="u1",
                    sender_name="阿明",
                    content="公司楼下奶茶店买一送一",
                )
                await transport.inject_message(
                    chat_id="group:3003",
                    chat_name="八卦群",
                    sender_id="u1",
                    sender_name="阿明",
                    content="我直接炫了两杯",
                )

            reply_task = asyncio.create_task(_reply_later())
            outcome = await app.trigger_manual_wake()
            await reply_task

            self.assertEqual(outcome.messages_sent, 2)
            self.assertEqual(app.rhythm.state, RhythmState.ACTIVE)
            # 验证 listen_chat 防抖聚合了两条连发回复并回到同一个 Session
            listen_res = collect_tool_outputs(llm.call_history)[2]
            self.assertIn("公司楼下奶茶店买一送一", listen_res)
            self.assertIn("我直接炫了两杯", listen_res)
        finally:
            await app.stop()

    async def test_single_consciousness_interrupt_notice_during_active_session(self) -> None:
        """验证单意识锁：Session 运行期间收到管理员消息时不会开启第二个 Session，而是转为旁路提醒。"""
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(
                    tool_calls=[ToolCall("i0", "open_chat", {"chat_id": "group:5005"})]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall("i1", "listen_chat", {"chat_id": "group:5005", "max_wait_sec": 4})
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall("i2", "close_session", {"short_term_memo": "收到管理员旁路提醒后退出"})
                    ]
                ),
            ]
        )
        app, transport = self._build_app(llm)
        try:
            await transport.inject_message(
                chat_id="group:5005",
                chat_name="摸鱼群",
                sender_id="u1",
                sender_name="路人",
                content="在吗",
            )

            listening = asyncio.Event()
            wait = app.bus.wait_for_chat_or_interrupt

            async def mark_listening(chat_id, timeout):
                listening.set()
                return await wait(chat_id, timeout)

            async def _admin_ping_during_listen() -> None:
                await asyncio.wait_for(listening.wait(), 2)
                # 管理员（10000）在 Session listen_chat 挂起等待期间发私聊
                await transport.inject_message(
                    chat_id="private:10000",
                    chat_name="管理员",
                    sender_id="10000",
                    sender_name="管理员",
                    content="过来私聊一下",
                )

            with patch.object(app.bus, "wait_for_chat_or_interrupt", side_effect=mark_listening):
                ping_task = asyncio.create_task(_admin_ping_during_listen())
                outcome = await app.trigger_manual_wake()
                await ping_task

            self.assertEqual(outcome.close_reason, "model_closed")
            listen_tool_res = collect_tool_outputs(llm.call_history)[1]
            self.assertIn("旁路新动态", listen_tool_res)
            self.assertIn("管理员", listen_tool_res)
            self.assertEqual(app.bus.drain_wakes(), [])
        finally:
            await app.stop()

    async def test_undelivered_urgent_notices_survive_session_close_and_request_failure(self) -> None:
        first = WakeSignal(WakeReason.ADMIN_MESSAGE, 80, summary="first urgent notice", interrupt_active=True)
        late = WakeSignal(WakeReason.ADMIN_MESSAGE, 80, summary="late urgent notice", interrupt_active=True)
        close = LLMResponse(tool_calls=[ToolCall("close", "close_session", {})])
        read = LLMResponse(tool_calls=[
            ToolCall("read", "glance_keyword", {"chat_id": "group:100", "keyword": "hello"})
        ])
        for mode, close_reason, pending in (
            ("close", "model_closed", [first]),
            ("max_steps", "max_steps_reached", [first]),
            ("failure", "error", [first]),
            ("success", "model_closed", [late]),
        ):
            with self.subTest(mode=mode):
                llm = MockLLMClient()
                app, _transport = self._build_app(llm)
                app.cfg.rhythm.sleep_start_hour = app.cfg.rhythm.sleep_end_hour = 0
                app.cfg.energy.enabled = False
                app.cfg.session.max_steps = 1 if mode == "max_steps" else 2
                steps = 0

                async def respond(messages, **_kwargs):
                    nonlocal steps
                    steps += 1
                    if steps == 1:
                        self.assertTrue(app.scheduler.submit_signal(first))
                        self.assertEqual(app.bus.drain_wakes(), [])
                        return close if mode == "close" else read
                    self.assertIn(first.summary, messages[-1]["content"])
                    if mode == "failure":
                        raise RuntimeError("local model request failed")
                    self.assertTrue(app.scheduler.submit_signal(late))
                    return close

                try:
                    app.db.upsert_chat("group:100", "group", "Test group")
                    with patch.object(llm, "chat_safe", side_effect=respond):
                        outcome = await app.trigger_manual_wake(reason=WakeReason.ADMIN_MESSAGE)
                    self.assertEqual(outcome.close_reason, close_reason)
                    self.assertEqual(app.bus.drain_wakes(), pending)
                finally:
                    await app.stop()

    async def test_scheduler_keeps_a_wake_dequeued_as_reschedule_wins(self) -> None:
        app, _transport = self._build_app(MockLLMClient())
        claimed = asyncio.Event()
        signal = WakeSignal(WakeReason.ADMIN_MESSAGE, 80)
        get_wake = app.bus.get_wake

        async def finish_dequeue(timeout=None):
            wake = await get_wake(timeout)
            claimed.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                # CPython 3.11's nested wait_for can return an already-consumed item on cancellation.
                return wake

        try:
            with patch.object(app.bus, "get_wake", side_effect=finish_dequeue):
                waiter = asyncio.create_task(app.scheduler._wait_wake_or_reschedule(60))
                app.bus.emit_wake(signal)
                await asyncio.wait_for(claimed.wait(), 2)
                app.scheduler.reschedule()
                self.assertEqual(await asyncio.wait_for(waiter, 2), (signal, False))
                self.assertEqual(app.bus.drain_wakes(), [])
        finally:
            await app.stop()

    async def test_reschedule_applies_sleep_clock_and_keeps_a_short_followup(self) -> None:
        app, _transport = self._build_app(MockLLMClient())
        cfg = app.cfg
        hour = datetime.now().hour
        cfg.rhythm.sleep_start_hour, cfg.rhythm.sleep_end_hour = (hour - 1) % 24, (hour + 2) % 24
        cfg.rhythm.sleep_tick_min_sec = cfg.rhythm.sleep_tick_max_sec = 900
        cfg.rhythm.active_brief_rest_min_sec = cfg.rhythm.active_brief_rest_max_sec = 15
        cfg.energy.enabled = False
        rhythm = app.state.psyche.rhythm
        schedules = asyncio.Queue()
        wait = app.scheduler._wait_wake_or_reschedule

        async def capture(delay):
            schedules.put_nowait((rhythm.state, delay))
            return await wait(delay)

        try:
            with patch.object(app.scheduler, "_wait_wake_or_reschedule", side_effect=capture):
                await app.scheduler.start()
                self.assertEqual(await asyncio.wait_for(schedules.get(), 2), (RhythmState.SLEEPING, 900))
                cfg.rhythm.sleep_start_hour = cfg.rhythm.sleep_end_hour = 0
                app.scheduler.reschedule()
                state, delay = await asyncio.wait_for(schedules.get(), 2)
                self.assertEqual(state, RhythmState.RESTING)
                self.assertLess(delay, 900)
                rhythm.on_session_finished(next_mode="active_soon")
                app.scheduler.reschedule()
                self.assertEqual(await asyncio.wait_for(schedules.get(), 2), (RhythmState.ACTIVE, 15))
                app.scheduler.reschedule()
                self.assertEqual(await asyncio.wait_for(schedules.get(), 2), (RhythmState.ACTIVE, 15))
        finally:
            await app.stop()

    async def test_rest_patrol_calibrates_once_per_empty_filtered_and_waking_tick(self) -> None:
        llm = MockLLMClient(scripted_responses=[
            LLMResponse(tool_calls=[ToolCall("close", "close_session", {})])
        ])
        app, _transport = self._build_app(llm)
        app.cfg.rhythm.sleep_start_hour = app.cfg.rhythm.sleep_end_hour = 0
        app.cfg.rhythm.active_cycle_enabled = False
        app.cfg.rhythm.rest_min_unread = 2
        app.cfg.rhythm.rest_max_unread_age_sec = 0
        app.cfg.energy.proactive_enabled = False
        app.cfg.energy.enabled = False
        planner = app.state.psyche.energy_engine.planner
        try:
            self.assertIsNotNone(planner)
            before = planner.evaluate().rest_wake_prob
            self.assertIsNone(await app.scheduler._handle_heartbeat_tick())
            after_empty = planner.evaluate().rest_wake_prob
            self.assertEqual(after_empty, round(before * 0.92, 3))
            for i in range(2):
                app.db.append_message(Message(
                    chat_id="group:100", chat_type="group", sender_id="101",
                    sender_name="Friend", content=f"message {i}",
                ))
                if i == 0:
                    self.assertIsNone(await app.scheduler._handle_heartbeat_tick())
                    after_filtered = planner.evaluate().rest_wake_prob
                    self.assertEqual(after_filtered, round(after_empty * 0.92, 3))
            outcome = await app.scheduler._handle_heartbeat_tick()
            self.assertEqual(outcome.close_reason, "model_closed")
            self.assertEqual(planner.evaluate().rest_wake_prob, round(after_filtered * 0.92 + 0.08, 3))
        finally:
            await app.stop()

    async def test_shutdown_joins_cancelled_memory_handlers_before_closing_db(self) -> None:
        app, _transport = self._build_app(MockLLMClient())
        started = asyncio.Event()
        cleaned = asyncio.Event()
        wait = app.bus.wait_background_tasks

        async def handler(_event):
            started.set()
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                app.db.get_chat("group:100")
                cleaned.set()

        async def expire_grace_period(timeout, **kwargs):
            await wait(timeout=0, **kwargs)

        app.bus.on_session_closed(handler)
        app.bus.emit_session_closed(SessionClosedEvent("test", 0, 0, "test"))
        try:
            await asyncio.wait_for(started.wait(), 2)
        finally:
            with patch.object(app.bus, "wait_background_tasks", side_effect=expire_grace_period):
                await app.stop()
        self.assertTrue(cleaned.is_set())

    async def test_unified_bot_state_module_and_last_wake_record(self) -> None:
        """验证独立统一状态模块 BotState：聚合 6 大状态域、记录上一次唤醒行为、调度器与 Session 统一经由 BotState 访问。"""
        from katbot.state import BotState
        from katbot.state.cli import clear_memory_data, export_memory_data, import_memory_data

        llm = MockLLMClient(
            scripted_responses=[
                # Session 1：进群发 1 句，加 1 条计划，主动退出
                LLMResponse(tool_calls=[ToolCall("u1", "read_chat", {"action": "open", "chat_id": "group:9400"})]),
                LLMResponse(
                    tool_calls=[
                        ToolCall("u2", "send_message", {"chat_id": "group:9400", "text": "刚看到消息"})
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "u3",
                            "manage_plan",
                            {"action": "add", "content": "晚点再看看群里有没有新梗", "delay_minutes": 30},
                        )
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "u4",
                            "close_session",
                            {
                                "short_term_memo": "回了一句并记了个稍后回群看看的计划。",
                                "mood": "轻松",
                                "next_wake_hint": "normal",
                            },
                        )
                    ]
                ),
                # Session 2：醒来后立刻关闭，验证 Wake Observation 注入了上次唤醒行为与全部状态快照
                LLMResponse(
                    tool_calls=[
                        ToolCall("u5", "close_session", {"short_term_memo": "第二次巡检结束"})
                    ]
                ),
            ]
        )
        app, transport = self._build_app(llm)
        try:
            # 1. 验证调度器、上下文构建器与 Session 执行器均统一依赖唯一的 BotState 实例
            self.assertIsInstance(app.state, BotState)
            self.assertIs(app.scheduler._state, app.state)
            self.assertIs(app.context_builder._state, app.state)
            self.assertIs(app.session_runner._state, app.state)

            await transport.inject_message(
                chat_id="group:9400",
                chat_name="状态测试群",
                sender_id="40001",
                sender_name="阿强",
                content="有人在吗",
            )
            await app.state.long_term.anote_impression(
                content="阿强喜欢半夜分享冷门独立游戏",
                scope_type="user",
                scope_id="40001",
                category="preference",
                keywords="阿强 独立游戏",
                importance=0.8,
            )

            # Session 1 执行
            outcome1 = await app.trigger_manual_wake(
                reason=WakeReason.AT_BOT,
                summary="阿强在状态测试群 @ 了你",
                chat_id="group:9400",
            )
            self.assertEqual(outcome1.messages_sent, 1)

            # 2. 验证 LastWakeRecord（上一次唤醒行为）已持久化到 BotState.short_term
            lw = app.state.short_term.load_last_wake()
            self.assertIsNotNone(lw)
            self.assertEqual(lw.session_id, outcome1.session_id)
            self.assertEqual(lw.wake_reason, WakeReason.AT_BOT.value)
            self.assertEqual(lw.messages_sent, 1)
            self.assertEqual(lw.close_reason, "model_closed")
            self.assertEqual(lw.focus_chat_id, "group:9400")
            self.assertEqual(lw.focus_chat_name, "状态测试群")

            # 3. 验证 BotState.build_wake_snapshot 一次性聚合 6 大状态域
            snap = app.state.build_wake_snapshot(
                WakeSignal(reason=WakeReason.HEARTBEAT, summary="巡检")
            )
            self.assertEqual(snap.handoff.mood, "轻松")
            self.assertIsNotNone(snap.last_wake)
            self.assertEqual(len(snap.pending_plans), 1)
            self.assertGreaterEqual(len(snap.serendipity_sparks), 1)
            self.assertIn("精力：", snap.rhythm_line)
            self.assertIn("心情：", snap.rhythm_line)
            self.assertIn("上次唤醒行为", snap.handoff_section)
            self.assertIn("发了 1 句", snap.handoff_section)
            self.assertIn("状态测试群", snap.handoff_section)

            # 4. Session 2 醒来时，Wake Observation 中真实包含上次唤醒行为、短期截断、计划与随机联想
            await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, summary="二次巡检")
            s2_wake_msg = [c for c in llm.call_history if c["role"] == "main"][-1]["messages"][1]["content"]
            self.assertIn("上次唤醒行为", s2_wake_msg)
            self.assertIn("被群友@醒", s2_wake_msg)
            self.assertIn("晚点再看看群里有没有新梗", s2_wake_msg)
            self.assertIn("冷门独立游戏", s2_wake_msg)
        finally:
            await app.stop()

        # 5. 验证 CLI 导出/清空/导入完整保留 last_wake 记录
        cfg = make_test_config(self._tmp_dir / 'ss_core')
        cfg.data_dir = self._tmp_dir
        backup = self._tmp_dir / "state_backup.json"
        export_memory_data(cfg, backup, fmt="json")
        clear_memory_data(cfg, scope="handoff")
        await import_memory_data(cfg, backup, replace=False)

        from katbot.store.db import KatBotDB

        db_check = KatBotDB(cfg.db_path)
        try:
            restored_lw = db_check.load_last_wake()
            self.assertIsNotNone(restored_lw)
            self.assertEqual(restored_lw.wake_reason, WakeReason.HEARTBEAT.value)
            self.assertEqual(restored_lw.close_reason, "model_closed")
        finally:
            db_check.close()

    async def test_decoupled_active_mode_higher_cap_brief_rest_and_30s_heartbeat(self) -> None:
        """验证：回复消息与进入 ACTIVE 解耦、ACTIVE 允许连续发 7-8 条、结束后可选退出 ACTIVE / 歇十几秒再来一轮 / 按 30s 心跳巡检。"""
        scripted: list[LLMResponse] = [
            # Session 1 (RESTING): 回复 1 句，但显式选 next_mode='rest' -> 保持 RESTING，不进入 ACTIVE！
            LLMResponse(tool_calls=[ToolCall("d1", "read_chat", {"action": "open", "chat_id": "group:9500"})]),
            LLMResponse(
                tool_calls=[
                    ToolCall("d2", "send_message", {"chat_id": "group:9500", "text": "随口回一句就撤"})
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        "d3",
                        "close_session",
                        {"short_term_memo": "随口回了一句不想进活跃期", "next_mode": "rest"},
                    )
                ]
            ),
            # Session 2 (RESTING -> 主动 enter_active=True 切入 ACTIVE): 连续发 7 条消息，收尾选 active_soon（歇十几秒再来一轮）
            LLMResponse(tool_calls=[ToolCall("d4", "read_chat", {"action": "open", "chat_id": "group:9500"})]),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        "d5",
                        "send_message",
                        {"chat_id": "group:9500", "text": "聊到兴头上了第1句", "enter_active": True},
                    )
                ]
            ),
        ]
        for idx in range(2, 8):
            scripted.append(
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            f"d_msg_{idx}",
                            "send_message",
                            {"chat_id": "group:9500", "text": f"活跃连聊第{idx}句"},
                        )
                    ]
                )
            )
        scripted.extend(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "d_close2",
                            "close_session",
                            {"short_term_memo": "连发了7句，歇十几秒再看一轮", "next_mode": "active_soon"},
                        )
                    ]
                ),
                # Session 3 (已在 ACTIVE): 发 1 句后选择 next_mode='active'（继续保持 30s 活跃心跳）
                LLMResponse(
                    tool_calls=[
                        ToolCall("d_s3_1", "send_message", {"chat_id": "group:9500", "text": "歇完十几秒回来补一句"})
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "d_s3_2",
                            "close_session",
                            {"short_term_memo": "先挂在活跃期30s巡检", "next_mode": "active"},
                        )
                    ]
                ),
                # Session 4 (已在 ACTIVE): 主动选 next_mode='rest' 退出 ACTIVE
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "d_s4_1",
                            "close_session",
                            {"short_term_memo": "聊完了退出活跃期", "next_mode": "rest"},
                        )
                    ]
                ),
            ]
        )

        cfg = make_test_config(self._tmp_dir / 'ss_core')
        cfg.data_dir = self._tmp_dir
        cfg.rhythm.sleep_start_hour = 0
        cfg.rhythm.sleep_end_hour = 0
        llm = MockLLMClient(scripted_responses=scripted)
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        try:
            await transport.inject_message(
                chat_id="group:9500",
                chat_name="活跃连聊测试群",
                sender_id="40010",
                sender_name="阿乐",
                content="今晚聊个大的",
            )

            # 1. Session 1: 回复了 1 条消息，但选择 next_mode='rest' -> 依然保持 RESTING！
            out1 = await app.trigger_manual_wake()
            self.assertEqual(out1.messages_sent, 1)
            self.assertEqual(app.state.psyche.rhythm.state, RhythmState.RESTING)

            # 2. Session 2: 主动 enter_active=True 切入 ACTIVE -> 突破非活跃 2 条限制，顺利连发 7 条！
            out2 = await app.trigger_manual_wake()
            self.assertEqual(out2.messages_sent, 7)
            self.assertEqual(app.state.psyche.rhythm.state, RhythmState.ACTIVE)

            # 结束时选了 active_soon -> 下次唤醒延迟应落在“休息十几秒”（12~18s）内，不被疲劳拉伸
            brief_delay = app.state.compute_next_tick_delay()
            self.assertGreaterEqual(brief_delay, cfg.rhythm.active_brief_rest_min_sec)
            self.assertLessEqual(brief_delay, cfg.rhythm.active_brief_rest_max_sec)

            # 3. Session 3: 选 next_mode='active' -> 保持 ACTIVE，且常规心跳间隔约 30s（28~32s）
            out3 = await app.trigger_manual_wake()
            self.assertEqual(out3.messages_sent, 1)
            self.assertEqual(app.state.psyche.rhythm.state, RhythmState.ACTIVE)
            active_delay = app.state.compute_next_tick_delay()
            self.assertGreaterEqual(active_delay, cfg.rhythm.active_tick_min_sec)
            self.assertLessEqual(active_delay, cfg.rhythm.active_tick_max_sec)

            # 4. Session 4: 主动选 next_mode='rest' -> 退出 ACTIVE 回到 RESTING
            await app.trigger_manual_wake()
            self.assertEqual(app.state.psyche.rhythm.state, RhythmState.RESTING)
        finally:
            await app.stop()

    async def test_p1_1_plan_due_sleep_guard_and_backoff(self) -> None:
        tmp = self._tmp_dir / "p1_1"
        cfg = make_test_config(tmp)
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(tool_calls=[ToolCall("c1", "close_session", {"short_term_memo": "ok"})]),
                LLMResponse(tool_calls=[ToolCall("c2", "close_session", {"short_term_memo": "ok"})]),
                LLMResponse(tool_calls=[ToolCall("c3", "close_session", {"short_term_memo": "ok"})]),
            ]
        )
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            plan = app.db.add_plan("记得提醒群友喝水", due_at=time.time() - 10.0, chat_id="group:1")

            # 1. While sleeping, PLAN_DUE must NOT wake
            app.state.psyche.rhythm.state = RhythmState.SLEEPING
            import datetime
            cur_h = datetime.datetime.now().hour
            cfg.rhythm.sleep_start_hour = cur_h
            cfg.rhythm.sleep_end_hour = (cur_h + 2) % 24
            res_sleep = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNone(res_sleep)

            # 2. Awake: 1st reminder wakes
            cfg.rhythm.sleep_start_hour = 0
            cfg.rhythm.sleep_end_hour = 0
            app.state.psyche.rhythm.state = RhythmState.RESTING
            res1 = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNotNone(res1)
            self.assertEqual(app.scheduler._plan_reminded[plan.id][1], 1)

            # Immediately after: suppressed by 30m backoff
            res1_dup = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNone(res1_dup)

            # Simulate 31m elapsed -> 2nd reminder wakes
            app.scheduler._plan_reminded[plan.id] = (time.time() - 1860.0, 1)
            res2 = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNotNone(res2)
            self.assertEqual(app.scheduler._plan_reminded[plan.id][1], 2)

            # Simulate 1h elapsed (< 2h backoff) -> suppressed
            app.scheduler._plan_reminded[plan.id] = (time.time() - 3600.0, 2)
            res2_dup = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNone(res2_dup)

            # Simulate 2h+1m elapsed -> 3rd reminder wakes
            app.scheduler._plan_reminded[plan.id] = (time.time() - 7260.0, 2)
            res3 = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNotNone(res3)
            self.assertEqual(app.scheduler._plan_reminded[plan.id][1], 3)

            # After 3 reminders: never wakes again, and expires after 6h
            app.scheduler._plan_reminded[plan.id] = (time.time() - 22000.0, 3)
            res4 = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNone(res4)
            self.assertEqual(app.db.list_pending_plans(), [])
        finally:
            await app.stop()

    async def test_p2_high_value_fixes(self) -> None:
        tmp = self._tmp_dir / "p2"
        cfg = make_test_config(tmp)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            # 1. proactive.py skips groups with 0 messages
            app.db.upsert_chat("group:empty", "group", "空群")
            ev_pro = app.state.evaluate_proactive()
            self.assertEqual([c.chat_id for c in ev_pro.candidates], [])

            # 2. short_term.py renders PROACTIVE_TOPIC in Chinese
            now = time.time()
            lw = LastWakeRecord(
                session_id="s_pro",
                wake_reason=WakeReason.PROACTIVE_TOPIC.value,
                close_reason="cancelled",
                steps=1,
                messages_sent=0,
                started_at=now - 10,
                ended_at=now - 5,
            )
            sec = app.state.short_term.format_wake_section(last_wake=lw, now=now)
            self.assertIn("主动挑起话题", sec)
            self.assertIn("中断取消收尾", sec)

            # 3. context.py heartbeat_desc distinguishes sleeping vs resting vs active
            app.state.psyche.rhythm.state = RhythmState.SLEEPING
            obs_sleep = app.context_builder.build_wake_observation(
                WakeSignal(reason=WakeReason.HEARTBEAT)
            )
            self.assertIn("深夜休眠期", obs_sleep)
            self.assertNotIn("活跃期巡检", obs_sleep)

            # 4. session.py handles CancelledError cleanly & skips background consolidation
            class _SlowLLM(MockLLMClient):
                async def chat(self, *args: Any, **kwargs: Any) -> LLMResponse:
                    await asyncio.sleep(5.0)
                    return LLMResponse(content="never")

            closed_events: list[SessionClosedEvent] = []

            async def _on_closed(ev: SessionClosedEvent) -> None:
                closed_events.append(ev)

            app.bus.on_session_closed(_on_closed)
            app.session_runner._llm = _SlowLLM()
            task = asyncio.create_task(
                app.session_runner.run(WakeSignal(reason=WakeReason.HEARTBEAT))
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0.05)
            self.assertEqual(closed_events, [])
            saved_lw = app.db.load_last_wake()
            self.assertIsNotNone(saved_lw)
            assert saved_lw is not None
            self.assertEqual(saved_lw.close_reason, "cancelled")

            # 5. openai_client.py downgrades non-dict JSON arguments (e.g. JSON list) to {}
            client = OpenAICompatibleLLMClient(cfg.llm)

            class _FakeResp:
                def raise_for_status(self) -> None:
                    pass

                def json(self) -> dict[str, Any]:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "tc1",
                                            "function": {"name": "open_chat", "arguments": "[1, 2, 3]"},
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }

            class _FakeHttpClient:
                async def post(self, *args: Any, **kwargs: Any) -> _FakeResp:
                    return _FakeResp()

                async def aclose(self) -> None:
                    pass

            client._client = _FakeHttpClient()
            llm_resp = await client.chat([{"role": "user", "content": "hi"}])
            self.assertEqual(llm_resp.tool_calls[0].arguments, {})
            await client.close()
        finally:
            await app.stop()

if __name__ == "__main__":
    unittest.main()
