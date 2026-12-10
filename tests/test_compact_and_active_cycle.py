"""Session history, thinking, active-cycle budgets, and usage analytics regressions."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from katbot.app import KatBotApp
from katbot.config import (
    BotIdentityConfig,
    KatBotConfig,
    LLMConfig,
    PromptsConfig,
    TransportConfig,
    WebUIConfig,
)
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.llm.openai_client import OpenAICompatibleLLMClient
from katbot.state.psyche import RhythmState
from katbot.store.models import Message, WakeReason, WakeSignal
from katbot.transport.mock import MockTransport
from katbot.webui.server import WebUIServer


def _make_v180_config(tmp_dir: Path, repo_root: Path) -> KatBotConfig:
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


class V180FeaturesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parents[1]
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="katbot_v180_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    async def test_short_history_keeps_evidence_through_no_tool_retry(self) -> None:
        cfg = _make_v180_config(self._tmp_dir / "short", self._repo_root)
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
                            "action": "open", "chat_id": "group:1001", "think_next": False,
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
                cfg = _make_v180_config(self._tmp_dir / f"threshold_{enabled}", self._repo_root)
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

    async def test_2_openai_client_thinking_modes_and_subagent_defaults(self) -> None:
        """验证多厂商 Thinking 映射（Qwen3/OpenAI/none）与 memory/skim 子模型默认关闭 Thinking。"""
        self.assertEqual(OpenAICompatibleLLMClient._resolve_thinking_mode("qwen3.8-flash", "auto"), "qwen")
        self.assertEqual(OpenAICompatibleLLMClient._resolve_thinking_mode("o3-mini", "auto"), "openai")
        self.assertEqual(OpenAICompatibleLLMClient._resolve_thinking_mode("gpt-4o-mini", "auto"), "none")
        self.assertEqual(OpenAICompatibleLLMClient._resolve_thinking_mode("custom-m", "qwen"), "qwen")

        # memory / skim 默认关闭深度思考（route_default=None 且 call_override=None -> False）
        self.assertIs(OpenAICompatibleLLMClient._resolve_thinking_flag("memory", None, None), False)
        self.assertIs(OpenAICompatibleLLMClient._resolve_thinking_flag("skim", None, None), False)
        self.assertIs(OpenAICompatibleLLMClient._resolve_thinking_flag("main", False, None), False)
        self.assertIs(OpenAICompatibleLLMClient._resolve_thinking_flag("main", True, None), True)
        # 显式路由覆盖可强制开启/关闭
        self.assertIs(OpenAICompatibleLLMClient._resolve_thinking_flag("memory", None, True), True)

        # 验证 resolve_embedding 不受 LLMRouteConfig thinking 字段影响
        from katbot.config import EmbeddingRouteConfig

        llm_cfg = LLMConfig(
            embedding=EmbeddingRouteConfig(enabled=True, model="BAAI/bge-m3", api_base="https://api.example/v1")
        )
        emb = llm_cfg.resolve_embedding()
        self.assertIsNotNone(emb)
        self.assertEqual(emb.model, "BAAI/bge-m3")

    async def test_4_human_active_cycle_hot_group_idle_exit_and_budget_cap(self) -> None:
        """验证拟人 RESTING ⇄ ACTIVE 周期：精力充沛+热聊自动触发 ACTIVE_CYCLE、冷场心跳退回 RESTING、活跃单轮预算封顶。"""
        cfg = _make_v180_config(self._tmp_dir / "t4", self._repo_root)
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

    async def test_5_token_analytics_and_webui_endpoint(self) -> None:
        """验证细粒度 Token 归因统计（Thinking 开启率、按角色/唤醒原因拆分、最近唤醒账单）与 WebUI /api/analytics。"""
        cfg = _make_v180_config(self._tmp_dir / "t5", self._repo_root)
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        webui = WebUIServer(app)
        try:
            now = time.time()
            # 写入 1 轮 3 步 @Bot 唤醒（Step1 关思考, Step2 开思考, Step3 关思考）+ 1 次后台 memory 调用
            app.state.psyche.record_llm_usage(
                role="main", model="qwen3.8-flash", prompt_tokens=1600, cached_tokens=0, completion_tokens=60, reasoning_tokens=0,
                meta={"session_id": "sess_a", "wake_reason": "at_bot", "step_index": 1, "thinking_enabled": False, "thinking_requested": False, "compact_chars": 0},
                now=now - 30,
            )
            app.state.psyche.record_llm_usage(
                role="main", model="qwen3.8-flash", prompt_tokens=2000, cached_tokens=1500, completion_tokens=300, reasoning_tokens=200,
                meta={"session_id": "sess_a", "wake_reason": "at_bot", "step_index": 2, "thinking_enabled": True, "thinking_requested": True, "compact_chars": 120},
                now=now - 20,
            )
            app.state.psyche.record_llm_usage(
                role="main", model="qwen3.8-flash", prompt_tokens=1950, cached_tokens=1500, completion_tokens=50, reasoning_tokens=0,
                meta={"session_id": "sess_a", "wake_reason": "at_bot", "step_index": 3, "thinking_enabled": False, "thinking_requested": False, "compact_chars": 95},
                now=now - 10,
            )
            app.state.psyche.record_llm_usage(
                role="memory", model="qwen3.8-flash", prompt_tokens=900, cached_tokens=0, completion_tokens=120, reasoning_tokens=0,
                meta={"session_id": "sess_a", "wake_reason": "", "step_index": 0, "thinking_enabled": False, "thinking_requested": False, "compact_chars": 0},
                now=now - 5,
            )

            data = webui._build_analytics(hours=24, limit=10)
            self.assertEqual(data["totals"]["calls"], 4)
            self.assertEqual(data["totals"]["sessions"], 1)
            # Step 2+ 共 2 步，其中 1 步开启思考 -> 50.0%
            self.assertEqual(data["thinking"]["eligible_steps"], 2)
            self.assertEqual(data["thinking"]["requested_steps"], 1)
            self.assertAlmostEqual(data["thinking"]["request_rate"], 0.5, places=3)
            self.assertGreater(data["thinking"]["on_avg_eff"], data["thinking"]["off_avg_eff"])

            role_buckets = {r["bucket"] for r in data["by_role"]}
            self.assertEqual(role_buckets, {"main_fast", "main_think", "memory"})

            wake_reasons = {w["wake_reason"] for w in data["by_wake_reason"]}
            self.assertIn("at_bot", wake_reasons)

            sess = data["recent_sessions"][0]
            self.assertEqual(sess["session_id"], "sess_a")
            self.assertEqual(sess["main_steps"], 3)
            self.assertEqual(sess["thinking_steps"], 1)
            self.assertEqual(sess["sub_calls"], 1)
            self.assertGreater(sess["avg_compact_chars"], 90.0)
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
