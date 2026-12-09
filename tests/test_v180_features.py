"""KatBot v1.8.0 专项端到端测试：
1. 滚动 Compact 定长 4 消息循环（O(N) 线性不膨胀、静态前缀 KV Cache 稳定性、3 层防失忆兜底 + 动作账本）；
2. 模型自主按需单步 Thinking（Step 1 永关、think_next=true 单步开并自动复位、memory/skim 默认关思考、多厂商 payload 映射）；
3. 小时池抗锯齿滞回充电锁（5% 进充电 -> 70% 出关、阻断普通@/心跳但放行开发者私聊&群@、日/月末上级余量防锁死、投喂/调试台解锁）；
4. 拟人化 RESTING ⇄ ACTIVE 水群周期循环（充沛+热聊/周期自动触发 ACTIVE_CYCLE、冷场心跳退出、单次活跃预算上限）；
5. 细粒度 Token 归因与思考统计（token_usage 新列 + get_token_analytics + WebUI /api/analytics）。
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from katbot.app import KatBotApp
from katbot.config import (
    BotIdentityConfig,
    KatBotConfig,
    LLMConfig,
    LLMRouteConfig,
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

    async def test_1_rolling_compact_fixed_window_and_dynamic_thinking_toggle(self) -> None:
        """验证滚动 Compact 固定 4 消息窗口（不线性累积）、memo 硬截断、动作账本、以及 Step1 永关 + think_next 单步开关复位。"""
        cfg = _make_v180_config(self._tmp_dir / "t1", self._repo_root)
        cfg.session.rolling_compact_enabled = True
        cfg.session.compact_max_chars = 160
        cfg.session.dynamic_thinking_enabled = True

        long_memo = "我在摸鱼群看到大家讨论周末去吃火锅还是烤肉，小明说七点集合，小红刚才艾特了我。" * 6
        llm = MockLLMClient(
            scripted_responses=[
                # Step 1 (enable_thinking 必须为 False): 打开群聊并请求下步开启 thinking
                LLMResponse(
                    content="先点开摸鱼群看看",
                    tool_calls=[
                        ToolCall(
                            "c1",
                            "read_chat",
                            {
                                "action": "open",
                                "chat_id": "group:1001",
                                "memo": long_memo,
                                "think_next": True,
                            },
                        )
                    ],
                    usage={"prompt_tokens": 1600, "cached_tokens": 0, "completion_tokens": 80, "reasoning_tokens": 0},
                ),
                # Step 2 (enable_thinking 必须为 True): 发送消息，不设 think_next -> 下步自动复位为 False
                LLMResponse(
                    content="",  # 测试空 content 时也能通过 memo 兜底
                    reasoning_content="仔细分辨语境，小红确实在问我去不去",
                    tool_calls=[
                        ToolCall(
                            "c2",
                            "send_message",
                            {
                                "chat_id": "group:1001",
                                "text": "七点火锅挺香的，去凑个热闹",
                                "memo": "已回复小红说七点去吃火锅，准备收尾",
                            },
                        )
                    ],
                    usage={"prompt_tokens": 2100, "cached_tokens": 1500, "completion_tokens": 260, "reasoning_tokens": 180},
                ),
                # Step 3 (enable_thinking 必须已自动复位为 False): 查看笔记板（空 memo & 空 content -> 延续上轮不失忆）
                LLMResponse(
                    content="",
                    tool_calls=[ToolCall("c3", "memory", {"action": "list"})],
                    usage={"prompt_tokens": 2050, "cached_tokens": 1500, "completion_tokens": 60, "reasoning_tokens": 0},
                ),
                # Step 4 (enable_thinking 仍为 False): 正常收尾
                LLMResponse(
                    content="收尾休息",
                    tool_calls=[
                        ToolCall(
                            "c4",
                            "close_session",
                            {"short_term_memo": "回复了小红火锅邀约", "session_vibe": "good", "next_mode": "rest"},
                        )
                    ],
                    usage={"prompt_tokens": 2020, "cached_tokens": 1500, "completion_tokens": 70, "reasoning_tokens": 0},
                ),
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            app.db.append_message(
                Message(chat_id="group:1001", chat_type="group", sender_id="u2", sender_name="小红", content="@Kat 七点吃火锅去不去", is_at_bot=True),
                chat_name="摸鱼群",
            )
            outcome = await app.trigger_manual_wake(
                reason=WakeReason.AT_BOT,
                summary="小红 在 摸鱼群 @ 了你",
                chat_id="group:1001",
            )
            self.assertEqual(outcome.close_reason, "model_closed")
            self.assertEqual(outcome.steps, 4)

            main_calls = [c for c in llm.call_history if c["role"] == "main"]
            self.assertEqual(len(main_calls), 4)

            # 1. 验证 Thinking 开关序列：[False, True, False, False]
            self.assertEqual(
                [c["enable_thinking"] for c in main_calls],
                [False, True, False, False],
            )
            self.assertEqual(
                [c["usage_meta"]["thinking_requested"] for c in main_calls],
                [False, True, False, False],
            )

            # 2. 验证固定窗口长度：Step 1 = 2 条消息，Step 2/3/4 全部严格固定为 4 条消息（绝不平方膨胀）
            self.assertEqual(len(main_calls[0]["messages"]), 2)
            for k in (1, 2, 3):
                msgs = main_calls[k]["messages"]
                self.assertEqual(len(msgs), 4)
                # 静态前缀 msg[0] & msg[1] 与 Step 1 字节完全一致（最大化 KV Cache 命中）
                self.assertEqual(msgs[0], main_calls[0]["messages"][0])
                self.assertEqual(msgs[1], main_calls[0]["messages"][1])
                self.assertEqual(msgs[2]["role"], "assistant")
                self.assertEqual(msgs[3]["role"], "tool")

            # 3. 验证 memo 硬截断（<= 160 字）与动作账本
            step2_compact = main_calls[1]["messages"][2]["content"]
            self.assertIn("【滚动工作记忆】", step2_compact)
            self.assertIn("【近期动作账本】", step2_compact)
            self.assertIn("S1: read_chat(", step2_compact)
            memo_line = step2_compact.split("【滚动工作记忆】\n", 1)[1].split("\n\n【近期动作账本】", 1)[0]
            self.assertLessEqual(len(memo_line), 160)

            # 4. 验证 Step 3 空 memo & 空 content 时，Step 4 仍延续了 Step 2 的滚动记忆（不失忆）
            step4_compact = main_calls[3]["messages"][2]["content"]
            self.assertIn("已回复小红说七点去吃火锅", step4_compact)
            self.assertIn("S2: send_message(", step4_compact)
            self.assertIn("S3: memory(", step4_compact)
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

    async def test_3_hysteresis_recharge_lock_5_to_70_and_upper_pool_antideadlock(self) -> None:
        """验证小时池 5% 进充电 -> 70% 出关滞回锁、阻断普通唤醒但放行开发者私聊&群@、以及日末上级余量防锁死。"""
        cfg = _make_v180_config(self._tmp_dir / "t3", self._repo_root)
        cfg.rhythm.sleep_start_hour = 0
        cfg.rhythm.sleep_end_hour = 0
        cfg.energy.hourly_effective_budget = 100_000
        cfg.energy.daily_effective_budget = 500_000
        cfg.energy.weekly_effective_budget = 2_500_000
        cfg.energy.monthly_effective_budget = 9_000_000
        cfg.energy.recharge_enter_pct = 5.0
        cfg.energy.recharge_exit_pct = 70.0

        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            t0 = time.time()
            # 1. 打掉 96% 小时电量（剩 4% <= 5%）-> 触发滞回充电锁
            app.state.psyche.record_llm_usage(
                role="main", model="mock", prompt_tokens=96_000, completion_tokens=0, now=t0
            )
            e_low = app.state.psyche.energy_engine.evaluate(t0)
            self.assertTrue(e_low.recharging)
            self.assertEqual(e_low.at_energy_multiplier, 0.0)
            self.assertFalse(e_low.allow_active)

            # 2. 投喂 +40,000 -> 小时池升至 44%（仍 < 70% 出关线）-> 保持充电锁！彻底杜绝半死不活冒头
            app.state.console.feed_tokens(40_000, note="补一半", source="cli", now=t0 + 10)
            e_mid = app.state.psyche.energy_engine.evaluate(t0 + 10)
            self.assertGreater(e_mid.hour_energy_pct, 40.0)
            self.assertLess(e_mid.hour_energy_pct, 70.0)
            self.assertTrue(e_mid.recharging)
            self.assertEqual(e_mid.at_energy_multiplier, 0.0)

            # 充电锁期间：特别关注对象与普通用户群@被暂缓，开发者私聊与群@照常豁免！
            await transport.inject_message(
                chat_id="group:300", chat_name="测试群", sender_id="88888", sender_name="特别关注", content="@Kat 在吗", is_at_bot=True
            )
            await transport.inject_message(
                chat_id="group:300", chat_name="测试群", sender_id="u_norm", sender_name="路人", content="@Kat 出来", is_at_bot=True
            )
            self.assertEqual(app.bus.drain_wakes(), [])

            await transport.inject_message(
                chat_id="group:300", chat_name="测试群", sender_id="10000", sender_name="开发者", content="@Kat 紧急测试", is_at_bot=True
            )
            wakes = app.bus.drain_wakes()
            self.assertEqual(len(wakes), 1)
            self.assertEqual(wakes[0].reason, WakeReason.ADMIN_MESSAGE)

            # 3. 继续投喂 +30,000 -> 小时池升至 74% (>= 70%) -> 自动解锁满血出关！
            app.state.console.feed_tokens(30_000, note="充满出关", source="cli", now=t0 + 20)
            e_hi = app.state.psyche.energy_engine.evaluate(t0 + 20)
            self.assertGreaterEqual(e_hi.hour_energy_pct, 70.0)
            self.assertFalse(e_hi.recharging)
            self.assertTrue(e_hi.allow_active)

            # 4. 日末/月末防锁死校验：若日池本身仅剩 50,000 (小时上限的 50%)，出关线自动降至 45%（50%*90%），绝不卡死
            app.state.console.adjust_energy(
                mode="set", hour_val=4_000, day_val=50_000, week_val=50_000, month_val=50_000, recharging=True, now=t0 + 30
            )
            e_eod_locked = app.state.psyche.energy_engine.evaluate(t0 + 30)
            self.assertTrue(e_eod_locked.recharging)
            self.assertAlmostEqual(e_eod_locked.recharge_effective_exit_pct, 45.0, places=1)

            app.state.console.adjust_energy(
                mode="set", hour_val=46_000, day_val=50_000, week_val=50_000, month_val=50_000, now=t0 + 40
            )
            e_eod_unlocked = app.state.psyche.energy_engine.evaluate(t0 + 40)
            self.assertFalse(e_eod_unlocked.recharging)
        finally:
            await app.stop()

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
