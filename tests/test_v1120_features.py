"""KatBot v1.12.0 统一 SessionPolicy、单/批发信配额同口径、ACTIVE 默认保留与控制台触发测试。"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

from katbot import __version__
from katbot.app import KatBotApp
from katbot.config import KatBotConfig
from katbot.llm.base import BaseLLMClient, LLMResponse, ToolCall
from katbot.runtime.policy import resolve_session_policy
from katbot.state.psyche import RhythmState
from katbot.store.models import WakeReason, WakeSignal
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport


def _make_v1120_config(tmp_dir: Path, repo_root: Path) -> KatBotConfig:
    cfg = KatBotConfig()
    cfg.data_dir = tmp_dir
    cfg.prompts.base_dir = repo_root / "prompts"
    cfg.prompts.pack = "Basic"
    cfg.skills_dir = repo_root / "skills"
    cfg.configs_dir = tmp_dir / "configs"
    cfg.bot.self_id = "999999"
    cfg.bot.name = "测试猫猫"
    cfg.bot.admin_ids = ["10001"]
    cfg.transport.send_interval_min_sec = 0.0
    cfg.transport.send_interval_max_sec = 0.0
    cfg.rhythm.sleep_start_hour = 3
    cfg.rhythm.sleep_end_hour = 3
    cfg.memory.enable_background_consolidation = False
    return cfg


class _ScriptedLLM(BaseLLMClient):
    def __init__(self, steps: list[LLMResponse]) -> None:
        super().__init__()
        self._steps = list(steps)
        self.calls = 0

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
        idx = min(self.calls, len(self._steps) - 1)
        self.calls += 1
        return self._steps[idx]


class TestV1120SessionPolicy(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="katbot_v1120_"))
        self._repo_root = Path(__file__).resolve().parent.parent

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    async def test_1_version_and_unified_policy_matrix_all_wake_reasons(self) -> None:
        """验证版本号为 1.13.0，且全部 8 种 WakeReason 在 RESTING/ACTIVE 下都共享统一能力与视野。"""
        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (1, 13, 0))
        cfg = _make_v1120_config(self._tmp_dir / "t1", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=_ScriptedLLM([LLMResponse()]), capabilities=[])
        try:
            # RESTING 下的全部 8 种唤醒（v1.13.0 默认单群 4 / 跨群 6，鼓励连发短句）
            app.rhythm.state = RhythmState.RESTING
            psyche_rest = app.state.evaluate_psyche()
            for reason in WakeReason:
                sig = WakeSignal(
                    reason=reason,
                    priority=20,
                    chat_id="private:8001" if reason == WakeReason.SPECIAL_PRIVATE else "group:1001",
                )
                pol = resolve_session_policy(signal=sig, psyche=psyche_rest, cfg=cfg)
                self.assertEqual(pol.mode, "resting")
                self.assertEqual(pol.default_next_mode, "rest")
                self.assertEqual(pol.preview_max_chats, 3)
                self.assertEqual(pol.preview_msgs_per_chat, 10)
                self.assertEqual(pol.preview_chars_per_chat, 900)
                self.assertIn("多群批读/跨群错峰回复/混排贴表情或戳一戳及退场 notes 维护中期记忆池", pol.wake_reason_text)
                self.assertIn("2-3 条短句", pol.wake_reason_text)
                self.assertEqual(pol.per_chat_max_messages, 4)
                self.assertEqual(pol.total_max_messages, 6)

            # 私聊 AT_BOT 也拿到 per_chat=4, total=6
            pol_dm = resolve_session_policy(
                signal=WakeSignal(
                    reason=WakeReason.AT_BOT,
                    priority=50,
                    chat_id="private:8002",
                    meta={"is_private_dm": True},
                ),
                psyche=psyche_rest,
                cfg=cfg,
            )
            self.assertTrue(pol_dm.is_private_wake)
            self.assertEqual(pol_dm.per_chat_max_messages, 4)
            self.assertEqual(pol_dm.total_max_messages, 6)

            # ACTIVE 下的全部 8 种唤醒：默认退场维持 active，默认配额 10，保留 ACTIVE_CYCLE 原有描述并带连发短句引导
            app.rhythm.enter_active()
            psyche_act = app.state.evaluate_psyche()
            for reason in WakeReason:
                sig = WakeSignal(reason=reason, priority=20, chat_id="group:1001")
                pol = resolve_session_policy(signal=sig, psyche=psyche_act, cfg=cfg)
                self.assertEqual(pol.mode, "active")
                self.assertTrue(pol.is_active)
                self.assertEqual(pol.default_next_mode, "active")
                self.assertEqual(pol.total_max_messages, 10)
                self.assertIn("多群批读/跨群错峰回复/混排贴表情或戳一戳及退场 notes 维护中期记忆池", pol.wake_reason_text)
                if reason == WakeReason.ACTIVE_CYCLE:
                    self.assertIn("自然上线刷刷群水一会儿", pol.wake_reason_text)
        finally:
            await app.stop()

    async def test_2_single_and_batch_send_share_exact_per_chat_and_total_caps(self) -> None:
        """验证单发 send_message 与批量 send_message(messages=[...]) 在 RESTING 下共用 (per_chat, total) 口径。"""
        cfg = _make_v1120_config(self._tmp_dir / "t2", self._repo_root)
        cfg.session.max_messages_sent = 2
        cfg.session.rest_batch_max_messages = 4
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=_ScriptedLLM([LLMResponse()]), capabilities=[])
        try:
            for gid in ("2001", "2002", "2003"):
                await transport.inject_message(
                    chat_id=f"group:{gid}",
                    chat_name=f"测试群{gid}",
                    sender_id="u1",
                    sender_name="甲",
                    content="大家好",
                )

            sig = WakeSignal(reason=WakeReason.HEARTBEAT, priority=10)
            policy = app.state.resolve_policy(sig)
            self.assertEqual((policy.per_chat_max_messages, policy.total_max_messages), (2, 4))

            ctx = ToolExecutionContext(session_id="s_caps", policy=policy)
            # 先对 2001 单发 2 条 -> 均成功
            r1 = await app.broker.execute("send_message", {"chat_id": "group:2001", "text": "群1第一条"}, ctx)
            r2 = await app.broker.execute("send_message", {"chat_id": "group:2001", "text": "群1第二条"}, ctx)
            self.assertIn("已发送", r1)
            self.assertIn("已发送", r2)
            # 对 2001 发第 3 条 -> 触发单群配额 2
            r3 = await app.broker.execute("send_message", {"chat_id": "group:2001", "text": "群1第三条"}, ctx)
            self.assertIn("单群配额", r3)
            self.assertEqual(ctx.messages_sent_count, 2)

            # 跨群再对 2002 和 2003 各单发 1 条 -> 总数 4，均应成功（旧版单发 2 条就锁死！）
            r4 = await app.broker.execute("send_message", {"chat_id": "group:2002", "text": "群2第一条"}, ctx)
            r5 = await app.broker.execute("send_message", {"chat_id": "group:2003", "text": "群3第一条"}, ctx)
            self.assertIn("已发送", r4)
            self.assertIn("已发送", r5)
            self.assertEqual(ctx.messages_sent_count, 4)

            # 再发第 5 条到 2003 -> 触发跨群总配额 4
            r6 = await app.broker.execute("send_message", {"chat_id": "group:2003", "text": "群3第二条"}, ctx)
            self.assertIn("总消息配额", r6)
            self.assertEqual(ctx.messages_sent_count, 4)
        finally:
            await app.stop()

    async def test_3_private_dm_resting_allows_3_messages_in_same_chat(self) -> None:
        """验证 RESTING 下即使群单群配额调低为 2，私聊唤醒仍至少允许同私聊连发 3 条。"""
        cfg = _make_v1120_config(self._tmp_dir / "t3", self._repo_root)
        cfg.session.max_messages_sent = 2
        cfg.session.rest_batch_max_messages = 4
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=_ScriptedLLM([LLMResponse()]), capabilities=[])
        try:
            await transport.inject_message(
                chat_id="private:7001",
                chat_name="老友",
                sender_id="7001",
                sender_name="老友",
                content="在不在聊两句",
            )
            sig = WakeSignal(
                reason=WakeReason.AT_BOT,
                priority=50,
                chat_id="private:7001",
                meta={"is_private_dm": True, "sender_id": "7001"},
            )
            policy = app.state.resolve_policy(sig)
            self.assertEqual(policy.per_chat_max_messages, 3)

            ctx = ToolExecutionContext(session_id="s_dm", policy=policy)
            for idx in range(1, 4):
                res = await app.broker.execute(
                    "send_message", {"chat_id": "private:7001", "text": f"私聊回复第{idx}条"}, ctx
                )
                self.assertIn("已发送", res)
            self.assertEqual(ctx.messages_sent_count, 3)
            res4 = await app.broker.execute(
                "send_message", {"chat_id": "private:7001", "text": "第4条应被挡"}, ctx
            )
            self.assertIn("配额", res4)
        finally:
            await app.stop()

    async def test_4_active_omitted_next_mode_retains_active_while_explicit_or_forced_exits(self) -> None:
        """验证 ACTIVE 下正常收尾省略 next_mode 默认维持 ACTIVE，显式 rest 或超步/超限强退仍安全回 RESTING。"""
        cfg = _make_v1120_config(self._tmp_dir / "t4", self._repo_root)
        transport = MockTransport()

        # Round 1: ACTIVE 中 send_message(..., and_close=True) 且不传 next_mode -> 应维持 ACTIVE
        llm = _ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "m1",
                            "send_message",
                            {"chat_id": "group:3001", "text": "哈哈在的", "and_close": True},
                        )
                    ]
                ),
                # Round 2: ACTIVE 中 close_session() 且不传 next_mode -> 仍维持 ACTIVE
                LLMResponse(tool_calls=[ToolCall("c2", "close_session", {})]),
                # Round 3: ACTIVE 中显式 close_session(next_mode="rest") -> 回到 RESTING
                LLMResponse(tool_calls=[ToolCall("c3", "close_session", {"next_mode": "rest"})]),
            ]
        )
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            await transport.inject_message(
                chat_id="group:3001",
                chat_name="水群",
                sender_id="u1",
                sender_name="阿猫",
                content="有人吗",
            )
            app.rhythm.enter_active()
            self.assertEqual(app.rhythm.state, RhythmState.ACTIVE)

            out1 = await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.ACTIVE_CYCLE, priority=20)
            )
            self.assertEqual(out1.close_reason, "model_closed")
            self.assertEqual(app.rhythm.state, RhythmState.ACTIVE)

            out2 = await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.HEARTBEAT, priority=10)
            )
            self.assertEqual(out2.close_reason, "model_closed")
            self.assertEqual(app.rhythm.state, RhythmState.ACTIVE)

            out3 = await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.HEARTBEAT, priority=10)
            )
            self.assertEqual(out3.close_reason, "model_closed")
            self.assertEqual(app.rhythm.state, RhythmState.RESTING)

            # 强制退出（例如 active_budget_reached）必须解析为 rest 并由 on_session_finished 安全退回 RESTING
            app.rhythm.enter_active()
            now_ts = 1700000000.0
            _handoff, last_wake = app.state.finish_session(
                session_id="s_force",
                signal=WakeSignal(reason=WakeReason.ACTIVE_CYCLE, priority=20),
                started_at=now_ts - 10.0,
                ended_at=now_ts,
                steps=2,
                close_reason="active_budget_reached",
                focus_chat_id="group:3001",
                sent_messages=[],
                close_payload={},
                was_active=True,
            )
            self.assertEqual(last_wake.next_wake_hint, "rest")
            app.state.on_session_finished(sent_any=False, next_mode=last_wake.next_wake_hint)
            self.assertEqual(app.rhythm.state, RhythmState.RESTING)
        finally:
            await app.stop()

    async def test_5_console_rhythm_adjust_enters_active(self) -> None:
        """验证调试台 rhythm_adjust(target_state='active') 可立即切入 ACTIVE 并落盘审计事件。"""
        cfg = _make_v1120_config(self._tmp_dir / "t5", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=_ScriptedLLM([LLMResponse()]), capabilities=[])
        try:
            self.assertEqual(app.rhythm.state, RhythmState.RESTING)
            res = app.state.console.adjust_rhythm(
                target_state="active",
                notify_ai=True,
                console_message="开发者手动切到 ACTIVE，上线聊会儿！",
            )
            self.assertEqual(app.rhythm.state, RhythmState.ACTIVE)
            self.assertEqual(res["rhythm_state"], "active")
            self.assertEqual(res["event"]["action"], "rhythm_adjust")
            pending = app.state.console.list_pending_events()
            self.assertEqual(len(pending), 1)
            self.assertIn("ACTIVE", pending[0]["console_message"])
        finally:
            await app.stop()

    async def test_6_v1130_session_loop_drain_decoupled_from_msg_count_and_no_chatter_brake(self) -> None:
        """验证 v1.13.0：社交耗电按 Session+Loop 步数结算（1 句与连发 4 句完全同耗电），且移除 15m 防刷屏刹车。"""
        import time

        cfg = _make_v1120_config(self._tmp_dir / "t6", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=_ScriptedLLM([LLMResponse()]), capabilities=[])
        try:
            eng = app.state.psyche.energy_engine
            t0 = time.time()

            # 1. 同一步数（steps=1）发 1 条长话 vs 拆成 4 条短句连发 -> 耗电必须完全一致！
            eng.adjust_state(battery_pct=90.0, mode="percent", now=t0)
            r_1msg = eng.record_session_activity(
                sent_count=1, steps=1, active_duration_sec=5.0, session_effective_tokens=4000.0, was_active=False, now=t0
            )
            eng.adjust_state(battery_pct=90.0, mode="percent", now=t0)
            r_4msg = eng.record_session_activity(
                sent_count=4, steps=1, active_duration_sec=5.0, session_effective_tokens=4000.0, was_active=False, now=t0
            )
            self.assertAlmostEqual(r_1msg["social_drain"], r_4msg["social_drain"], places=4)
            self.assertAlmostEqual(r_1msg["battery_after"], r_4msg["battery_after"], places=4)

            # 2. 更多 Agent Loop 步数（steps=5 vs steps=1）显著消耗更多社交电量
            eng.adjust_state(battery_pct=90.0, mode="percent", now=t0)
            r_5steps = eng.record_session_activity(
                sent_count=1, steps=5, active_duration_sec=15.0, session_effective_tokens=4000.0, was_active=False, now=t0
            )
            self.assertGreater(r_5steps["social_drain"], r_1msg["social_drain"] * 2.0)

            # 3. 1 步纯潜水巡检（sent_count=0, steps=1, was_active=False）仍保持极轻耗电 (< 1.5 点)
            eng.adjust_state(battery_pct=90.0, mode="percent", now=t0)
            r_peek = eng.record_session_activity(
                sent_count=0, steps=1, active_duration_sec=2.0, session_effective_tokens=4000.0, was_active=False, now=t0
            )
            self.assertLess(r_peek["social_drain"], 1.5)
            self.assertTrue(r_peek["is_idle_peek"])

            # 4. 15 分钟内发 20 条也不触发防刷屏刹车，不截断配额
            eng.adjust_state(battery_pct=90.0, mode="percent", now=t0)
            eng.record_sent_messages([t0 - 100 + i * 3 for i in range(20)], now=t0)
            snap = eng.evaluate(t0)
            self.assertFalse(snap.chatter_throttled)
            self.assertEqual(snap.effective_max_messages, cfg.session.max_messages_sent)
            self.assertEqual(snap.effective_max_messages, 4)

            # 5. System Prompt 含积极插话与同话题连发短句引导，且严守 < 1250 字符红线
            sp = app.context_builder.build_system_prompt()
            self.assertLess(len(sp), 1250)
            self.assertIn("同群同话题连发", sp)
            self.assertIn("哪怕没人 @ 也鼓励自然插话", sp)
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
