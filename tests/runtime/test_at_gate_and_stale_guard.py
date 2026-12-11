"""专项回归测试：
1. @ / 私聊默认 70% 基准 + 熟络度微调（陌生 0.85x / 眼熟 1.00x / 熟络 1.15x）+ 95% 上限；
2. ROI 中性对话（mood_delta == 0）不再误伤 p_joy 与 F_roi；
3. @ 冷却按会话独立（跨群/跨私聊不误伤），且运行中 Session 仍正常接收 PendingNotice 旁路通知；
4. stale_check_threshold 默认 35（宽松兜底）、支持 0 关闭、带 reply_to 引用豁免；
5. PacedOutbox 默认关闭延迟期刷屏截断（0），开启时也不腰斩已开头的连发气泡、带 reply_platform_msg_id 豁免、base_seq 取入队实时 seq；
6. WebUI /api/config、/api/users 与页面表单完整暴露上述可调参数。
"""

from __future__ import annotations
from katbot.llm.base import LLMResponse, ToolCall
from katbot.state.psyche import RhythmState
from tests.helpers import AsyncTestCase, make_test_config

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
    RhythmConfig,
    TransportConfig,
    WebUIConfig,
)
from katbot.config_packs import apply_sanitized_payload_to_config, snapshot_config_dict
from katbot.llm.mock_llm import MockLLMClient
from katbot.store.models import Message, WakeReason
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport
from katbot.transport.outbox import OutboxItem
from katbot.webui.server import WebUIServer


def _make_cfg(tmp_dir: Path, repo_root: Path) -> KatBotConfig:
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
            at_wake_cooldown_sec=60.0,
        ),
        transport=TransportConfig(
            mode="mock",
            send_interval_min_sec=0.0,
            send_interval_max_sec=0.0,
            outbox_same_chat_min_sec=0.02,
            outbox_same_chat_max_sec=0.02,
            outbox_cross_chat_min_sec=0.01,
            outbox_cross_chat_max_sec=0.01,
        ),
        llm=LLMConfig(provider="mock"),
        webui=WebUIConfig(enabled=False),
    )


class AtGateAndStaleGuardTests(AsyncTestCase):

    async def test_1_at_gate_baseline_70_familiarity_and_neutral_roi(self) -> None:
        cfg = _make_cfg(self._tmp_dir / "t1", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            now = time.time()
            # 1. 默认配置与版本号校验
            self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (0, 16, 0))
            self.assertAlmostEqual(cfg.profiles.base_at_accept_prob, 0.70, places=3)
            self.assertAlmostEqual(cfg.profiles.max_at_accept_prob, 0.95, places=3)
            self.assertAlmostEqual(cfg.profiles.familiarity_stranger_mult, 0.85, places=3)
            self.assertAlmostEqual(cfg.profiles.familiarity_acquaintance_mult, 1.00, places=3)
            self.assertAlmostEqual(cfg.profiles.familiarity_close_mult, 1.15, places=3)
            self.assertEqual(cfg.session.stale_check_threshold, 35)
            self.assertEqual(cfg.transport.outbox_extreme_stale_msgs, 0)

            # 2. 陌生 / 眼熟 / 熟络 三档熟络度平滑梯度
            ev_stranger = app.state.evaluate_at_gate("30001", now=now)
            self.assertEqual(ev_stranger.familiarity, "陌生")
            self.assertAlmostEqual(ev_stranger.familiarity_mult, 0.85, places=3)
            self.assertAlmostEqual(ev_stranger.accept_prob, 0.70 * 0.85, places=3)

            app.state.people.update_impression("30001", familiarity="眼熟")
            ev_acq = app.state.evaluate_at_gate("30001", now=now)
            self.assertEqual(ev_acq.familiarity, "眼熟")
            self.assertAlmostEqual(ev_acq.familiarity_mult, 1.00, places=3)
            self.assertAlmostEqual(ev_acq.accept_prob, 0.70, places=3)

            app.state.people.update_impression("30001", familiarity="熟络")
            ev_close = app.state.evaluate_at_gate("30001", now=now)
            self.assertEqual(ev_close.familiarity, "熟络")
            self.assertAlmostEqual(ev_close.familiarity_mult, 1.15, places=3)
            self.assertAlmostEqual(ev_close.accept_prob, 0.70 * 1.15, places=3)

            # 3. ROI 中性对话（mood_delta == 0）连续多次不拉低 p_joy 与 roi_factor
            for _ in range(5):
                app.state.roi.record_outcome(
                    "user:30001", mood_delta=0.0, effective_tokens=16_000.0, now=now
                )
            roi_neutral = app.state.roi.evaluate("user:30001", now=now)
            self.assertAlmostEqual(roi_neutral.p_joy, 0.50, places=3)
            self.assertAlmostEqual(roi_neutral.at_roi_mult, 1.00, places=2)
        finally:
            await app.stop()

    async def test_2_per_chat_cooldown_and_active_session_notice(self) -> None:
        cfg = _make_cfg(self._tmp_dir / "t2", self._repo_root)
        cfg.profiles.base_at_accept_prob = 1.0
        cfg.profiles.max_at_accept_prob = 1.0
        cfg.profiles.familiarity_stranger_mult = 1.0
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            # 1. 群 A 被 @ 唤醒后，群 A 进入冷却，但群 B 与私聊不受群 A 冷却误伤
            await transport.inject_message(
                chat_id="group:A", chat_name="群A", sender_id="u1", sender_name="甲",
                content="@你 嗨", is_at_bot=True,
            )
            wakes_a1 = app.bus.drain_wakes()
            self.assertEqual(len(wakes_a1), 1)

            # 群 A 冷却期内再次被 @ -> 拦截
            await transport.inject_message(
                chat_id="group:A", chat_name="群A", sender_id="u2", sender_name="乙",
                content="@你 再喊一下", is_at_bot=True,
            )
            self.assertEqual(app.bus.drain_wakes(), [])

            # 群 B 不受群 A 冷却影响 -> 正常唤醒
            await transport.inject_message(
                chat_id="group:B", chat_name="群B", sender_id="u3", sender_name="丙",
                content="@你 群B找你", is_at_bot=True,
            )
            wakes_b = app.bus.drain_wakes()
            self.assertEqual(len(wakes_b), 1)
            self.assertEqual(wakes_b[0].chat_id, "group:B")

            # 2. Session 运行中，即使群 A 在冷却期内，新的 @ 仍应投递为 PendingNotice 而非被拦截
            app.scheduler._session_active = True
            try:
                await transport.inject_message(
                    chat_id="group:A", chat_name="群A", sender_id="u4", sender_name="丁",
                    content="@你 正在聊的时候补一句", is_at_bot=True,
                )
                notices = app.bus.peek_notices()
                self.assertEqual(len(notices), 1)
                self.assertIn("群A", notices[0])
            finally:
                app.scheduler._session_active = False
        finally:
            await app.stop()

    async def test_3_stale_check_zero_disable_and_reply_to_exempt(self) -> None:
        cfg = _make_cfg(self._tmp_dir / "t3", self._repo_root)
        cfg.session.stale_check_threshold = 2
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            m1 = app.db.append_message(
                Message(
                    chat_id="group:501", chat_type="group", sender_id="u1", sender_name="甲",
                    content="问个问题", platform_msg_id="p_100",
                ),
                chat_name="测试群",
            )
            ctx = ToolExecutionContext(session_id="s_stale_exempt")
            await app.broker.execute("read_chat", {"action": "open", "chat_id": "group:501"}, ctx)

            # 思考期间刷入 3 条新消息 (>= 2)
            for i in range(3):
                app.db.append_message(
                    Message(
                        chat_id="group:501", chat_type="group", sender_id="u2", sender_name="乙",
                        content=f"刷屏{i}", platform_msg_id=f"p_20{i}",
                    ),
                    chat_name="测试群",
                )

            # 1. 带 reply_to 精确引用豁免 stale check，直接发送成功
            ref_m1 = next(k for k, v in ctx.ref_handles.items() if v.get("kind") == "msg" and v.get("seq") == m1.seq)
            res_quoted = await app.broker.execute(
                "send_message",
                {"chat_id": "group:501", "text": "引用回复你不怕刷屏", "reply_to": ref_m1},
                ctx,
            )
            self.assertIn("已发送给", res_quoted)
            self.assertEqual(len(transport.sent_log), 1)

            # 2. stale_check_threshold = 0 时完全关闭过时检查（即使无引用也直接发）
            cfg.session.stale_check_threshold = 0
            for i in range(5):
                app.db.append_message(
                    Message(
                        chat_id="group:501", chat_type="group", sender_id="u2", sender_name="乙",
                        content=f"继续刷{i}", platform_msg_id=f"p_30{i}",
                    ),
                    chat_name="测试群",
                )
            res_disabled = await app.broker.execute(
                "send_message",
                {"chat_id": "group:501", "text": "关闭过时检查后直发"},
                ctx,
            )
            self.assertIn("已发送给", res_disabled)
            self.assertEqual(len(transport.sent_log), 2)
        finally:
            await app.stop()

    async def test_4_outbox_never_truncates_mid_burst_and_exempts_quoted(self) -> None:
        cfg = _make_cfg(self._tmp_dir / "t4", self._repo_root)
        cfg.transport.outbox_extreme_stale_msgs = 3
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            app.db.upsert_chat("group:A", "group", "群A")
            base_a = app.db.append_message(
                Message(
                    chat_id="group:A", chat_type="group", sender_id="u1", sender_name="甲",
                    content="开场", platform_msg_id="pm_1",
                ),
                chat_name="群A",
            ).seq

            # 1. 第 1 条无延迟立刻发出，第 2 条延迟 0.12s；期间突然刷屏 5 条 (>=3) -> 已开头的连发绝不被中途腰斩
            app.outbox.enqueue_batch(
                [
                    OutboxItem(
                        chat_id="group:A", chat_type="group", chat_name="群A",
                        text="气泡1", base_seq=base_a, delay_sec=0.0, session_id="sess1",
                    ),
                    OutboxItem(
                        chat_id="group:A", chat_type="group", chat_name="群A",
                        text="气泡2", base_seq=base_a, delay_sec=0.12, session_id="sess1",
                    ),
                ]
            )
            # 等极短时间让第 1 条先发出去，再灌入 5 条刷屏消息
            import asyncio
            await asyncio.sleep(0.03)
            for i in range(5):
                app.db.append_message(
                    Message(chat_id="group:A", chat_type="group", sender_id="u2", sender_name="乙", content=f"刷{i}"),
                    chat_name="群A",
                )
            self.assertTrue(await app.outbox.wait_idle(timeout=3.0))
            self.assertEqual([m["text"] for m in transport.sent_log], ["气泡1", "气泡2"])

            # 2. 带 reply_platform_msg_id 的首条气泡同样豁免 Outbox 刷屏取消
            base_a2 = app.db.get_latest_seq("group:A")
            app.outbox.enqueue_batch(
                [
                    OutboxItem(
                        chat_id="group:A", chat_type="group", chat_name="群A",
                        text="精确引用气泡", reply_platform_msg_id="pm_1",
                        base_seq=base_a2, delay_sec=0.08, session_id="sess2",
                    )
                ]
            )
            for i in range(5):
                app.db.append_message(
                    Message(chat_id="group:A", chat_type="group", sender_id="u2", sender_name="乙", content=f"再刷{i}"),
                    chat_name="群A",
                )
            self.assertTrue(await app.outbox.wait_idle(timeout=3.0))
            self.assertIn("精确引用气泡", [m["text"] for m in transport.sent_log])
        finally:
            await app.stop()

    async def test_5_webui_and_config_pack_roundtrip_new_fields(self) -> None:
        cfg = _make_cfg(self._tmp_dir / "t5", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        server = WebUIServer(app, host="127.0.0.1", port=0)
        try:
            # 1. config_packs 支持 stale_check_threshold=0、outbox_extreme_stale_msgs 与熟络度倍率热更新
            patch = {
                "profiles": {
                    "base_at_accept_prob": 0.72,
                    "max_at_accept_prob": 0.92,
                    "familiarity_stranger_mult": 0.80,
                    "familiarity_acquaintance_mult": 1.05,
                    "familiarity_close_mult": 1.20,
                },
                "session": {"stale_check_threshold": 0},
                "transport": {"outbox_extreme_stale_msgs": 25},
            }
            apply_sanitized_payload_to_config(cfg, patch)
            self.assertEqual(cfg.session.stale_check_threshold, 0)
            self.assertEqual(cfg.transport.outbox_extreme_stale_msgs, 25)
            self.assertAlmostEqual(cfg.profiles.base_at_accept_prob, 0.72, places=3)
            self.assertAlmostEqual(cfg.profiles.familiarity_stranger_mult, 0.80, places=3)
            self.assertAlmostEqual(cfg.profiles.familiarity_close_mult, 1.20, places=3)

            snap = snapshot_config_dict(cfg)
            self.assertEqual(snap["session"]["stale_check_threshold"], 0)
            self.assertEqual(snap["transport"]["outbox_extreme_stale_msgs"], 25)
            self.assertAlmostEqual(snap["profiles"]["familiarity_close_mult"], 1.20, places=3)

            # 2. WebUI /api/users 载荷与页面包含新字段
            app.state.observe_incoming_sender("40001", "熟人甲")
            app.state.people.update_impression("40001", familiarity="熟络")
            users_payload = server._build_users()
            self.assertIn("familiarity_close_mult", users_payload["gate_config"])
            u40001 = next(u for u in users_payload["users"] if u["user_id"] == "40001")
            self.assertAlmostEqual(u40001["at_gate"]["familiarity_mult"], 1.20, places=3)

            # 3. WebUI 配置状态视图包含 transport / profiles / session 新字段
            cfg_state = server._build_config_state()
            self.assertEqual(cfg_state["config"]["session"]["stale_check_threshold"], 0)
            self.assertEqual(cfg_state["config"]["transport"]["outbox_extreme_stale_msgs"], 25)
            self.assertAlmostEqual(cfg_state["config"]["profiles"]["familiarity_close_mult"], 1.20, places=3)

            html_path = self._repo_root / "katbot" / "webui" / "dashboard.html"
            html = html_path.read_text(encoding="utf-8")
            for needle in (
                "cfg-transport-form",
                "outbox_extreme_stale_msgs",
                "familiarity_stranger_mult",
                "familiarity_acquaintance_mult",
                "familiarity_close_mult",
                "stale_check_threshold",
            ):
                self.assertIn(needle, html)
        finally:
            await app.stop()



    async def test_at_bot_cooldown_sleep_guard_and_no_forced_active(self) -> None:
        """验证：普通 @ 不提前强制切 ACTIVE、冷却期内防连环 @、深夜休眠忽略普通 @ 且管理员豁免。"""
        llm = MockLLMClient(
            scripted_responses=[
                # 收到 @ 后只看不回，直接潜水关闭
                LLMResponse(tool_calls=[ToolCall("at1", "read_chat", {"action": "open", "chat_id": "group:9001"})]),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "at2",
                            "close_session",
                            {"short_term_memo": "群友无聊 @ 我，看完不理", "next_wake_hint": "normal"},
                        )
                    ]
                ),
            ]
        )
        cfg = make_test_config(self._tmp_dir / 'ag_core')
        cfg.data_dir = self._tmp_dir
        cfg.profiles.enabled = False  # 本测试专注验证全局冷却与睡眠防线，关闭个体随机丢弃门控以保确定性
        cfg.rhythm.at_wake_cooldown_sec = 60.0
        cfg.rhythm.ignore_at_during_sleep = True
        # 设为无睡眠时段以测白天逻辑
        cfg.rhythm.sleep_start_hour = 0
        cfg.rhythm.sleep_end_hour = 0
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            # 1. 第 1 次普通群友 @ -> 正常进入唤醒队列
            await transport.inject_message(
                chat_id="group:9001",
                chat_name="刷屏群",
                sender_id="u1",
                sender_name="路人甲",
                content="@你 出来玩",
                is_at_bot=True,
            )
            wakes_1 = app.bus.drain_wakes()
            self.assertEqual(len(wakes_1), 1)
            self.assertEqual(wakes_1[0].reason, WakeReason.AT_BOT)

            # 2. 执行这次 Session（模型选择不发消息）-> 结束后节律仍保持 RESTING，绝不强制切 ACTIVE！
            outcome = await app.scheduler.run_session_once(wakes_1[0])
            self.assertEqual(outcome.messages_sent, 0)
            self.assertEqual(app.rhythm.state, RhythmState.RESTING)

            # 3. 冷却期内第 2 次普通群友 @ -> 被拦截，不产生立即唤醒信号（但消息已安全落库）
            await transport.inject_message(
                chat_id="group:9001",
                chat_name="刷屏群",
                sender_id="u2",
                sender_name="路人乙",
                content="@你 怎么不回",
                is_at_bot=True,
            )
            self.assertEqual(app.bus.drain_wakes(), [])
            self.assertEqual(len(app.db.get_unread_summaries()), 1)

            # 4. 管理员消息完全豁免冷却
            await transport.inject_message(
                chat_id="private:10000",
                chat_name="管理员",
                sender_id="10000",
                sender_name="管理员",
                content="检查状态",
            )
            admin_wakes = app.bus.drain_wakes()
            self.assertEqual(len(admin_wakes), 1)
            self.assertEqual(admin_wakes[0].reason, WakeReason.ADMIN_MESSAGE)

            # 5. 深夜 SLEEPING 时段：重置冷却后，普通群友 @ 依然被忽略，管理员仍可唤醒
            app.scheduler._last_at_wake_at = 0.0
            app.rhythm.state = RhythmState.SLEEPING
            # 让当前小时落入睡眠区间
            import datetime
            cur_h = datetime.datetime.now().hour
            cfg.rhythm.sleep_start_hour = cur_h
            cfg.rhythm.sleep_end_hour = (cur_h + 2) % 24

            await transport.inject_message(
                chat_id="group:9001",
                chat_name="刷屏群",
                sender_id="u3",
                sender_name="夜猫子",
                content="@你 半夜起来嗨",
                is_at_bot=True,
            )
            self.assertEqual(app.bus.drain_wakes(), [])

            await transport.inject_message(
                chat_id="private:10000",
                chat_name="管理员",
                sender_id="10000",
                sender_name="管理员",
                content="半夜紧急排查",
            )
            self.assertEqual(len(app.bus.drain_wakes()), 1)
        finally:
            await app.stop()

    async def test_ordinary_private_dm_gated_like_group_at(self) -> None:
        """验证 v1.5.0 普通用户私聊与群内 @ 统一走个体概率门控、private_at_prob_mult、冷却与低电冻结。"""
        from katbot.store.models import Message

        cfg = make_test_config(self._tmp_dir / 'ag_core')
        cfg.data_dir = self._tmp_dir / "ordinary_dm_gate"
        cfg.bot.admin_ids = ["999999"]
        cfg.bot.special_private_ids = ["888888"]
        cfg.profiles.base_at_accept_prob = 0.50
        cfg.profiles.private_at_prob_mult = 1.20
        cfg.rhythm.at_wake_cooldown_sec = 60.0
        cfg.rhythm.sleep_start_hour = 2
        cfg.rhythm.sleep_end_hour = 7

        transport = MockTransport()
        llm = MockLLMClient(scripted_responses=[])
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            # 1. private_at_prob_mult 生效：普通私聊评估概率高于普通群 @（未超上限时）
            ev_group = app.state.evaluate_at_gate("50001", is_private=False)
            ev_priv = app.state.evaluate_at_gate("50001", is_private=True)
            self.assertGreater(ev_priv.accept_prob, ev_group.accept_prob)
            self.assertAlmostEqual(ev_priv.prob_mult, 1.20, places=2)

            # 2. 普通用户发私聊，在允许概率下触发 WakeReason.AT_BOT + is_private_dm=True
            cfg.profiles.base_at_accept_prob = 1.0
            cfg.profiles.max_at_accept_prob = 1.0
            app.state.psyche.rhythm._state = app.state.psyche.rhythm.state  # keep resting
            # 固定白天时间戳避免深夜休眠干扰
            day_ts = 1_760_000_000.0
            dm1 = Message(
                chat_id="private:50001",
                chat_type="private",
                sender_id="50001",
                sender_name="路人甲",
                content="在吗，聊两句",
                created_at=day_ts,
            )
            # 确保不处于睡眠判定
            cfg.rhythm.ignore_at_during_sleep = False
            await app._handle_incoming_message(dm1, "路人甲")
            wakes = app.bus.drain_wakes()
            self.assertEqual(len(wakes), 1)
            self.assertEqual(wakes[0].reason, WakeReason.AT_BOT)
            self.assertTrue(wakes[0].meta.get("is_private_dm"))

            # 3. 冷却期内连续发私聊被拦截（不产生第二个强唤醒，留存未读池）
            dm2 = Message(
                chat_id="private:50001",
                chat_type="private",
                sender_id="50001",
                sender_name="路人甲",
                content="怎么不回我？",
                created_at=day_ts + 5.0,
            )
            await app._handle_incoming_message(dm2, "路人甲")
            self.assertEqual(len(app.bus.drain_wakes()), 0)

            # 4. 当月预算耗尽（critical）时普通私聊概率归零冻结，但管理员私聊入站仍保持 ADMIN_MESSAGE
            app.scheduler._last_at_wake_at = 0.0
            app.scheduler._last_at_wake_by_chat.clear()
            app.state.psyche.energy_engine.adjust_state(
                month_val=0.0, mode="percent", now=day_ts + 125.0
            )
            dm3 = Message(
                chat_id="private:50001",
                chat_type="private",
                sender_id="50001",
                sender_name="路人甲",
                content="低电私聊",
                created_at=day_ts + 125.0,
            )
            await app._handle_incoming_message(dm3, "路人甲")
            self.assertEqual(len(app.bus.drain_wakes()), 0)

            admin_dm = Message(
                chat_id="private:999999",
                chat_type="private",
                sender_id="999999",
                sender_name="开发者",
                content="紧急检查",
                created_at=day_ts + 130.0,
            )
            await app._handle_incoming_message(admin_dm, "开发者")
            admin_wakes = app.bus.drain_wakes()
            self.assertEqual(len(admin_wakes), 1)
            self.assertEqual(admin_wakes[0].reason, WakeReason.ADMIN_MESSAGE)
        finally:
            await app.stop()

    async def test_5_unified_dm_and_group_at_permission_symmetry(self) -> None:
        """验证全身份层级「私聊 == 群内 @Bot」完全等价：开发者群@与私聊同为 ADMIN_MESSAGE(80) （入站信号归类一致，月度耗尽后的付费调用拦截由调度器预算守卫负责）。"""
        cfg = make_test_config(self._tmp_dir / 'ag_sym')
        cfg.energy.hourly_effective_budget = 10_000
        cfg.energy.daily_effective_budget = 50_000
        cfg.energy.weekly_effective_budget = 250_000
        cfg.energy.monthly_effective_budget = 800_000
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            # 模拟当月额度耗尽（critical 档）：拦截普通/特别关注唤醒，开发者入站信号仍统一归为 ADMIN_MESSAGE(80)
            app.state.psyche.energy_engine.adjust_state(month_val=0.0, mode="percent")
            self.assertEqual(app.state.psyche.energy_engine.evaluate().tier, "critical")

            # 开发者群内普通发言（未 @）-> 静默入池不强唤醒
            await transport.inject_message(
                chat_id="group:950", chat_name="大群", sender_id="10000", sender_name="开发者", content="随便聊聊"
            )
            self.assertEqual(app.bus.drain_wakes(), [])

            # 开发者群内 @ -> ADMIN_MESSAGE(80) 豁免 critical
            await transport.inject_message(
                chat_id="group:950", chat_name="大群", sender_id="10000", sender_name="开发者", content="@Kat 查一下", is_at_bot=True
            )
            w_grp = app.bus.drain_wakes()
            self.assertEqual(len(w_grp), 1)
            self.assertEqual(w_grp[0].reason, WakeReason.ADMIN_MESSAGE)
            self.assertEqual(w_grp[0].priority, 80)

            # 开发者私聊 -> 完全等价 ADMIN_MESSAGE(80) 豁免 critical
            await transport.inject_message(
                chat_id="private:10000", chat_name="开发者", sender_id="10000", sender_name="开发者", content="私聊查一下"
            )
            w_dm = app.bus.drain_wakes()
            self.assertEqual(len(w_dm), 1)
            self.assertEqual(w_dm[0].reason, WakeReason.ADMIN_MESSAGE)
            self.assertEqual(w_dm[0].priority, 80)

            # 特别关注对象：电量恢复后，群内 @ 与私聊完全等价 SPECIAL_PRIVATE(70)
            app.state.console.adjust_energy(refill_all=True)
            await transport.inject_message(
                chat_id="group:950", chat_name="大群", sender_id="88888", sender_name="好友", content="@Kat 出来玩", is_at_bot=True
            )
            w_sp_grp = app.bus.drain_wakes()
            self.assertEqual(len(w_sp_grp), 1)
            self.assertEqual(w_sp_grp[0].reason, WakeReason.SPECIAL_PRIVATE)
            self.assertEqual(w_sp_grp[0].priority, 70)

            await transport.inject_message(
                chat_id="private:88888", chat_name="好友", sender_id="88888", sender_name="好友", content="私聊找你"
            )
            w_sp_dm = app.bus.drain_wakes()
            self.assertEqual(len(w_sp_dm), 1)
            self.assertEqual(w_sp_dm[0].reason, WakeReason.SPECIAL_PRIVATE)
            self.assertEqual(w_sp_dm[0].priority, 70)
        finally:
            await app.stop()

    async def test_p1_2_admin_at_exempt_and_gate_ordering(self) -> None:
        tmp = self._tmp_dir / "p1_2"
        cfg = make_test_config(tmp)
        cfg.rhythm.at_wake_cooldown_sec = 60.0
        cfg.rhythm.ignore_at_during_sleep = True
        cfg.profiles.base_at_accept_prob = 0.0
        cfg.profiles.min_at_accept_prob = 0.0

        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            # 1. P1-2: During cooldown, normal user @ does NOT pollute at_attempt_ts
            app.scheduler._last_at_wake_at = time.time()
            await transport.inject_message(
                chat_id="group:501",
                chat_name="测试群",
                sender_id="u_norm",
                sender_name="普通人",
                content="@你 嗨",
                is_at_bot=True,
            )
            prof_cd = app.db.get_user_profile("u_norm")
            self.assertIsNotNone(prof_cd)
            assert prof_cd is not None
            self.assertEqual(len(prof_cd.at_attempt_ts), 0)
            self.assertEqual(app.bus.drain_wakes(), [])

            # 2. P1-2: Admin group @ bypasses BOTH cooldown AND sleep!
            import datetime
            cur_h = datetime.datetime.now().hour
            cfg.rhythm.sleep_start_hour = cur_h
            cfg.rhythm.sleep_end_hour = (cur_h + 2) % 24
            app.state.psyche.rhythm.state = RhythmState.SLEEPING

            await transport.inject_message(
                chat_id="group:501",
                chat_name="测试群",
                sender_id="10000",  # admin
                sender_name="开发者",
                content="@你 睡着也回我",
                is_at_bot=True,
            )
            wakes_admin = app.bus.drain_wakes()
            self.assertEqual(len(wakes_admin), 1)
            self.assertEqual(wakes_admin[0].reason, WakeReason.ADMIN_MESSAGE)

            # 3. P1-2: Normal user private DM during sleep also does NOT pollute at_attempt_ts
            await transport.inject_message(
                chat_id="private:u_dm",
                chat_name="私聊路人",
                sender_id="u_dm",
                sender_name="私聊路人",
                content="半夜私聊",
            )
            prof_dm = app.db.get_user_profile("u_dm")
            self.assertIsNotNone(prof_dm)
            assert prof_dm is not None
            self.assertEqual(len(prof_dm.at_attempt_ts), 0)
        finally:
            await app.stop()

if __name__ == "__main__":
    unittest.main()
