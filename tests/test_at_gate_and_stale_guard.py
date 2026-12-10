"""专项回归测试：
1. @ / 私聊默认 70% 基准 + 熟络度微调（陌生 0.85x / 眼熟 1.00x / 熟络 1.15x）+ 95% 上限；
2. ROI 中性对话（mood_delta == 0）不再误伤 p_joy 与 F_roi；
3. @ 冷却按会话独立（跨群/跨私聊不误伤），且运行中 Session 仍正常接收 PendingNotice 旁路通知；
4. stale_check_threshold 默认 35（宽松兜底）、支持 0 关闭、带 reply_to 引用豁免；
5. PacedOutbox 默认关闭延迟期刷屏截断（0），开启时也不腰斩已开头的连发气泡、带 reply_platform_msg_id 豁免、base_seq 取入队实时 seq；
6. WebUI /api/config、/api/users 与页面表单完整暴露上述可调参数。
"""

from __future__ import annotations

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


class AtGateAndStaleGuardTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parent.parent
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="katbot_at_stale_"))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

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


if __name__ == "__main__":
    unittest.main()
