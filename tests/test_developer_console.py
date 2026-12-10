"""开发者控制台（DeveloperConsoleManager）与 WebUI 调试台端到端测试。"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import httpx

from katbot.app import KatBotApp
from katbot.config import (
    BotIdentityConfig,
    KatBotConfig,
    LLMConfig,
    PromptsConfig,
    TransportConfig,
)
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.store.models import WakeReason
from katbot.transport.mock import MockTransport


def _make_console_test_config(tmp_dir: Path, repo_root: Path) -> KatBotConfig:
    return KatBotConfig(
        data_dir=tmp_dir,
        skills_dir=repo_root / "skills",
        configs_dir=repo_root / "configs",
        bot=BotIdentityConfig(name="Kat", self_id="999999", admin_ids=["10001"]),
        prompts=PromptsConfig(
            base_dir=repo_root / "prompts",
            pack="Basic",
            base_pack="Basic",
            hot_reload=False,
        ),
        transport=TransportConfig(mode="mock", send_interval_min_sec=0.0, send_interval_max_sec=0.0),
        llm=LLMConfig(provider="mock"),
    )


class DeveloperConsoleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parents[1]
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="katbot_console_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    async def test_unified_console_actions_webui_and_wake_injection(self) -> None:
        """验证抽象后的 DeveloperConsoleManager：投喂统一路由、心情/精力/记忆/档案/节律/纯消息干预、撤销与单次唤醒消费。"""
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "c1",
                            "close_session",
                            {"short_term_memo": "收到开发者控制台消息", "session_vibe": "neutral"},
                        )
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "c2",
                            "close_session",
                            {"short_term_memo": "第二次唤醒不应重复出现", "session_vibe": "neutral"},
                        )
                    ]
                ),
            ]
        )
        cfg = _make_console_test_config(self._tmp_dir, self._repo_root)
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        await app.start()
        try:
            assert app.webui is not None
            app.state.people.observe_sender("55001", "小测试")
            app.state.people.record_at_success("55001")

            async with httpx.AsyncClient(base_url=app.webui.url, timeout=10.0) as client:
                # 1. 通过调试台统一接口投喂 Token（带自定义 console_message）
                r_feed = await client.post(
                    "/api/console/action",
                    json={
                        "action": "token_feed",
                        "amount": 50_000,
                        "note": "统一管道鸡腿",
                        "notify_ai": True,
                    },
                )
                self.assertEqual(r_feed.status_code, 200)
                body_feed = r_feed.json()
                self.assertTrue(body_feed["ok"])
                self.assertEqual(body_feed["event"]["action"], "token_feed")

                # 静默投喂（notify_ai=False）：不进入待送达队列
                r_silent_feed = await client.post(
                    "/api/console/action",
                    json={
                        "action": "token_feed",
                        "amount": 10_000,
                        "note": "悄悄加电",
                        "notify_ai": False,
                    },
                )
                self.assertEqual(r_silent_feed.status_code, 200)
                self.assertFalse(r_silent_feed.json()["event"]["notify_ai"])

                # 2. 手动修改心情（绝对值 + 死区参数）并附带自定义 Console Message
                r_mood = await client.post(
                    "/api/console/action",
                    json={
                        "action": "mood_adjust",
                        "score": 88.5,
                        "long_ema": 62.0,
                        "pos_gain": 0.9,
                        "notify_ai": True,
                        "console_message": "今天心情调试为88.5，保持松弛就好",
                    },
                )
                self.assertEqual(r_mood.status_code, 200)
                self.assertAlmostEqual(r_mood.json()["mood"]["score"], 88.5, places=1)
                self.assertAlmostEqual(app.state.psyche.mood.evaluate().pos_gain, 0.9, places=2)

                # 3. 手动按百分比收紧当月额度余量，并测试节律规划器动作与重置恢复（notify_ai=False）
                r_en = await client.post(
                    "/api/console/action",
                    json={
                        "action": "energy_adjust",
                        "mode": "percent",
                        "month_val": 40,
                        "notify_ai": False,
                    },
                )
                self.assertEqual(r_en.status_code, 200)
                self.assertAlmostEqual(r_en.json()["energy"]["month_energy_pct"], 40.0, delta=1.5)

                r_plan = await client.post(
                    "/api/console/action",
                    json={"action": "planner_action", "sub_action": "replan", "notify_ai": False},
                )
                self.assertEqual(r_plan.status_code, 200)
                self.assertIn("rest_tick_min", r_plan.json()["plan"])

                # 再一键清空月额度偏置
                r_refill = await client.post(
                    "/api/console/action",
                    json={"action": "energy_adjust", "refill_all": True, "notify_ai": False},
                )
                self.assertEqual(r_refill.status_code, 200)
                self.assertGreaterEqual(r_refill.json()["energy"]["month_energy_pct"], 99.0)

                # 4. 记忆直接增 / 改 / 软删
                r_madd = await client.post(
                    "/api/console/action",
                    json={
                        "action": "memory_add",
                        "scope_type": "user",
                        "scope_id": "55001",
                        "category": "preference",
                        "content": "小测试喜欢喝抹茶拿铁",
                        "keywords": "小测试 抹茶拿铁",
                        "importance": 0.85,
                        "notify_ai": False,
                    },
                )
                self.assertEqual(r_madd.status_code, 200)
                mid = r_madd.json()["memory_id"]
                self.assertGreater(mid, 0)

                r_mupd = await client.post(
                    "/api/console/action",
                    json={
                        "action": "memory_update",
                        "memory_id": mid,
                        "content": "小测试其实更爱喝冰美式",
                        "keywords": "小测试 冰美式",
                        "importance": 0.9,
                        "notify_ai": False,
                    },
                )
                self.assertEqual(r_mupd.status_code, 200)
                updated_mem = app.db.get_memory(mid)
                self.assertIsNotNone(updated_mem)
                assert updated_mem is not None
                self.assertEqual(updated_mem.content, "小测试其实更爱喝冰美式")

                r_mdel = await client.post(
                    "/api/console/action",
                    json={"action": "memory_delete", "memory_id": mid, "notify_ai": False},
                )
                self.assertEqual(r_mdel.status_code, 200)
                self.assertEqual(app.db.get_memory(mid).status, "invalidated")

                # 5. 人物档案直接覆盖（突破单步限制，且清空 @ 惩罚）
                r_prof = await client.post(
                    "/api/console/action",
                    json={
                        "action": "profile_adjust",
                        "user_id": "55001",
                        "affinity": 0.95,
                        "familiarity": "熟络",
                        "impression": "调试台写入的铁杆群友",
                        "clear_at_penalties": True,
                        "notify_ai": False,
                    },
                )
                self.assertEqual(r_prof.status_code, 200)
                prof = app.state.people.get("55001")
                self.assertIsNotNone(prof)
                assert prof is not None
                self.assertAlmostEqual(prof.affinity, 0.95, places=2)
                self.assertEqual(prof.familiarity, "熟络")
                self.assertEqual(len(prof.at_success_ts), 0)

                # 6. 节律强切 + 纯 Console Message + 撤销其中一条待送达消息
                r_rhy = await client.post(
                    "/api/console/action",
                    json={"action": "rhythm_adjust", "target_state": "active", "notify_ai": False},
                )
                self.assertEqual(r_rhy.status_code, 200)
                self.assertEqual(app.state.psyche.rhythm.state.value, "active")

                r_msg1 = await client.post(
                    "/api/console/action",
                    json={
                        "action": "console_message",
                        "console_message": "待会儿帮我留意下群里大家聊游戏的话题",
                    },
                )
                self.assertEqual(r_msg1.status_code, 200)

                r_msg2 = await client.post(
                    "/api/console/action",
                    json={
                        "action": "console_message",
                        "console_message": "这条发错了，等下撤销掉",
                    },
                )
                self.assertEqual(r_msg2.status_code, 200)
                dismiss_id = r_msg2.json()["event"]["id"]

                r_dis = await client.post(
                    "/api/console/events/dismiss", json={"id": dismiss_id}
                )
                self.assertEqual(r_dis.status_code, 200)
                self.assertTrue(r_dis.json()["dismissed"])

                # 查看待送达队列：应包含 token_feed(统一管道鸡腿)、mood_adjust、console_message(游戏话题)，不含静默与已撤销
                r_list = await client.get("/api/console/events")
                self.assertEqual(r_list.status_code, 200)
                ev_data = r_list.json()
                self.assertEqual(len(ev_data["pending"]), 3)
                self.assertGreaterEqual(len(ev_data["recent"]), 10)

            # 7. 唤醒 Session 1：应同时收到投喂段与开发者控制台消息段，且不重复、不含静默或已撤销项
            await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, summary="调试检查")
            s1_obs = [c for c in llm.call_history if c["role"] == "main"][-1]["messages"][1]["content"]
            self.assertIn("收到开发者的特殊投喂", s1_obs)
            self.assertIn("统一管道鸡腿", s1_obs)
            self.assertNotIn("悄悄加电", s1_obs)
            self.assertIn("来自开发者控制台的消息", s1_obs)
            self.assertIn("今天心情调试为88.5", s1_obs)
            self.assertIn("留意下群里大家聊游戏的话题", s1_obs)
            self.assertNotIn("这条发错了", s1_obs)

            # 8. 唤醒 Session 2：均已消费，不再重复注入
            await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, summary="二次检查")
            s2_obs = [c for c in llm.call_history if c["role"] == "main"][-1]["messages"][1]["content"]
            self.assertNotIn("收到开发者的特殊投喂", s2_obs)
            self.assertNotIn("来自开发者控制台的消息", s2_obs)
        finally:
            await app.stop()

    async def test_console_wake_now_submits_signal_and_legacy_feed_compat(self) -> None:
        """验证 wake_now=True 立即投递高优唤醒信号，且旧 /api/feed 接口透明走统一 console_events。"""
        cfg = _make_console_test_config(self._tmp_dir, self._repo_root)
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0
        transport = MockTransport()
        llm = MockLLMClient(scripted_responses=[])
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        # 仅启动 WebUI，不启动 scheduler loop，方便直接检查 bus.drain_wakes()
        assert app.webui is not None
        await app.webui.start()
        try:
            async with httpx.AsyncClient(base_url=app.webui.url, timeout=10.0) as client:
                r_old = await client.post("/api/feed", json={"amount": 25_000, "note": "旧入口投喂"})
                self.assertEqual(r_old.status_code, 200)
                self.assertIn("event", r_old.json())

                r_wake = await client.post(
                    "/api/console/action",
                    json={
                        "action": "console_message",
                        "console_message": "立刻醒来看看",
                        "wake_now": True,
                    },
                )
                self.assertEqual(r_wake.status_code, 200)
                self.assertTrue(r_wake.json()["woke_now"])
                wakes = app.bus.drain_wakes()
                self.assertEqual(len(wakes), 1)
                self.assertEqual(wakes[0].reason, WakeReason.CUSTOM_HOOK)
                self.assertTrue(wakes[0].meta.get("from_console"))
        finally:
            await app.webui.stop()
            await app.stop()


if __name__ == "__main__":
    unittest.main()
