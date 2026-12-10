"""中期记忆板快速衰减、自动过期、零开销 Ping 轻续命、显式/复用转长期、闲置评估、睡眠清理与手动编辑回归测试。"""

from __future__ import annotations

import datetime
import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import httpx

from katbot.app import KatBotApp
from katbot.config import KatBotConfig
from katbot.config_packs import ConfigPackManager
from katbot.llm.base import BaseLLMClient, LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.state.cli import export_state_bundle_dict, import_state_bundle_dict, run_memory_cli
from katbot.main import _build_parser
from katbot.store.models import Message, ObservedSpan, SessionClosedEvent, WakeReason, WakeSignal
from katbot.transport.mock import MockTransport
from katbot.webui.server import WebUIServer


def _make_cfg(data_dir: Path, repo_root: Path) -> KatBotConfig:
    cfg = KatBotConfig()
    cfg.data_dir = data_dir
    cfg.prompts.base_dir = repo_root / "prompts"
    cfg.skills_dir = repo_root / "skills"
    cfg.configs_dir = data_dir / "configs"
    cfg.bot.self_id = "99999"
    cfg.bot.name = "Kat"
    cfg.bot.admin_ids = ["10000"]
    cfg.bot.admin_labels = {"10000": "开发者"}
    cfg.transport.send_interval_min_sec = 0.0
    cfg.transport.send_interval_max_sec = 0.0
    cfg.memory.enable_background_consolidation = False
    cfg.memory.serendipity_count = 0
    return cfg


class MidtermLifecycleAndEditorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parent.parent
        self._tmp_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))

    async def test_1_fast_decay_auto_expire_and_timer_protection(self) -> None:
        """验证 1~3 轮活跃期快速衰减、跌破阈值自动过期、高优不干晾误晋升、未到期定时提醒受保护。"""
        cfg = _make_cfg(self._tmp_dir / "t1", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            # 默认半衰期适配 1~3 轮 ACTIVE 期
            self.assertEqual(cfg.memory.board_half_life_low_hours, 3.0)
            self.assertEqual(cfg.memory.board_half_life_mid_hours, 6.0)
            self.assertEqual(cfg.memory.board_half_life_high_hours, 10.0)
            self.assertEqual(cfg.memory.board_expire_eff_threshold, 0.18)
            self.assertEqual(cfg.memory.board_promote_min_age_hours, 0.0)
            self.assertEqual(cfg.memory.board_promote_boost_min_age_hours, 2.0)

            now = time.time()
            p_low = app.state.plans.add("临时水聊碎念", priority="low", created_at=now - 4.5 * 3600, last_boosted_at=now - 4.5 * 3600)
            p_mid = app.state.plans.add("半天前的群话题", priority="mid", created_at=now - 13.0 * 3600, last_boosted_at=now - 13.0 * 3600)
            p_high_untouched = app.state.plans.add("高优但一整天没人提过", priority="high", created_at=now - 26.0 * 3600, last_boosted_at=now - 26.0 * 3600)
            p_high_fresh = app.state.plans.add("刚聊起来的新话题", priority="high", created_at=now - 2.0 * 3600, last_boosted_at=now - 2.0 * 3600)
            p_timer_future = app.state.plans.add(
                "明早提醒开会", priority="low", due_at=now + 3600,
                created_at=now - 24.0 * 3600, last_boosted_at=now - 24.0 * 3600,
            )
            p_timer_stale = app.state.plans.add(
                "三小时前过期的旧提醒", priority="low", due_at=now - 3 * 3600,
                created_at=now - 12.0 * 3600, last_boosted_at=now - 12.0 * 3600,
            )

            # 无互动干晾的高优条目不再自动误晋升进长期记忆
            self.assertFalse(app.state.plans.is_promotable(p_high_untouched, now))

            # 醒来快照（consume_feeds=True）自动清理所有过期条目
            snap = app.state.build_wake_snapshot(
                WakeSignal(reason=WakeReason.HEARTBEAT, priority=10),
                now=now,
                consume_feeds=True,
            )
            surviving_ids = {p.id for p in snap.pending_plans}
            self.assertEqual(surviving_ids, {p_high_fresh.id, p_timer_future.id})
            self.assertEqual(app.db.get_plan(p_low.id).status, "expired")
            self.assertEqual(app.db.get_plan(p_mid.id).status, "expired")
            self.assertEqual(app.db.get_plan(p_high_untouched.id).status, "expired")
            self.assertEqual(app.db.get_plan(p_timer_stale.id).status, "expired")
            self.assertEqual(app.db.get_plan(p_timer_future.id).status, "pending")
        finally:
            await app.stop()

    async def test_2_explicit_ping_promote_and_remove_on_promote(self) -> None:
        """验证 notes.ping 小幅续命不升档、notes.promote 一键沉淀进长期并出板、复用 2 次+2h 自动晋升并出板。"""
        cfg = _make_cfg(self._tmp_dir / "t2", self._repo_root)
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            now = time.time()
            app.state.people.observe_sender("u1", "阿杰", raw_nickname="阿杰", chat_id="group:1", chat_name="日常群")

            # 1. 创建一条 5 小时前的 mid 条目，eff 已明显衰减
            p_ping = app.state.plans.add(
                "阿杰在研究新的咖啡豆烘焙机",
                priority="mid",
                chat_id="group:1",
                person_ids=["u1"],
                created_at=now - 5 * 3600,
                last_boosted_at=now - 5 * 3600,
                idle_wakes=3,
            )
            p_prom = app.state.plans.add(
                "阿杰其实对海鲜严重过敏",
                priority="high",
                chat_id="group:1",
                person_ids=["u1"],
                created_at=now - 1 * 3600,
                last_boosted_at=now - 1 * 3600,
            )
            eff_before = app.state.plans.compute_effective_priority(p_ping, now)
            self.assertTrue(app.state.plans.is_needs_review(p_ping, now))

            # 2. 通过 notes.ping 轻续命 + notes.promote 一步沉淀长期记忆并出板
            mut = await app.state.apply_midterm_notes_async(
                {
                    "ping": [p_ping.id],
                    "promote": [{"id": p_prom.id, "category": "preference"}],
                },
                chat_id="group:1",
                now=now,
            )
            self.assertEqual(len(mut.pinged), 1)
            self.assertEqual(len(mut.promoted), 1)

            # ping 后小幅回血、清零闲置、不升档
            p_ping_after = app.db.get_plan(p_ping.id)
            self.assertEqual(p_ping_after.priority_tier, "mid")
            self.assertEqual(p_ping_after.use_count, 1)
            self.assertEqual(p_ping_after.idle_wakes, 0)
            eff_after = app.state.plans.compute_effective_priority(p_ping_after, now)
            self.assertGreater(eff_after, eff_before)
            self.assertLessEqual(eff_after, p_ping_after.base_priority + 1e-6)

            # promote 后立刻沉淀入长期记忆并从中期板移除
            p_prom_after = app.db.get_plan(p_prom.id)
            self.assertEqual(p_prom_after.status, "promoted")
            self.assertTrue(p_prom_after.promoted_to_ltm)
            ltm_u1 = app.db.list_memories_by_person("u1")
            self.assertEqual(len(ltm_u1), 1)
            self.assertEqual(ltm_u1[0].category, "preference")
            self.assertIn("海鲜", ltm_u1[0].content)

            # 3. p_ping 再被 ping 一次（累计 use_count=2 且驻留 >= 2h）-> 自动晋升并移出中期板
            app.state.plans.ping_note(p_ping.id, now=now + 60)
            promoted_cnt = await app.state.promote_due_midterm_items(now=now + 60)
            self.assertEqual(promoted_cnt, 1)
            self.assertEqual(app.db.get_plan(p_ping.id).status, "promoted")
            self.assertEqual(len(app.state.plans.list_pending()), 0)
            self.assertEqual(len(app.db.list_memories_by_person("u1")), 2)
        finally:
            await app.stop()

    async def test_3_passive_auto_ping_and_idle_wake_review_to_expire(self) -> None:
        """验证 0-Token 发言被动轻续命（带冷却、潜水不触发）与连续未用轮数提醒 -> 自动过期闭环。"""
        cfg = _make_cfg(self._tmp_dir / "t3", self._repo_root)
        llm = MockLLMClient(
            scripted_responses=[
                # Session 1: 发消息提及“烤肉”和“冰可乐” -> 自动被动 ping p_used，忽略 p_unused
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "s1",
                            "send_message",
                            {"chat_id": "group:300", "text": "周日烤肉别忘了带冰可乐啊", "and_close": True},
                        )
                    ]
                ),
                # Session 2: 纯潜水 -> 不触发被动 ping
                LLMResponse(tool_calls=[ToolCall("c2", "close_session", {})]),
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            await transport.inject_message(
                chat_id="group:300",
                chat_name="烤肉群",
                sender_id="u1",
                sender_name="阿杰",
                content="周日怎么安排",
                raw={"sender": {"nickname": "阿杰"}},
            )
            now = time.time()
            # 设为 1 小时前创建，确保满足 idle 防抖
            p_used = app.state.plans.add(
                "阿杰约大家周日去烤肉记得带冰可乐",
                priority="high",
                chat_id="group:300",
                person_ids=["u1"],
                created_at=now - 3600,
                last_boosted_at=now - 3600,
                last_idle_counted_at=now - 3600,
            )
            p_unused = app.state.plans.add(
                "有人提过下月换机械硬盘",
                priority="high",
                chat_id="group:300",
                created_at=now - 3600,
                last_boosted_at=now - 3600,
                last_idle_counted_at=now - 3600,
            )

            out1 = await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.AT_BOT, priority=50, chat_id="group:300", meta={"sender_id": "u1"})
            )
            self.assertEqual(out1.messages_sent, 1)
            # p_used 被发言内容 0-Token 被动 ping 续命，p_unused 计入 1 轮闲置
            p_used_1 = app.db.get_plan(p_used.id)
            p_unused_1 = app.db.get_plan(p_unused.id)
            self.assertEqual(p_used_1.use_count, 1)
            self.assertEqual(p_used_1.idle_wakes, 0)
            self.assertEqual(p_unused_1.idle_wakes, 1)

            # 同 2h 冷却内再次被动匹配不会重复刷高 use_count
            again = app.state.plans.auto_ping_from_messages(
                [Message(chat_id="group:300", chat_type="group", sender_id="99999", sender_name="Kat", content="周日烤肉带冰可乐", is_self=True)],
                engaged_user_ids=["u1"],
                now=now + 60,
            )
            self.assertEqual(again, [])

            # 连续防抖推进 p_unused 到 3 轮未用 -> 醒来快照显示「待评估」提示行
            t_step = now + 2000
            for _ in range(2):
                app.state.plans.record_wake_idle([p_unused.id], now=t_step)
                t_step += 2000
            p_unused_3 = app.db.get_plan(p_unused.id)
            self.assertEqual(p_unused_3.idle_wakes, 3)
            wake_txt = app.state.plans.format_wake_section([p_unused_3], now=t_step)
            self.assertIn("3轮未用·待评估", wake_txt)
            self.assertIn("notes.promote", wake_txt)
            self.assertIn("notes.ping", wake_txt)

            # 再连续 3 轮未用达到 6 轮上限 -> 自动过期移出板子
            for _ in range(3):
                app.state.plans.record_wake_idle([p_unused.id], now=t_step)
                t_step += 2000
            expired = app.state.plans.expire_stale_items(now=t_step)
            self.assertTrue(any(it.id == p_unused.id for it in expired))
            self.assertEqual(app.db.get_plan(p_unused.id).status, "expired")
        finally:
            await app.stop()

    async def test_4_sleep_consolidation_midterm_actions(self) -> None:
        """验证夜间睡眠整理可通过 midterm_actions 顺手 promote 或 drop 中期条目。"""

        class _MidtermSleepLLM(BaseLLMClient):
            def __init__(self, promote_id: int, drop_id: int) -> None:
                super().__init__()
                self._promote_id = promote_id
                self._drop_id = drop_id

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
                return LLMResponse(
                    content=json.dumps(
                        {
                            "operations": [],
                            "profile_updates": [],
                            "midterm_actions": [
                                {"id": self._promote_id, "action": "promote", "category": "fact"},
                                {"id": self._drop_id, "action": "drop"},
                            ],
                        },
                        ensure_ascii=False,
                    )
                )

        cfg = _make_cfg(self._tmp_dir / "t4", self._repo_root)
        cfg.memory.enable_background_consolidation = True
        cfg.memory.consolidation_schedule = "sleep_nightly"
        transport = MockTransport()
        # 先占位 llm，创建条目后再替换成带真实 ID 的探测 LLM
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            app.state.people.observe_sender("u2", "小美", raw_nickname="小美", chat_id="group:400", chat_name="设计群")
            p_keep = app.state.plans.add("小美新搬去杭州工作了", priority="mid", chat_id="group:400", person_ids=["u2"])
            p_drop = app.state.plans.add("今天中午外卖晚到十分钟", priority="low", chat_id="group:400")
            probe = _MidtermSleepLLM(p_keep.id, p_drop.id)
            app.state.long_term._llm = probe

            tomorrow = datetime.date.today() + datetime.timedelta(days=1)
            t_night = datetime.datetime.combine(tomorrow, datetime.time(2, 30)).timestamp()
            stats = await app.state.maybe_run_sleep_consolidation(force=True, now=t_night)
            self.assertTrue(stats["ran"])
            self.assertEqual(stats["midterm_promoted_in_sleep"], 1)
            self.assertEqual(stats["midterm_dropped_in_sleep"], 1)
            self.assertEqual(app.db.get_plan(p_keep.id).status, "promoted")
            self.assertEqual(app.db.get_plan(p_drop.id).status, "done")
            self.assertEqual(len(app.state.plans.list_pending()), 0)
            self.assertEqual(len(app.db.list_memories_by_person("u2")), 1)
        finally:
            await app.stop()

    async def test_5_webui_console_and_cli_manual_midterm_board_editor_and_roundtrip(self) -> None:
        """验证 WebUI /api/console/action 手动管理中期记忆板全流程、CLI plans 子命令、配置包与状态包往返。"""
        cfg = _make_cfg(self._tmp_dir / "t5", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        server = WebUIServer(app, host="127.0.0.1", port=0)
        try:
            await server.start()
            app.state.people.observe_sender("u9", "老周", raw_nickname="老周", chat_id="group:9", chat_name="技术群")

            async with httpx.AsyncClient(base_url=server.url, timeout=5.0) as client:
                # 1. 手动新增
                r_add = await client.post(
                    "/api/console/action",
                    json={
                        "action": "plan_add",
                        "content": "老周周末打算升级服务器",
                        "priority": "low",
                        "people": "老周",
                        "chat_id": "group:9",
                        "notify_ai": True,
                    },
                )
                self.assertEqual(r_add.status_code, 200)
                plan_id = r_add.json()["plan"]["id"]
                self.assertEqual(r_add.json()["plan"]["person_names"], ["老周"])

                # 2. 手动编辑 + 重置衰减
                r_upd = await client.post(
                    "/api/console/action",
                    json={
                        "action": "plan_update",
                        "plan_id": plan_id,
                        "content": "老周周六晚上迁移数据库",
                        "priority": "high",
                        "reset_decay": True,
                    },
                )
                self.assertEqual(r_upd.status_code, 200)
                self.assertEqual(r_upd.json()["plan"]["content"], "老周周六晚上迁移数据库")
                self.assertEqual(r_upd.json()["plan"]["priority_tier"], "high")

                # 3. 手动轻续命
                r_ping = await client.post(
                    "/api/console/action",
                    json={"action": "plan_ping", "plan_id": plan_id},
                )
                self.assertEqual(r_ping.status_code, 200)
                self.assertEqual(r_ping.json()["plan"]["use_count"], 1)

                # 4. 手动沉淀进长期记忆并移出中期板
                r_prom = await client.post(
                    "/api/console/action",
                    json={"action": "plan_promote", "plan_id": plan_id, "category": "fact"},
                )
                self.assertEqual(r_prom.status_code, 200)
                self.assertGreater(r_prom.json()["memory_id"], 0)
                self.assertEqual(r_prom.json()["plan"]["status"], "promoted")
                self.assertEqual(len(app.state.plans.list_pending()), 0)

                # 5. 再新增两条不同主题条目用于测试单条删除和一键清空
                r_a2 = await client.post("/api/console/action", json={"action": "plan_add", "content": "周末去看看新款咖啡机"})
                r_a3 = await client.post("/api/console/action", json={"action": "plan_add", "content": "下周三记得还图书馆的书"})
                p2_id = r_a2.json()["plan"]["id"]
                p3_id = r_a3.json()["plan"]["id"]
                self.assertNotEqual(p2_id, p3_id)

                r_del = await client.post(
                    "/api/console/action",
                    json={"action": "plan_delete", "plan_id": p2_id, "hard_delete": True},
                )
                self.assertEqual(r_del.status_code, 200)
                self.assertIsNone(app.db.get_plan(p2_id))

                r_clr = await client.post(
                    "/api/console/action",
                    json={"action": "plan_clear", "pending_only": True},
                )
                self.assertEqual(r_clr.status_code, 200)
                self.assertEqual(r_clr.json()["cleared"], 1)
                self.assertIsNone(app.db.get_plan(p3_id))

                # 6. 校验前端页面包含总览编辑与调试台编辑入口
                html_resp = await client.get("/")
                self.assertIn("openOverviewPlanEditor", html_resp.text)
                self.assertIn("quickPlanAction", html_resp.text)
                self.assertIn("btn-dbg-plan-apply", html_resp.text)

            # 7. 校验状态包新字段往返与配置包新参数导出
            added_for_bundle = app.state.plans.add(
                "验证状态包往返的中期事项",
                priority="mid",
                use_count=1,
                idle_wakes=2,
                last_idle_counted_at=time.time(),
            )
            bundle = export_state_bundle_dict(cfg, include_inactive=True, db=app.db)
            cfg2 = _make_cfg(self._tmp_dir / "t5_imp", self._repo_root)
            await import_state_bundle_dict(cfg2, bundle, replace=True)
            app2 = KatBotApp(cfg2, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
            try:
                restored = app2.state.plans.list_pending()
                self.assertEqual(len(restored), 1)
                self.assertEqual(restored[0].content, added_for_bundle.content)
                self.assertEqual(restored[0].use_count, 1)
                self.assertEqual(restored[0].idle_wakes, 2)
            finally:
                await app2.stop()

            # 配置包导出包含新参数
            mgr = ConfigPackManager(cfg, db=app.db)
            exported, _ = mgr.export_pack_text(fmt="toml", name="midterm_pack")
            self.assertIn("board_expire_eff_threshold = 0.18", exported)
            self.assertIn("board_review_idle_wakes = 3", exported)
            self.assertIn("board_auto_ping_enabled = true", exported)
        finally:
            await server.stop()
            await app.stop()


class MidtermBoardCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parent.parent
        self._tmp_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_cli_memory_plans_crud(self) -> None:
        """验证 CLI `memory plans list / add / edit / ping / drop / clear` 热执行无报错。"""
        cfg = _make_cfg(self._tmp_dir / "cli", self._repo_root)
        parser = _build_parser()
        self.assertEqual(run_memory_cli(cfg, parser.parse_args(["memory", "plans", "add", "CLI 新增事项", "-p", "mid"])), 0)
        self.assertEqual(run_memory_cli(cfg, parser.parse_args(["memory", "plans", "list"])), 0)
        self.assertEqual(run_memory_cli(cfg, parser.parse_args(["memory", "plans", "edit", "1", "--content", "CLI 修改后的事项", "-p", "high", "--reset-decay"])), 0)
        self.assertEqual(run_memory_cli(cfg, parser.parse_args(["memory", "plans", "ping", "1"])), 0)
        self.assertEqual(run_memory_cli(cfg, parser.parse_args(["memory", "plans", "drop", "1"])), 0)
        self.assertEqual(run_memory_cli(cfg, parser.parse_args(["memory", "plans", "clear"])), 0)


if __name__ == "__main__":
    unittest.main()
