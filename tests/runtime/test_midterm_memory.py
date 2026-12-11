"""中期记忆板快速衰减、自动过期、零开销 Ping 轻续命、显式/复用转长期、闲置评估、睡眠清理与手动编辑回归测试。"""

from __future__ import annotations
from katbot.store.models import WakeReason
from katbot.tools.registry import ToolExecutionContext

import datetime
import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from tests.helpers import AsyncTestCase, InProcessWebUIClient, make_test_config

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


class MidtermMemoryTests(AsyncTestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parents[2]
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
            app.state.people.observe_sender("u9", "老周", raw_nickname="老周", chat_id="group:9", chat_name="技术群")

            async with InProcessWebUIClient(server) as client:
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
            await app.stop()



    async def test_1_priority_decay_pool_auto_evict_boost_and_dual_promotion(self) -> None:
        """验证 8 条优先级衰减池：快速衰减、定时提醒保护、自动淘汰最低有效优先级、boost 续火与双条件自动晋升长期记忆。"""
        cfg = _make_cfg(self._tmp_dir / "t1", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            self.assertEqual(cfg.memory.board_max_items, 8)
            self.assertEqual(cfg.memory.wake_rag_top_k, 2)

            now = time.time()
            app.state.people.observe_sender("u1", "阿杰", raw_nickname="阿杰", chat_id="group:1", chat_name="游戏群")

            # 1. 写入 8 条填满中期记忆池：其中 #1 为 30 小时前的 low（有效优先级最低），#2 为未到点提醒（受 +0.35 保护）
            n1 = app.state.plans.add(
                "很早之前的碎念",
                priority="low",
                created_at=now - 30 * 3600,
                last_boosted_at=now - 30 * 3600,
            )
            n2 = app.state.plans.add(
                "明晚提醒群里开黑",
                priority="low",
                due_at=now + 3600,
                created_at=now - 36 * 3600,
                last_boosted_at=now - 36 * 3600,
            )
            for i in range(6):
                app.state.plans.add(
                    f"常规话题条目{i}",
                    priority="mid",
                    created_at=now - 2 * 3600,
                    last_boosted_at=now - 2 * 3600,
                )

            self.assertLess(
                app.state.plans.compute_effective_priority(n1, now),
                0.20,
            )
            self.assertGreater(
                app.state.plans.compute_eviction_score(n2, now),
                app.state.plans.compute_eviction_score(n1, now),
            )

            # 2. 满额写入第 9 条 -> 自动淘汰有效优先级最低的 n1（保留定时提醒 n2）
            ok, msg, added = app.state.plans.add_note(
                "阿杰打算周六通宵打黑神话DLC",
                priority="high",
                people=["阿杰"],
                chat_id="group:1",
                now=now,
            )
            self.assertTrue(ok)
            self.assertIsNotNone(added)
            self.assertIn("自动淘汰", msg)
            pending_ids = {p.id for p in app.state.plans.list_pending()}
            self.assertEqual(len(pending_ids), 8)
            self.assertNotIn(n1.id, pending_ids)
            self.assertIn(n2.id, pending_ids)
            self.assertEqual(app.db.get_plan(n1.id).status, "evicted")

            # 3. 相似度 >= 0.75 自动原地合并续火而非重复占坑
            ok_dup, msg_dup, merged = app.state.plans.add_note(
                "阿杰打算周六通宵打黑神话DLC！",
                priority="high",
                people=["阿杰"],
                now=now + 60,
            )
            self.assertTrue(ok_dup)
            self.assertEqual(merged.id, added.id)
            self.assertEqual(merged.boost_count, 1)
            self.assertIn("合并续火", msg_dup)

            # 4. boost 续火重置衰减计时并温和升档
            boosted = app.state.plans.boost_note(merged.id, now=now + 13 * 3600)
            self.assertEqual(boosted.boost_count, 2)
            # 满足高频续火条件（boost_count >= 2 且驻留 >= 12h）-> 自动晋升长期记忆并保留人物标签
            promoted_cnt = await app.state.promote_due_midterm_items(now=now + 13 * 3600)
            self.assertGreaterEqual(promoted_cnt, 1)
            self.assertTrue(app.db.get_plan(merged.id).promoted_to_ltm)

            ltm_for_u1 = app.db.list_memories_by_person("u1")
            self.assertEqual(len(ltm_for_u1), 1)
            self.assertIn("黑神话", ltm_for_u1[0].content)
            self.assertIn("u1", ltm_for_u1[0].person_ids)

            # 5. 重复晋升检查：已标记 promoted_to_ltm 不重复写入
            promoted_again = await app.state.promote_due_midterm_items(now=now + 40 * 3600)
            self.assertEqual(promoted_again, 0)
        finally:
            await app.stop()

    async def test_2_close_session_and_send_message_inline_notes_zero_extra_steps(self) -> None:
        """验证 close_session(notes=...) 与 send_message(..., and_close=True, notes=...) 0 额外步数更新中期记忆池。"""
        cfg = _make_cfg(self._tmp_dir / "t2", self._repo_root)
        llm = MockLLMClient(
            scripted_responses=[
                # Session 1: 1 步 send_message(and_close=True, notes=...) 回复并写入中期记忆池
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "s1",
                            "send_message",
                            {
                                "chat_id": "group:200",
                                "text": "周末我也来围观",
                                "and_close": True,
                                "session_vibe": "good",
                                "notes": {
                                    "add": [
                                        {
                                            "text": "阿杰和小美约周日一起烤肉",
                                            "priority": "high",
                                            "people": ["阿杰", "小美"],
                                        }
                                    ]
                                },
                            },
                        )
                    ]
                ),
                # Session 2: 1 步 close_session(notes={boost:[1]}) 纯潜水顺手续火
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "c2",
                            "close_session",
                            {
                                "notes": {
                                    "boost": [1],
                                    "add": [{"text": "群里新出的奶茶梗", "priority": "low"}],
                                }
                            },
                        )
                    ]
                ),
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            await transport.inject_message(
                chat_id="group:200",
                chat_name="日常群",
                sender_id="u_ajie",
                sender_name="阿杰",
                content="周日和小美去烤肉",
                raw={"sender": {"card": "工位A-杰", "nickname": "阿杰"}},
            )
            await transport.inject_message(
                chat_id="group:200",
                chat_name="日常群",
                sender_id="u_xiaomei",
                sender_name="小美",
                content="记得带冰可乐",
                raw={"sender": {"card": "小美", "nickname": "小美"}},
            )

            out1 = await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.AT_BOT, priority=50, chat_id="group:200")
            )
            self.assertEqual(out1.steps, 1)
            self.assertEqual(out1.messages_sent, 1)

            pend = app.state.plans.list_pending()
            self.assertEqual(len(pend), 1)
            self.assertEqual(pend[0].person_ids, ["u_ajie", "u_xiaomei"])

            # Session 2 醒来快照应自动展示中期记忆池（含 @阿杰 @小美 标签与热度）
            out2 = await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.HEARTBEAT, priority=10, chat_id="group:200")
            )
            self.assertEqual(out2.steps, 1)
            s2_wake = llm.call_history[-1]["messages"][1]["content"]
            self.assertIn("中期记忆池", s2_wake)
            self.assertIn("@阿杰", s2_wake)
            self.assertIn("@小美", s2_wake)

            # Session 2 close_session(notes=...) 完成了 boost + add
            p1 = app.db.get_plan(pend[0].id)
            self.assertEqual(p1.boost_count, 1)
            self.assertEqual(len(app.state.plans.list_pending()), 2)
        finally:
            await app.stop()

    async def test_2_mid_term_note_board_limits_and_promote_to_long_term(self) -> None:
        """验证自主中期记忆笔记板：无定时写入、严格条数与总字数上限拦截、删除时可选转存长期记忆或忘掉。"""
        cfg = make_test_config(self._tmp_dir / 'nb_t2')
        cfg.memory.board_max_items = 2
        cfg.memory.board_max_total_chars = 40
        cfg.memory.board_max_item_chars = 25
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            app.state.people.observe_sender("u_cat", "猫猫同学")
            ctx = ToolExecutionContext(session_id="s_board", focus_chat_id="group:700", focus_chat_type="group")

            # 1. 单条超长被拒
            r_too_long = await app.broker.execute(
                "manage_notes", {"action": "add", "content": "这是一条明显超过二十五个字的超级啰嗦的中期笔记测试条目"}, ctx
            )
            self.assertIn("单条笔记过长", r_too_long)

            # 2. 写入 2 条无定时笔记（共 22 字，带不同优先级）
            r1 = await app.broker.execute(
                "manage_notes", {"action": "add", "content": "猫猫同学周末去漫展", "priority": "high"}, ctx
            )
            self.assertIn("已写入中期记忆池", r1)
            r2 = await app.broker.execute(
                "manage_notes", {"action": "add", "content": "群里在聊黑神话DLC", "priority": "low"}, ctx
            )
            self.assertIn("已写入中期记忆池", r2)

            # 3. 满条数上限 (2/2) -> v1.11.0 自动淘汰最低优先级旧条目（#2），无需拒绝重试
            r_evict = await app.broker.execute(
                "memory", {"action": "add", "text": "第三条自动挤掉低优条目", "priority": "mid"}, ctx
            )
            self.assertIn("自动淘汰", r_evict)
            self.assertEqual(len(app.state.plans.list_pending()), 2)

            # 4. 唤醒快照注入中期记忆池容量与内容
            wake_sec = app.state.plans.format_wake_section()
            self.assertIn("中期记忆池", wake_sec)
            self.assertIn("2/2 条", wake_sec)
            self.assertIn("猫猫同学周末去漫展", wake_sec)

            # 5. 删除第 1 条并选择沉淀进长期记忆（关联到 猫猫同学 -> user:u_cat）
            items = app.state.plans.list_pending()
            id1 = next(p.id for p in items if "漫展" in p.content)
            id2 = next(p.id for p in items if p.id != id1)
            r_prom = await app.broker.execute(
                "manage_notes",
                {
                    "action": "remove",
                    "note_id": id1,
                    "promote_to_long_term": True,
                    "about_nickname": "猫猫同学",
                    "category": "episode",
                },
                ctx,
            )
            self.assertIn("沉淀进长期记忆", r_prom)
            self.assertIn("user:u_cat", r_prom)
            mems = app.db.list_active_memories(limit=10)
            self.assertEqual(len(mems), 1)
            self.assertEqual(mems[0].scope_type, "user")
            self.assertEqual(mems[0].scope_id, "u_cat")
            self.assertIn("漫展", mems[0].content)

            # 6. 删除第 2 条并直接忘掉（不进长期记忆）
            r_forget = await app.broker.execute(
                "manage_notes", {"action": "remove", "note_id": id2, "promote_to_long_term": False}, ctx
            )
            self.assertIn("直接忘掉", r_forget)
            self.assertEqual(len(app.db.list_active_memories(limit=10)), 1)
            self.assertEqual(len(app.state.plans.list_pending()), 0)

            # 7. 总字数超限自动淘汰旧条目（1 条 22 字 + 1 条 22 字 > 40 字 -> 淘汰第一条，仅留新条）
            await app.broker.execute("manage_notes", {"action": "add", "content": "A" * 22, "priority": "low"}, ctx)
            r_char_evict = await app.broker.execute(
                "manage_notes", {"action": "add", "content": "B" * 22, "priority": "high"}, ctx
            )
            self.assertIn("自动淘汰", r_char_evict)
            self.assertEqual(len(app.state.plans.list_pending()), 1)
            self.assertEqual(app.state.plans.list_pending()[0].content, "B" * 22)
        finally:
            await app.stop()

class MidtermBoardCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parents[2]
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
