"""User profiles, unique naming, person tags, mood/ROI closed loops, and proactive initiation tests."""

from __future__ import annotations

import time
import unittest

from katbot.app import KatBotApp
from katbot.capabilities.fun_dice import FunDiceCapability
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.state.cli import export_state_bundle_dict, import_state_bundle_dict
from katbot.state.psyche import RhythmState
from katbot.store.models import Message, WakeReason, WakeSignal
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport
from tests.helpers import AsyncTestCase, InProcessWebUIClient, collect_tool_outputs, make_test_config


class PeopleAndProactiveTests(AsyncTestCase):
    def _build_app(self, llm: MockLLMClient):
        cfg = make_test_config(self._tmp_dir / "pp_app", self_id="99999")
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        return app, transport

    async def test_admin_developer_identity_in_prompt_unread_chat_and_handoff(self) -> None:
        """验证管理员/开发者称呼会同时注入 System Prompt、红点栏、聊天记录行以及交接原文尾巴。"""
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(tool_calls=[ToolCall("a1", "open_chat", {"chat_id": "private:10086"})]),
                LLMResponse(
                    tool_calls=[
                        ToolCall("a2", "send_message", {"chat_id": "private:10086", "text": "收到，在线呢"})
                    ]
                ),
                LLMResponse(
                    tool_calls=[ToolCall("a3", "close_session", {"short_term_memo": "回复了开发者私聊测试"})]
                ),
            ]
        )
        cfg = make_test_config(self._tmp_dir / 'pp_core')
        cfg.data_dir = self._tmp_dir
        cfg.bot.admin_ids = ["10086"]
        cfg.bot.admin_labels = {"10086": "dev_user (开发者)"}
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        try:
            await transport.inject_message(
                chat_id="private:10086",
                chat_name="dev_user",
                sender_id="10086",
                sender_name="dev_user",
                content="测试一下连通性",
            )
            await app.trigger_manual_wake(
                reason=WakeReason.ADMIN_MESSAGE,
                summary="dev_user (开发者) 在 dev_user 发来消息（开发者私聊，请必然回应）",
                chat_id="private:10086",
            )

            first_call = llm.call_history[0]["messages"]
            sys_prompt = first_call[0]["content"]
            wake_msg = first_call[1]["content"]
            self.assertIn("dev_user (开发者)", sys_prompt)
            self.assertIn("10086", sys_prompt)
            self.assertIn("开发者私聊·必回!", wake_msg)

            open_chat_out = collect_tool_outputs(llm.call_history)[0]
            self.assertIn("dev_user (开发者): 测试一下连通性", open_chat_out)

            handoff = app.memory.load_handoff()
            self.assertTrue(any("dev_user (开发者)" in item["sender"] for item in handoff.verbatim_tail))
        finally:
            await app.stop()

    async def test_user_profiles_at_prob_negative_feedback_affinity_and_tools(self) -> None:
        """验证群成员个人档案、个体 @ 概率忽略门控（管理员豁免/普通基础概率/负反馈/好感修正）、工具与导入导出。"""
        from katbot.state.cli import clear_memory_data, export_memory_data, import_memory_data

        llm = MockLLMClient(
            scripted_responses=[
                # 1. 打开群聊看到眼熟发言人提示 -> 直接调核心工具 update_person_impression / check_person -> 结束
                LLMResponse(tool_calls=[ToolCall("p1", "read_chat", {"action": "open", "chat_id": "group:9200"})]),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "p2",
                            "update_person_impression",
                            {
                                "name_or_id": "刷屏哥",
                                "impression": "老爱无聊刷@没啥干货",
                                "familiarity": "眼熟",
                                "affinity_delta": -0.30,
                            },
                        )
                    ]
                ),
                LLMResponse(tool_calls=[ToolCall("p3", "check_person", {"name_or_id": "刷屏哥"})]),
                LLMResponse(
                    tool_calls=[
                        ToolCall("p4", "close_session", {"short_term_memo": "记下了刷屏哥并调低了好感"})
                    ]
                ),
            ],
            memory_response=(
                '{"operations": [], "profile_updates": ['
                '{"user_id": "20002", "nickname": "段子手", '
                '"impression": "很会接梗的群友", "familiarity": "熟络", "affinity_delta": 0.15}'
                "]}"
            ),
        )
        cfg = make_test_config(self._tmp_dir / 'pp_core')
        cfg.data_dir = self._tmp_dir
        cfg.bot.admin_ids = ["10000"]
        cfg.bot.special_private_ids = ["88888"]
        cfg.memory.enable_background_consolidation = True
        cfg.memory.consolidation_schedule = "realtime"
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        try:
            t0 = time.time()

            # 1. 管理员与特殊私聊用户：100% 豁免（忽略概率 = 0.0）
            ev_admin = app.profiles.evaluate_at_gate("10000", t0)
            self.assertTrue(ev_admin.exempt)
            self.assertEqual(ev_admin.accept_prob, 1.0)
            self.assertEqual(ev_admin.ignore_prob, 0.0)

            ev_special = app.profiles.evaluate_at_gate("88888", t0)
            self.assertTrue(ev_special.exempt)
            self.assertEqual(ev_special.accept_prob, 1.0)
            self.assertEqual(ev_special.ignore_prob, 0.0)

            # 2. 新普通群友（陌生）：默认 0.70 × 0.85 = 59.5% 接受、40.5% 忽略
            ev_fresh = app.profiles.evaluate_at_gate("20001", t0)
            self.assertFalse(ev_fresh.exempt)
            self.assertAlmostEqual(ev_fresh.accept_prob, 0.595, places=3)
            self.assertAlmostEqual(ev_fresh.ignore_prob, 0.405, places=3)

            # 3. 连续成功 @ 醒 Bot -> 个体负反馈平滑压低响应概率
            app.profiles.record_at_success("20001", t0 - 120)
            app.profiles.record_at_success("20001", t0 - 60)
            app.profiles.record_at_success("20001", t0 - 10)
            ev_after_at = app.profiles.evaluate_at_gate("20001", t0)
            self.assertEqual(ev_after_at.success_60m, 3)
            self.assertLess(ev_after_at.accept_prob, 0.25)

            # 4. 对比高频正常发言群友：正常发言越多，稳态每小时目标 T(u) 略高（对数相关）
            for i in range(15):
                await transport.inject_message(
                    chat_id="group:9200",
                    chat_name="档案测试群",
                    sender_id="20002",
                    sender_name="段子手",
                    content=f"正常聊天内容 {i}",
                )
            ev_talker = app.profiles.evaluate_at_gate("20002", time.time())
            self.assertGreater(ev_talker.target_per_hour, ev_fresh.target_per_hour)

            # 5. 验证改名追踪（alias）+ 工具 update_person_impression / check_person + open_chat 眼熟提示
            await transport.inject_message(
                chat_id="group:9200",
                chat_name="档案测试群",
                sender_id="20001",
                sender_name="原名小张",
                content="大家好",
            )
            await transport.inject_message(
                chat_id="group:9200",
                chat_name="档案测试群",
                sender_id="20001",
                sender_name="刷屏哥",
                content="@你 在吗在吗",
                is_at_bot=True,
            )
            # 先给段子手一个初始印象，验证 open_chat 会附带【眼熟的发言人】
            app.profiles.update_impression("20002", impression="群里活跃气氛担当", familiarity="眼熟")
            ev_before_low_aff = app.profiles.evaluate_at_gate("20001", t0)

            await app.trigger_manual_wake()
            # 等待后台巩固完成并写回 profile_updates
            await app.bus.wait_background_tasks(timeout=3.0)

            tool_outputs = collect_tool_outputs(llm.call_history[:4])
            self.assertIn("【眼熟的发言人】", tool_outputs[0])
            self.assertIn("段子手", tool_outputs[0])
            self.assertIn("已更新对 原名小张（现名：刷屏哥） 的印象", tool_outputs[1])
            self.assertIn("原名小张", tool_outputs[2])
            self.assertIn("老爱无聊刷@没啥干货", tool_outputs[2])

            # 调低好感后，刷屏哥的接受概率比降好感前更低，好感为 -0.30
            prof_spammer = app.db.get_user_profile("20001")
            self.assertIsNotNone(prof_spammer)
            self.assertAlmostEqual(prof_spammer.affinity, -0.30, places=3)
            ev_low_aff = app.profiles.evaluate_at_gate("20001", t0)
            self.assertLess(ev_low_aff.accept_prob, ev_before_low_aff.accept_prob)

            # 正好感提升概率（受 max_at_accept_prob = 0.85 上限保护）
            app.profiles.update_impression("20002", affinity_delta=0.25)
            app.profiles.update_impression("20002", affinity_delta=0.25)
            ev_high_aff = app.profiles.evaluate_at_gate("20002", time.time())
            self.assertGreater(ev_high_aff.accept_prob, 0.50)
            self.assertLessEqual(ev_high_aff.accept_prob, cfg.profiles.max_at_accept_prob)

            # 后台巩固应已顺带更新 20002 的熟络度为“熟络”
            prof_talker = app.db.get_user_profile("20002")
            self.assertEqual(prof_talker.familiarity, "熟络")
            self.assertIn("接梗", prof_talker.impression)

            # 6. 确定性验证 roll_at_acceptance 掷骰边界
            ok_low, _ = app.profiles.roll_at_acceptance("20001", now=t0, rng_value=0.01)
            ok_high, _ = app.profiles.roll_at_acceptance("20001", now=t0, rng_value=0.99)
            self.assertTrue(ok_low)
            self.assertFalse(ok_high)
        finally:
            await app.stop()

        # 7. 验证 export / clear(scope="profiles") / import 无损保留 user_profiles
        backup_json = self._tmp_dir / "profiles_backup.json"
        exp = export_memory_data(cfg, backup_json, fmt="json")
        self.assertGreaterEqual(exp["profiles"], 2)

        removed = clear_memory_data(cfg, scope="profiles")
        self.assertGreaterEqual(removed["user_profiles"], 2)

        imp = await import_memory_data(cfg, backup_json, replace=False)
        self.assertGreaterEqual(imp["profiles"], 2)

        from katbot.store.db import KatBotDB

        db_verify = KatBotDB(cfg.db_path)
        try:
            restored = db_verify.get_user_profile("20001")
            self.assertIsNotNone(restored)
            self.assertEqual(restored.canonical_name, "原名小张")
            self.assertIn("老爱无聊刷@没啥干货", restored.impression)
            self.assertAlmostEqual(restored.affinity, -0.30, places=3)
        finally:
            db_verify.close()

    async def test_first_sight_unique_naming_and_rename_person_core_tool(self) -> None:
        """验证：首次见到 QQ 号硬编码分配全局唯一称呼（含撞名回退与改名稳定识别）、常驻核心工具 rename_person 唯一性校验与按需 Skill 隔离、以及旧库迁移回填。"""
        import sqlite3
        from katbot.store.db import KatBotDB

        # 1. 验证旧版数据库（无 canonical_name 列且存在重名 last_nickname）向前迁移自动回填唯一称呼
        legacy_db_path = self._tmp_dir / "legacy_profiles.db"
        raw_conn = sqlite3.connect(str(legacy_db_path))
        raw_conn.executescript(
            """
            CREATE TABLE chats (chat_id TEXT PRIMARY KEY, chat_type TEXT NOT NULL, name TEXT NOT NULL, last_active_at REAL NOT NULL);
            CREATE TABLE memories (id INTEGER PRIMARY KEY AUTOINCREMENT, scope_type TEXT NOT NULL, scope_id TEXT NOT NULL, category TEXT NOT NULL, content TEXT NOT NULL, keywords TEXT NOT NULL, search_tokens TEXT NOT NULL, importance REAL NOT NULL, confidence REAL NOT NULL, access_count INTEGER NOT NULL, created_at REAL NOT NULL, last_accessed_at REAL NOT NULL, expires_at REAL, status TEXT NOT NULL);
            CREATE TABLE user_profiles (
                user_id TEXT PRIMARY KEY,
                last_nickname TEXT NOT NULL DEFAULT '',
                aliases_json TEXT NOT NULL DEFAULT '[]',
                impression TEXT NOT NULL DEFAULT '',
                familiarity TEXT NOT NULL DEFAULT '陌生',
                affinity REAL NOT NULL DEFAULT 0.0,
                at_attempt_ts_json TEXT NOT NULL DEFAULT '[]',
                at_success_ts_json TEXT NOT NULL DEFAULT '[]',
                updated_at REAL NOT NULL
            );
            INSERT INTO user_profiles(user_id, last_nickname, aliases_json, updated_at) VALUES ('50001', '撞名哥', '["撞名哥"]', 100.0);
            INSERT INTO user_profiles(user_id, last_nickname, aliases_json, updated_at) VALUES ('50002', '撞名哥', '["撞名哥"]', 200.0);
            """
        )
        raw_conn.commit()
        raw_conn.close()

        migrated = KatBotDB(legacy_db_path)
        try:
            p_old1 = migrated.get_user_profile("50001")
            p_old2 = migrated.get_user_profile("50002")
            self.assertEqual(p_old1.canonical_name, "撞名哥")
            self.assertEqual(p_old2.canonical_name, "撞名哥#2")
        finally:
            migrated.close()

        # 2. 验证运行时入站硬编码首次起名（0 LLM 调用）+ 核心 rename_person 工具唯一性校验与按需工具隔离
        llm = MockLLMClient(
            scripted_responses=[
                # Session 1:
                # 1) 打开群聊，看到已硬编码区分开的唯一称呼
                LLMResponse(tool_calls=[ToolCall("n1", "read_chat", {"action": "open", "chat_id": "group:9300"})]),
                # 2) 未加载 casual_games Skill 前直接调用按需工具 roll_or_pick -> 被拦截
                LLMResponse(tool_calls=[ToolCall("n2", "roll_or_pick", {"mode": "coin"})]),
                # 3) 尝试把小明(同名)改成已占用的 "小明" -> 被唯一性校验拒绝
                LLMResponse(
                    tool_calls=[
                        ToolCall("n4", "rename_person", {"name_or_id": "小明(同名)", "new_name": "小明"})
                    ]
                ),
                # 4) 改成新的唯一外号 "熬夜小明" -> 成功
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "n5",
                            "rename_person",
                            {"name_or_id": "小明(同名)", "new_name": "熬夜小明"},
                        )
                    ]
                ),
                # 5) 再次 open_chat，确认消息行已改用新称呼 "熬夜小明"
                LLMResponse(tool_calls=[ToolCall("n6", "read_chat", {"action": "open", "chat_id": "group:9300"})]),
                LLMResponse(
                    tool_calls=[
                        ToolCall("n7", "close_session", {"short_term_memo": "把撞名的小明(同名)改名叫熬夜小明了"})
                    ]
                ),
                # Session 2: 验证 rename_person 常驻可见、roll_or_pick 保持隐藏
                LLMResponse(
                    tool_calls=[
                        ToolCall("n8", "close_session", {"short_term_memo": "下一次醒来检查工具可见性"})
                    ]
                ),
            ]
        )
        app, transport = self._build_app(llm)
        try:
            # v1.11.0：优先取 QQ 个人昵称（而非群名片），昵称撞名优先标注首次见到该用户的群简称
            await transport.inject_message(
                chat_id="group:9300",
                chat_name="同名测试群",
                sender_id="30001",
                sender_name="技术部-明",
                content="我是第一个小明",
                raw={"sender": {"card": "技术部-明", "nickname": "小明"}},
            )
            await transport.inject_message(
                chat_id="group:9300",
                chat_name="同名测试群",
                sender_id="30002",
                sender_name="小明",
                content="我群名片也叫小明但QQ昵称叫大强",
                raw={"sender": {"card": "小明", "nickname": "大强"}},
            )
            await transport.inject_message(
                chat_id="group:9300",
                chat_name="同名测试群",
                sender_id="30003",
                sender_name="小明",
                content="我群名片和QQ昵称全叫小明",
                raw={"sender": {"card": "小明", "nickname": "小明"}},
            )
            # 30001 改了群名片，但唯一固定称呼应保持 "小明" 不漂移
            await transport.inject_message(
                chat_id="group:9300",
                chat_name="同名测试群",
                sender_id="30001",
                sender_name="绝世高手",
                content="我刚改了群名片",
                raw={"sender": {"card": "绝世高手", "nickname": "小明"}},
            )

            # 此时还没启动过任何 Session（0 次 LLM 调用），3 人的唯一固定称呼已全部落盘
            self.assertEqual(len(llm.call_history), 0)
            p1 = app.db.get_user_profile("30001")
            p2 = app.db.get_user_profile("30002")
            p3 = app.db.get_user_profile("30003")
            self.assertEqual(p1.canonical_name, "小明")
            self.assertEqual(p1.last_nickname, "绝世高手")
            self.assertEqual(p2.canonical_name, "大强")
            self.assertEqual(p3.canonical_name, "小明(同名)")

            await app.trigger_manual_wake()

            # 检查 Session 1 暴露的工具列表：rename_person 已并入 Core Tools 常驻可见，按需工具 roll_or_pick 隐藏
            s1_calls = [c for c in llm.call_history if c["role"] == "main"]
            tool_names = lambda call: [t["function"]["name"] for t in (call["tools"] or [])]
            self.assertIn("rename_person", tool_names(s1_calls[0]))
            self.assertNotIn("roll_or_pick", tool_names(s1_calls[0]))

            # Wake 目录里仅列出样板 casual_games Skill
            wake_msg = s1_calls[0]["messages"][1]["content"]
            self.assertIn("casual_games", wake_msg)

            tool_outputs = collect_tool_outputs(s1_calls)
            # open_chat(第1次) 能清晰区分三人，并标出改名后的现名
            self.assertIn("小明（现名：技术部-明）: 我是第一个小明", tool_outputs[0])
            self.assertIn("大强（现名：小明）: 我群名片也叫小明但QQ昵称叫大强", tool_outputs[0])
            self.assertIn("小明(同名)（现名：小明）: 我群名片和QQ昵称全叫小明", tool_outputs[0])
            self.assertIn("小明（现名：绝世高手）: 我刚改了群名片", tool_outputs[0])
            # 未加载 skill 直接调按需工具 roll_or_pick 被拦
            self.assertIn("尚未启用", tool_outputs[1])
            # 改成已被占用的 "小明" 被拒绝
            self.assertIn("已经被另一位群友占用", tool_outputs[2])
            # 改成 "熬夜小明" 成功
            self.assertIn("改为「熬夜小明」", tool_outputs[3])
            # 再次 open_chat 立刻生效，且原名小明(同名)已留在 aliases
            self.assertIn("熬夜小明（现名：小明）: 我群名片和QQ昵称全叫小明", tool_outputs[4])

            p3_after = app.db.get_user_profile("30003")
            self.assertEqual(p3_after.canonical_name, "熬夜小明")
            self.assertIn("小明(同名)", p3_after.aliases)

            # Session 2 醒来后，rename_person 常驻可用、按需工具 roll_or_pick 仍隐藏
            await app.trigger_manual_wake()
            s2_call = [c for c in llm.call_history if c["role"] == "main"][-1]
            self.assertIn("rename_person", tool_names(s2_call))
            self.assertNotIn("roll_or_pick", tool_names(s2_call))
        finally:
            await app.stop()

    async def test_mood_bar_and_roi_expected_value_closed_loops(self) -> None:
        """验证 v1.3.0 心情条与预期性价比 ROI 闭环：session_vibe 驱动心情、@概率分化、红点栏按 ROI 排序、低精力跳过低 ROI 水群。"""
        llm = MockLLMClient(
            scripted_responses=[
                # Session 1: 被有趣群友 @ 醒 -> 进高 ROI 群 -> 开心收尾 (session_vibe='great')
                LLMResponse(tool_calls=[ToolCall("r1", "open_chat", {"chat_id": "group:9801"})]),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "r2",
                            "close_session",
                            {
                                "short_term_memo": "聊得很开心",
                                "session_vibe": "great",
                                "next_mode": "rest",
                            },
                        )
                    ]
                ),
                # Session 2: 被无聊群友 @ 醒 -> 进水群 -> 烦躁收尾 (session_vibe='annoying')
                LLMResponse(tool_calls=[ToolCall("r3", "open_chat", {"chat_id": "group:9802"})]),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "r4",
                            "close_session",
                            {
                                "short_term_memo": "纯水群有点烦",
                                "session_vibe": "annoying",
                                "next_mode": "rest",
                            },
                        )
                    ]
                ),
            ]
        )
        cfg = make_test_config(self._tmp_dir / 'pp_core')
        cfg.data_dir = self._tmp_dir
        cfg.rhythm.sleep_start_hour = 0
        cfg.rhythm.sleep_end_hour = 0
        cfg.energy.hourly_effective_budget = 10_000
        cfg.energy.daily_effective_budget = 60_000
        cfg.energy.weekly_effective_budget = 300_000
        cfg.energy.monthly_effective_budget = 1_000_000
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        try:
            # 1. 注入两个群的消息并跑两轮 Session 建立初步心情与 ROI 样本
            await transport.inject_message(
                chat_id="group:9801",
                chat_name="好玩技术群",
                sender_id="51001",
                sender_name="好玩群友",
                content="分享一个超好玩的开源小玩具",
            )
            await app.trigger_manual_wake(
                reason=WakeReason.AT_BOT,
                summary="被好玩群友@",
                chat_id="group:9801",
                meta={"sender_id": "51001"},
            )
            mood_after_great = app.state.psyche.mood.evaluate()
            self.assertGreater(mood_after_great.score, 60.0)
            self.assertEqual(mood_after_great.last_vibe, "great")

            await transport.inject_message(
                chat_id="group:9802",
                chat_name="纯水摸鱼群",
                sender_id="51002",
                sender_name="复读水友",
                content="1111111",
            )
            await app.trigger_manual_wake(
                reason=WakeReason.AT_BOT,
                summary="被复读水友@",
                chat_id="group:9802",
                meta={"sender_id": "51002"},
            )
            mood_after_annoy = app.state.psyche.mood.evaluate()
            self.assertLess(mood_after_annoy.score, mood_after_great.score)

            # 继续累积几笔强对比样本，拉大两个群/人的 ROI 差异
            now = time.time()
            for _ in range(4):
                app.state.roi.record_outcome(
                    "user:51001", mood_delta=12.0, effective_tokens=2000.0, now=now
                )
                app.state.roi.record_outcome(
                    "group:9801", mood_delta=12.0, effective_tokens=2000.0, now=now
                )
                app.state.roi.record_outcome(
                    "user:51002", mood_delta=-10.0, effective_tokens=12000.0, now=now
                )
                app.state.roi.record_outcome(
                    "group:9802", mood_delta=-10.0, effective_tokens=12000.0, now=now
                )

            # 2. 验证个体 @ 门控已接入 ROI：好玩群友的 F_roi 与最终 accept_prob 显著高于复读水友
            gate_fun = app.state.evaluate_at_gate("51001", now=now)
            gate_bore = app.state.evaluate_at_gate("51002", now=now)
            self.assertGreater(gate_fun.roi_factor, 1.0)
            self.assertLess(gate_bore.roi_factor, 1.0)
            self.assertGreater(gate_fun.accept_prob, gate_bore.accept_prob)

            # 3. 两个群同时出现未读（水群甚至未读更多）-> 红点栏按 ROI 排序应把高 ROI 好玩群排在前面
            for i in range(4):
                await transport.inject_message(
                    chat_id="group:9802",
                    chat_name="纯水摸鱼群",
                    sender_id="51002",
                    sender_name="复读水友",
                    content=f"刷屏 {i}",
                )
            await transport.inject_message(
                chat_id="group:9801",
                chat_name="好玩技术群",
                sender_id="51001",
                sender_name="好玩群友",
                content="又有新点子",
            )
            ranked = app.state.rank_unreads_for_wake(app.db.get_unread_summaries(), now=now)
            self.assertEqual(ranked[0][0].chat_id, "group:9801")
            self.assertIn("有意思", ranked[0][1].vibe_tag)
            self.assertEqual(ranked[1][0].chat_id, "group:9802")

            # 4. 满足蓄水门槛时心跳优先选中高 ROI 好玩群
            for i in range(3):
                await transport.inject_message(
                    chat_id="group:9801",
                    chat_name="好玩技术群",
                    sender_id="51001",
                    sender_name="好玩群友",
                    content=f"有趣讨论 {i}",
                )
            should_wake_high, reason_high, top_chat = app.state.should_wake_for_heartbeat(
                app.db.get_unread_summaries(), now=now
            )
            self.assertTrue(should_wake_high)
            self.assertIn("roi_pass", reason_high)
            self.assertIsNotNone(top_chat)
            self.assertEqual(top_chat.chat_id, "group:9801")

            # 5. 验证心情随时间向 50 自然回归
            app.state.psyche.mood.apply_delta(30.0, vibe="great", now=now)
            score_peak = app.state.psyche.mood.evaluate(now).score
            score_later = app.state.psyche.mood.evaluate(now + 4 * 3600).score
            self.assertLess(abs(score_later - 50.0), abs(score_peak - 50.0))
        finally:
            await app.stop()

    async def test_proactive_topic_initiation_and_guards(self) -> None:
        """验证 v1.5.0 主动挑起话题：与精力/心情/群点入及@频次正相关、静默与防独白护栏、触发唤醒附带双随机联想。"""
        from katbot.store.models import Message, WakeSignal

        cfg = make_test_config(self._tmp_dir / 'pp_core')
        cfg.data_dir = self._tmp_dir / "proactive_topic"
        cfg.energy.proactive_enabled = True
        cfg.energy.proactive_target_per_day = 2.0
        cfg.energy.proactive_min_cooldown_hours = 3.0
        cfg.energy.proactive_quiet_min_minutes = 15.0
        cfg.energy.proactive_self_monologue_cooldown_hours = 8.0

        transport = MockTransport()
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(
                    content="看看群里聊什么",
                    tool_calls=[
                        ToolCall(
                            id="tc1",
                            name="close_session",
                            arguments={"short_term_memo": "先潜水", "session_vibe": "neutral"},
                        )
                    ],
                )
            ]
        )
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            now = time.time()
            # 准备 3 个活跃群：
            # group:hot —— 40 分钟前群友发过话，且 Bot 常点入常回应 @（应为高权重候选）
            # group:recent —— 3 分钟前刚有人说话（<15m 应被静默护栏跳过）
            # group:mono —— 2 小时前最后一句是 Bot 自己发的（<8h 应被防独白护栏跳过）
            app.db.append_message(
                Message(
                    chat_id="group:hot",
                    chat_type="group",
                    sender_id="1001",
                    sender_name="阿强",
                    content="今天天气不错",
                    created_at=now - 2400.0,
                ),
                chat_name="热聊群",
            )
            app.db.append_message(
                Message(
                    chat_id="group:recent",
                    chat_type="group",
                    sender_id="1002",
                    sender_name="小红",
                    content="刚刚还在聊呢",
                    created_at=now - 180.0,
                ),
                chat_name="刚聊完群",
            )
            app.db.append_message(
                Message(
                    chat_id="group:mono",
                    chat_type="group",
                    sender_id=cfg.bot.self_id,
                    sender_name=cfg.bot.name,
                    content="我刚说完没人接",
                    is_self=True,
                    created_at=now - 7200.0,
                ),
                chat_name="冷场独白群",
            )
            # 全部标为已读（无未读）
            for cid in ("group:hot", "group:recent", "group:mono"):
                app.db.advance_read_cursor(cid, app.db.get_latest_seq(cid))

            # 先评估一次基准权重
            ev_base = app.state.evaluate_proactive(now)
            self.assertTrue(ev_base.eligible)
            cand_ids = [c.chat_id for c in ev_base.candidates]
            self.assertEqual(cand_ids, ["group:hot"])
            base_rate = ev_base.effective_per_day
            base_weight = ev_base.candidates[0].weight

            # 提高群点入、群 @ 响应与心情 -> 权重与触发速率严格正相关上升
            for k in range(4):
                app.state.record_chat_visit("group:hot", now=now - (k + 1) * 300.0)
                app.state.record_chat_at_response("group:hot", now=now - (k + 1) * 300.0)
            app.state.psyche.mood.apply_delta(30.0, vibe="great", now=now)
            ev_boosted = app.state.evaluate_proactive(now)
            self.assertGreater(ev_boosted.candidates[0].weight, base_weight)
            self.assertGreater(ev_boosted.effective_per_day, base_rate)

            # 写入 3 条长期记忆用于验证 PROACTIVE_TOPIC 唤醒会附带 >=2 条随机联想
            for i in range(3):
                await app.state.long_term.anote_impression(
                    content=f"有趣的小记忆片段 #{i + 1}",
                    scope_type="group",
                    scope_id="group:hot",
                    category="episode",
                    keywords=f"记忆{i}",
                    importance=0.8,
                )

            # 掷骰命中（rng_value=0.0 必中）
            cand, _ev, prob = app.state.maybe_trigger_proactive_topic(
                elapsed_sec=600.0, now=now, rng_value=0.0
            )
            self.assertIsNotNone(cand)
            assert cand is not None
            self.assertEqual(cand.chat_id, "group:hot")
            self.assertGreater(prob, 0.0)

            # 触发后立即可见冷却拦截（<3h 不允许连续再触发）
            ev_after = app.state.evaluate_proactive(now + 60.0)
            self.assertFalse(ev_after.eligible)
            self.assertTrue(ev_after.reason.startswith("cooldown"))

            # 验证 PROACTIVE_TOPIC 唤醒快照附带 >=2 条随机联想与反尬聊引导
            sig = WakeSignal(
                reason=WakeReason.PROACTIVE_TOPIC,
                priority=15,
                chat_id="group:hot",
                summary="想进热聊群冒个泡",
            )
            snap = app.state.build_wake_snapshot(sig, now=now)
            self.assertGreaterEqual(len(snap.serendipity_sparks), 2)
            obs = app.context_builder.build_wake_observation(sig)
            self.assertIn("冒个泡", obs)
            self.assertIn("不要强行尬聊" if "不要强行尬聊" in obs else "别强行尬聊", obs)
        finally:
            await app.stop()

    async def test_mood_deadband_adaptive_controller_webui_and_backup(self) -> None:
        """验证心情与精力自适应控制器、WebUI 重置与状态包往返。"""

        cfg = make_test_config(self._tmp_dir / 'pp_core')
        cfg.data_dir = self._tmp_dir / "dual_deadband"
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0
        cfg.energy.monthly_effective_budget = 15_000_000
        cfg.energy.mood_deadband_low = 30.0
        cfg.energy.mood_deadband_high = 70.0
        cfg.energy.mood_adapt_rate = 0.12
        cfg.energy.energy_deadband_low = 0.35
        cfg.energy.energy_deadband_high = 0.78
        cfg.energy.energy_adapt_rate = 0.10

        transport = MockTransport()
        llm = MockLLMClient(scripted_responses=[])
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            t0 = 1_760_000_000.0

            # 1. 心情死区内 [30, 70] 严格零梯度：pos_gain/neg_gain/delta_bias 保持 1.0 / 1.0 / 0.0
            m1 = app.state.psyche.mood.apply_delta(5.0, vibe="fun", now=t0)
            self.assertEqual(m1.deadband_zone, "normal")
            self.assertEqual(m1.pos_gain, 1.0)
            self.assertEqual(m1.neg_gain, 1.0)
            self.assertEqual(m1.delta_bias, 0.0)

            # 2. 长期持续高心情（>70）：触发负反馈 -> pos_gain 下降、neg_gain 上升、delta_bias 为负
            app.db.set_state(
                "mood",
                {
                    "score": 92.0,
                    "last_vibe": "great",
                    "updated_at": t0,
                    "long_ema": 82.0,
                    "pos_gain": 1.0,
                    "neg_gain": 1.0,
                    "delta_bias": 0.0,
                },
            )
            m_high = app.state.psyche.mood.sample_long_term(now=t0 + 3600.0)
            self.assertEqual(m_high.deadband_zone, "high")
            self.assertLess(m_high.pos_gain, 1.0)
            self.assertGreater(m_high.neg_gain, 1.0)
            self.assertLess(m_high.delta_bias, 0.0)

            # 3. 长期持续低心情（<30）：触发负反馈 -> pos_gain 上升、neg_gain 下降、delta_bias 为正
            app.db.set_state(
                "mood",
                {
                    "score": 12.0,
                    "last_vibe": "awkward",
                    "updated_at": t0 + 3600.0,
                    "long_ema": 18.0,
                    "pos_gain": 1.0,
                    "neg_gain": 1.0,
                    "delta_bias": 0.0,
                },
            )
            m_low = app.state.psyche.mood.sample_long_term(now=t0 + 7200.0)
            self.assertEqual(m_low.deadband_zone, "low")
            self.assertGreater(m_low.pos_gain, 1.0)
            self.assertLess(m_low.neg_gain, 1.0)
            self.assertGreater(m_low.delta_bias, 0.0)

            # 4. 预算规划器正常区 vs 预算收紧区（消耗 85% 本月总额后 month_health 显著收紧）
            e_mid = app.state.psyche.energy_engine.evaluate(t0)
            self.assertEqual(e_mid.operating_regime, "budget_abundant")
            now_cur = time.time()
            app.state.psyche.energy_engine.record_usage(
                role="main",
                model="test",
                prompt_tokens=int(cfg.energy.monthly_effective_budget * 0.96),
                now=now_cur,
            )
            e_tight = app.state.psyche.energy_engine.evaluate(now_cur + 5.0)
            self.assertEqual(e_tight.operating_regime, "budget_constrained")

            # 5. 状态包导出并还原 rhythm_planner / cost_variants / proactive_state / mood
            app.state.record_chat_visit("group:1234", now=t0)
            async with InProcessWebUIClient(app) as client:
                ov = (await client.get("/api/overview")).json()
                self.assertIn("rhythm_plan", ov)
                self.assertIn("proactive", ov)
                self.assertGreater(ov["psyche"]["mood"]["pos_gain"], 1.0)

                bundle = (await client.get("/api/state/export", params={"fmt": "json"})).json()
                self.assertIn("rhythm_planner", bundle["psyche"])
                self.assertIn("cost_variants", bundle["psyche"])
                self.assertIsNotNone(bundle["psyche"]["proactive_state"])

                # 6. WebUI 一键重置自适应系数与校准器
                r_rst = await client.post("/api/state/reset_adaptive", json={})
                self.assertEqual(r_rst.status_code, 200)
                rst_data = r_rst.json()
                self.assertEqual(rst_data["mood"]["pos_gain"], 1.0)
                self.assertEqual(rst_data["mood"]["delta_bias"], 0.0)

                # 7. 再通过 WebUI /api/state/import 覆盖导入，确认状态无损恢复
                r_imp = await client.post(
                    "/api/state/import", json={"bundle": bundle, "replace": True}
                )
                self.assertEqual(r_imp.status_code, 200)
                self.assertGreater(app.state.psyche.mood.evaluate().pos_gain, 1.0)
        finally:
            await app.stop()

    async def test_3_nickname_first_group_disambiguation_and_rename_safe_person_tags(self) -> None:
        """验证 QQ 昵称优先、重名附初识群简称/私聊标注、多人物标签改名零滞后同步、以及 0-Embedding 醒来人物直查。"""
        cfg = make_test_config(self._tmp_dir / 'pp_t3')
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            # 1. 第一个阿杰：群名片是 "技术部-杰"，QQ 昵称是 "阿杰" -> 取 QQ 昵称 "阿杰"
            await transport.inject_message(
                chat_id="group:301",
                chat_name="游戏俱乐部群",
                sender_id="5001",
                sender_name="技术部-杰",
                content="晚上打本吗",
                raw={"sender": {"card": "技术部-杰", "nickname": "阿杰"}},
            )
            # 2. 第二个阿杰：来自另一群 "开源技术交流群" -> 重名标初识群简称 "阿杰(开源技术)"
            await transport.inject_message(
                chat_id="group:302",
                chat_name="开源技术交流群",
                sender_id="5002",
                sender_name="摸鱼王",
                content="Python 3.14 发布了",
                raw={"sender": {"card": "摸鱼王", "nickname": "阿杰"}},
            )
            # 3. 第三个阿杰：首次出现在私聊 -> "阿杰(私聊)"
            await transport.inject_message(
                chat_id="private:5003",
                chat_name="阿杰",
                sender_id="5003",
                sender_name="阿杰",
                content="私聊问个事",
                raw={"sender": {"card": "", "nickname": "阿杰"}},
            )

            p1 = app.db.get_user_profile("5001")
            p2 = app.db.get_user_profile("5002")
            p3 = app.db.get_user_profile("5003")
            self.assertEqual(p1.canonical_name, "阿杰")
            self.assertEqual(p1.first_seen_chat_name, "游戏俱乐部群")
            self.assertEqual(p2.canonical_name, "阿杰(开源技术)")
            self.assertEqual(p2.first_seen_chat_name, "开源技术交流群")
            self.assertEqual(p3.canonical_name, "阿杰(私聊)")
            self.assertEqual(p3.first_seen_chat_name, "私聊")

            # 4. 写入一条绑定双人物标签的长期记忆 & 中期记忆
            mem = app.state.long_term.note_impression(
                content="两人约好一起重构 Rust CLI 工具",
                scope_type="group",
                scope_id="302",
                category="episode",
                person_ids=["5001", "5002"],
            )
            app.state.plans.add_note(
                "阿杰推荐了一款机械键盘",
                priority="high",
                people=["5001"],
                chat_id="group:301",
            )

            # 5. 通过 rename_person 给 5001 改名为 "熬夜杰" -> 长期记忆与中期记忆展示自动同步为 @熬夜杰
            ok, _msg, _prof = app.state.people.rename_person("阿杰", "熬夜杰")
            self.assertTrue(ok)

            # 0-Embedding 醒来快照应直接查出 5001 绑定的长期记忆，且自动显示最新称呼 @熬夜杰
            obs = await app.context_builder.build_wake_observation_async(
                WakeSignal(reason=WakeReason.AT_BOT, priority=50, chat_id="group:301", meta={"sender_id": "5001"})
            )
            self.assertIn("@熬夜杰", obs)
            self.assertIn("Rust CLI 工具", obs)
            self.assertIn("机械键盘", obs)

            # check_person 已并入 Core Tools，同时展示初识来源、关联中期池条目与锚定长期记忆
            ctx = ToolExecutionContext(session_id="s_chk", focus_chat_id="group:301")
            card = await app.broker.execute("check_person", {"name_or_id": "熬夜杰"}, ctx)
            self.assertIn("初识来源：游戏俱乐部群", card)
            self.assertIn("机械键盘", card)
            self.assertIn("Rust CLI 工具", card)
            self.assertEqual(app.db.get_memory(mem.id).person_ids, ["5001", "5002"])

            # 状态包完整往返 person_ids、first_seen_chat_name 与中期池优先级
            bundle = export_state_bundle_dict(cfg, include_inactive=True, db=app.db)
            cfg2 = make_test_config(self._tmp_dir / "t3_import")
            await import_state_bundle_dict(cfg2, bundle, replace=True)
            app2 = KatBotApp(cfg2, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
            try:
                p1_imp = app2.db.get_user_profile("5001")
                self.assertEqual(p1_imp.first_seen_chat_name, "游戏俱乐部群")
                mems_imp = app2.db.list_memories_by_person("5001")
                self.assertEqual(len(mems_imp), 1)
                self.assertEqual(set(mems_imp[0].person_ids), {"5001", "5002"})
                plans_imp = app2.state.plans.list_pending()
                self.assertEqual(plans_imp[0].person_ids, ["5001"])
                self.assertEqual(plans_imp[0].priority_tier, "high")
            finally:
                await app2.stop()
        finally:
            await app.stop()

    async def test_mood_adaptive_controller_analytic_ema_and_zero_dt(self) -> None:
        """验证心情自适应控制器精确解析 EMA（200h 闲置回归基线）与同时间戳不重复步进。"""
        cfg = make_test_config(self._tmp_dir / "mood_math")
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            t0 = 1_760_000_000.0
            mood = app.state.psyche.mood
            ema_after_200h = mood._evolve_ema(
                prev_ema=50.0, prev_score=95.0, cur_score=50.0, dt_hours=200.0
            )
            self.assertLess(ema_after_200h, 55.0)

            app.db.set_state(
                "mood",
                {
                    "score": 92.0,
                    "last_vibe": "great",
                    "updated_at": t0,
                    "long_ema": 85.0,
                    "pos_gain": 1.0,
                    "neg_gain": 1.0,
                    "delta_bias": 0.0,
                },
            )
            m1 = mood.sample_long_term(now=t0 + 3600.0)
            m2 = mood.sample_long_term(now=t0 + 3600.0)
            self.assertEqual(m1.pos_gain, m2.pos_gain)
            self.assertEqual(m1.delta_bias, m2.delta_bias)
        finally:
            await app.stop()

if __name__ == "__main__":
    unittest.main()
