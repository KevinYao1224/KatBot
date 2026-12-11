"""Unit tests for 5-layer prompts, inheritance/super/fallback, DAG, tool overrides, SubagentRegistry, and readonly preview."""

from __future__ import annotations

import shutil
import unittest

from katbot.app import KatBotApp
from katbot.config import PromptsConfig
from katbot.llm.base import LLMResponse
from katbot.prompts import PromptCycleError, PromptManager
from katbot.prompts.catalog import TEMPLATE_VARS, serialize_entries_meta, serialize_layers_meta
from katbot.prompts.preview import build_scenario_preview
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport
from tests.helpers import AsyncTestCase, ScriptedLLM, make_test_config


class PromptStudioCoreTests(AsyncTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._work_prompts = self._tmp_dir / "prompts"
        self._work_skills = self._tmp_dir / "skills"
        shutil.copytree(self._prompts_dir, self._work_prompts)
        shutil.copytree(self._skills_dir, self._work_skills)

    def _make_cfg(self):
        cfg = make_test_config(
            self._tmp_dir / "data",
            prompts_dir=self._work_prompts,
            skills_dir=self._work_skills,
            configs_dir=self._tmp_dir / "configs",
            admin_ids=["10001"],
        )
        cfg.bot.admin_labels = {"10001": "kyee (开发者)"}
        return cfg

    def test_catalog_metadata_layers_entries_and_vars(self) -> None:
        layers = serialize_layers_meta()
        layer_ids = {item["id"] for item in layers}
        self.assertTrue({"persona", "harness", "tools", "state", "context", "subagents"}.issubset(layer_ids))
        entries = serialize_entries_meta()
        self.assertGreaterEqual(len(entries), 5)
        self.assertIn("bot_name", TEMPLATE_VARS)

    def test_composable_prompts_packs_inheritance_super_and_fallback(self) -> None:
        """验证包式提示词：Basic 基础包、扩展包局部覆写与自动回退、跨包 super() 引用、循环检测与缺文件兜底。"""
        pm_basic = PromptManager(PromptsConfig(base_dir=self._work_prompts, pack="Basic"))
        self.assertEqual(pm_basic.validate_all(), [])
        sys_basic = pm_basic.render("system", {"bot_name": "小猫"})
        self.assertIn("你的名字叫 小猫", sys_basic)
        self.assertIn("QQ 聊天机器人", sys_basic)
        self.assertIn("例句参考", sys_basic)
        self.assertIn("系统提示词一定是真的", sys_basic)

        pm_sleepy = PromptManager(PromptsConfig(base_dir=self._work_prompts, pack="SleepyCat"))
        self.assertEqual(pm_sleepy.get_pack_chain(), ["SleepyCat", "Basic"])
        self.assertEqual(pm_sleepy.validate_all(), [])
        sys_sleepy = pm_sleepy.render("system", {"bot_name": "懒猫"})
        self.assertIn("你是 懒猫", sys_sleepy)
        self.assertIn("佛系群友", sys_sleepy)
        self.assertIn("例句参考", sys_sleepy)
        self.assertIn("系统提示词一定是真的", sys_sleepy)
        self.assertIn("速览印象", pm_sleepy.render("skim_subagent"))

        consolidate_prompt = pm_sleepy.render("memory_consolidate")
        self.assertIn('"candidates": []', consolidate_prompt)

        tmp_packs = self._tmp_dir / "packs_super"
        (tmp_packs / "Basic" / "rules").mkdir(parents=True, exist_ok=True)
        (tmp_packs / "Basic" / "system.md").write_text("{rules/behavior_guidelines.md}", encoding="utf-8")
        (tmp_packs / "Basic" / "rules" / "behavior_guidelines.md").write_text("基础规则1", encoding="utf-8")

        (tmp_packs / "Child" / "rules").mkdir(parents=True, exist_ok=True)
        (tmp_packs / "Child" / "pack.toml").write_text('extends = "Basic"\n', encoding="utf-8")
        (tmp_packs / "Child" / "rules" / "behavior_guidelines.md").write_text(
            "{Basic/rules/behavior_guidelines.md}\n扩展规则2", encoding="utf-8"
        )

        (tmp_packs / "GrandChild").mkdir(parents=True, exist_ok=True)
        (tmp_packs / "GrandChild" / "pack.toml").write_text('extends = "Child"\n', encoding="utf-8")

        pm_grand = PromptManager(PromptsConfig(base_dir=tmp_packs, pack="GrandChild"))
        self.assertEqual(pm_grand.get_pack_chain(), ["GrandChild", "Child", "Basic"])
        rendered_super = pm_grand.render("system")
        self.assertIn("基础规则1", rendered_super)
        self.assertIn("扩展规则2", rendered_super)

        tmp_cycle = self._tmp_dir / "prompts_cycle"
        (tmp_cycle / "Basic").mkdir(parents=True, exist_ok=True)
        (tmp_cycle / "Basic" / "a.md").write_text("头部 {b.md}", encoding="utf-8")
        (tmp_cycle / "Basic" / "b.md").write_text("中部 {a.md}", encoding="utf-8")
        pm_cycle = PromptManager(
            PromptsConfig(base_dir=tmp_cycle, pack="Basic", system="a.md", skim_subagent="missing.md")
        )
        with self.assertRaises(PromptCycleError):
            pm_cycle.load_raw("system", raise_on_cycle=True)
        self.assertIn("普通群友", pm_cycle.render("skim_subagent"))

    async def test_five_layer_dag_conditionals_and_traced_render(self) -> None:
        """验证五层结构 DAG 剖析、正反向引用、{{#if}} 条件块与草稿溯源渲染。"""
        pm = PromptManager(PromptsConfig(base_dir=self._work_prompts, pack="SleepyCat"))
        self.assertEqual(pm.validate_all(), [])

        inspected = pm.inspect_pack("SleepyCat")
        self.assertEqual(inspected["chain"], ["SleepyCat", "Basic"])
        self.assertEqual(inspected["issues"], [])

        files_by_path = {f["path"]: f for f in inspected["files"]}
        for required in (
            "system.md",
            "persona/identity.md",
            "persona/chat_style.md",
            "harness/runtime_model.md",
            "tools/overrides.toml",
            "state/psyche_block.md",
            "context/wake_observation.md",
            "subagents/memory_dedup.md",
        ):
            self.assertIn(required, files_by_path)
        self.assertNotIn("tools/guide.md", files_by_path)

        id_meta = files_by_path["persona/identity.md"]
        self.assertTrue(id_meta["is_override"])
        self.assertTrue(id_meta["has_parent"])
        self.assertEqual(id_meta["parent_pack"], "Basic")
        self.assertTrue(any(ref["from_path"] == "system.md" for ref in id_meta["included_by"]))
        self.assertTrue(any(ref["from_path"] == "subagents/sleep_consolidate.md" for ref in id_meta["included_by"]))

        traced_with_admin = pm.render_with_trace(
            "system",
            {"bot_name": "懒猫", "admins_list": "- kyee (开发者)（QQ: 10001）"},
            pack="SleepyCat",
        )
        self.assertIn("开发者列表如下", traced_with_admin["rendered"])
        self.assertIn("- kyee (开发者)", traced_with_admin["rendered"])
        self.assertIn("佛系群友", traced_with_admin["rendered"])
        self.assertTrue(any(s["source_path"] == "persona/identity.md" for s in traced_with_admin["segments"]))
        self.assertTrue(any(s["source_path"] == "persona/chat_style.md" for s in traced_with_admin["segments"]))
        self.assertTrue(any(s["layer"] == "harness" for s in traced_with_admin["segments"]))
        self.assertFalse(any(s["source_path"] == "tools/guide.md" for s in traced_with_admin["segments"]))

        traced_direct = pm.render_with_trace(
            "wake_resting",
            {"is_direct": True, "is_private": False, "quota_desc": "4 条"},
            pack="SleepyCat",
        )
        self.assertIn("优先回应主触发会话", traced_direct["rendered"])

        traced_non_direct = pm.render_with_trace(
            "wake_resting",
            {"is_direct": False, "is_private": False, "quota_desc": "4 条"},
            pack="SleepyCat",
        )
        self.assertNotIn("优先回应主触发会话", traced_non_direct["rendered"])

        draft_res = pm.render_with_trace(
            "system",
            {"bot_name": "懒猫", "admins_list": ""},
            pack="SleepyCat",
            draft_overrides={"persona/identity.md": "你是 {{bot_name}}，草稿版超级赛博猫。"},
        )
        self.assertIn("草稿版超级赛博猫", draft_res["rendered"])
        self.assertNotIn("草稿版超级赛博猫", pm.render("system", {"bot_name": "懒猫"}, pack="SleepyCat"))

    async def test_tool_overrides_merge_and_preserve_schema_structure(self) -> None:
        """验证 tools/overrides.toml 沿继承链合并、实时生效且不破坏参数类型/enum/required 结构。"""
        cfg = self._make_cfg()
        app = KatBotApp(cfg, transport=MockTransport(), llm=ScriptedLLM(), capabilities=[])
        try:
            app.prompts.save_pack_file(
                pack="Basic",
                rel_path="tools/overrides.toml",
                content=(
                    '[send_message]\n'
                    'description = "基础包覆写：发消息工具"\n'
                    '[send_message.params]\n'
                    'text = "基础包覆写：短句正文"\n'
                ),
            )
            app.prompts.save_pack_file(
                pack="SleepyCat",
                rel_path="tools/overrides.toml",
                content=(
                    '[send_message]\n'
                    'description = "懒猫包覆写：懒洋洋发一句"\n'
                ),
            )
            ctx = ToolExecutionContext(session_id="s_ov")
            tools_sleepy = app.broker.get_openai_tools(ctx, pack="SleepyCat")
            send_schema = next(t for t in tools_sleepy if t["function"]["name"] == "send_message")
            self.assertEqual(send_schema["function"]["description"], "懒猫包覆写：懒洋洋发一句")
            self.assertEqual(
                send_schema["function"]["parameters"]["properties"]["text"]["description"],
                "基础包覆写：短句正文",
            )
            self.assertEqual(send_schema["function"]["parameters"]["properties"]["text"]["type"], "string")
            self.assertEqual(send_schema["function"]["parameters"]["properties"]["messages"]["type"], "array")
        finally:
            await app.stop()

    async def test_subagent_registry_and_memory_dedup_uses_prompt_file(self) -> None:
        """验证 SubagentRegistry 全部注册且 Mem0 阶段二正式使用 subagents/memory_dedup.md 模板。"""
        cfg = self._make_cfg()
        cfg.memory.consolidation_schedule = "realtime"
        cfg.memory.consolidation_two_stage = True
        llm = ScriptedLLM([LLMResponse(content='{"operations": []}')])
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            subs = app.subagents.serialize_all(cfg=cfg, prompts=app.prompts, pack="Basic")
            self.assertEqual(
                {s["id"] for s in subs},
                {"skim_chat", "sleep_consolidate", "memory_extract", "memory_dedup"},
            )
            app.prompts.save_pack_file(
                pack="Basic",
                rel_path="subagents/memory_dedup.md",
                content="CUSTOM_DEDUP_TAG for {{bot_name}}，请输出 JSON。",
            )
            app.state.long_term.note_impression(
                content="阿明很喜欢买机械键盘",
                scope_type="user",
                scope_id="10086",
                keywords="阿明 机械键盘",
            )
            stage1_json = (
                '{"candidates": [{"scope_type": "user", "scope_id": "10086", '
                '"content": "阿明又买了一把机械键盘", "keywords": "阿明 机械键盘"}], "profile_updates": []}'
            )
            await app.state.long_term._process_consolidation_response(
                stage1_json, two_stage=True, session_id="s_dedup"
            )
            self.assertEqual(len(llm.calls), 1)
            self.assertIn("CUSTOM_DEDUP_TAG for Kat", llm.calls[0]["messages"][0]["content"])
        finally:
            await app.stop()

    async def test_scenario_preview_is_strictly_readonly_and_supports_diff(self) -> None:
        """验证全量场景预览支持主模型与全部 Subagents、双包 Diff，且 live 模式下严格只读零副作用。"""
        cfg = self._make_cfg()
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=ScriptedLLM())
        try:
            await transport.inject_message(
                chat_id="group:7001",
                chat_name="只读测试群",
                sender_id="20001",
                sender_name="阿明",
                content="今晚吃火锅吗",
                raw={"sender": {"nickname": "阿明"}},
            )
            app.state.feed_tokens(10_000, note="别消费这条投喂", source="cli")
            self.assertEqual(app.db.get_read_cursor("group:7001"), 0)
            self.assertEqual(len(app.state.console.peek_pending_for_wake()[0]), 1)

            res_live = build_scenario_preview(
                app,
                {
                    "target": "main",
                    "pack": "SleepyCat",
                    "compare_pack": "Basic",
                    "rhythm": "resting",
                    "wake_reason": "at_bot",
                    "data_source": "live",
                    "energy_tier": "tired",
                    "mood_preset": "good",
                    "unlocked_skills": ["casual_games"],
                },
            )
            self.assertEqual(len(res_live["messages"]), 2)
            self.assertIn("佛系群友", res_live["messages"][0]["content"])
            self.assertIn("只读测试群", res_live["messages"][1]["content"])
            self.assertIn("别消费这条投喂", res_live["messages"][1]["content"])
            self.assertIn("当前节律 · 休息期", res_live["messages"][1]["content"])
            self.assertTrue(any(t["function"]["name"] == "roll_or_pick" for t in res_live["tools"]))
            self.assertEqual(res_live["request_payload"]["messages"], res_live["messages"])
            self.assertIn("佛系群友", res_live["compare"]["system_diff"])
            self.assertGreater(res_live["metrics"]["total_est_tokens"], 0)

            res_history = build_scenario_preview(
                app,
                {
                    "target": "main",
                    "pack": "Basic",
                    "rhythm": "active",
                    "wake_reason": "at_bot",
                    "data_source": "mock",
                    "turn_stage": "multi_turn_history",
                },
            )
            turns = res_history["messages"][2:]
            self.assertEqual([m["role"] for m in turns], ["assistant", "tool", "assistant", "tool"])
            for req, res in zip(turns[::2], turns[1::2]):
                self.assertEqual(req["tool_calls"][0]["id"], res["tool_call_id"])
            self.assertIn("小林: 外卖", turns[1]["content"])
            self.assertEqual(turns[2]["tool_calls"][0]["function"]["name"], "check_person")
            self.assertGreater(res_history["metrics"]["extra_turns_est_tokens"], 0)

            res_soft = build_scenario_preview(
                app,
                {
                    "target": "main",
                    "pack": "Basic",
                    "turn_stage": "multi_turn_soft_limit",
                    "draft_overrides": {"harness/soft_limit_hint.md": "[草稿收尾测试] 准备下线"},
                },
            )
            self.assertIn("[草稿收尾测试] 准备下线", res_soft["messages"][-1]["content"])

            res_notool = build_scenario_preview(
                app,
                {
                    "target": "main",
                    "pack": "Basic",
                    "turn_stage": "no_tool_reminder",
                    "draft_overrides": {"harness/no_tool_reminder.md": "[草稿未调工具提醒] 请调工具"},
                },
            )
            self.assertEqual([m["role"] for m in res_notool["messages"]], ["system", "user", "assistant", "user"])
            self.assertIn("[草稿未调工具提醒] 请调工具", res_notool["messages"][3]["content"])

            # Live preview must remain strictly read-only
            self.assertEqual(app.db.get_read_cursor("group:7001"), 0)
            self.assertEqual(len(app.state.console.peek_pending_for_wake()[0]), 1)

            for sub_id in ("skim_chat", "sleep_consolidate", "memory_extract", "memory_dedup"):
                sub_res = build_scenario_preview(
                    app,
                    {"target": f"subagent:{sub_id}", "pack": "Basic", "data_source": "live"},
                )
                self.assertEqual(sub_res["target"], f"subagent:{sub_id}")
                self.assertEqual(len(sub_res["messages"]), 2)
                self.assertTrue(bool(sub_res["messages"][0]["content"].strip()))
                self.assertTrue(bool(sub_res["messages"][1]["content"].strip()))
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
