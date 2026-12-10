"""五层提示词体系、SubagentRegistry、工具覆写与 Prompt Studio 场景预览后端测试。"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

import httpx

from katbot.app import KatBotApp
from katbot.config import KatBotConfig, PromptsConfig
from katbot.llm.base import BaseLLMClient, LLMResponse
from katbot.prompts import PromptManager
from katbot.prompts.preview import build_scenario_preview
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport


class _CaptureLLM(BaseLLMClient):
    def __init__(self, replies: list[str] | None = None) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []
        self._replies = list(replies or ['{"operations": []}'])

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
        self.calls.append({"role": role, "messages": messages, "tools": tools})
        idx = min(len(self.calls) - 1, len(self._replies) - 1)
        return LLMResponse(content=self._replies[idx], finish_reason="stop")


class TestPromptStudioStage1(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="katbot_ps_stage1_"))
        self._repo_root = Path(__file__).resolve().parent.parent
        self._prompts_dir = self._tmp_dir / "prompts"
        self._skills_dir = self._tmp_dir / "skills"
        shutil.copytree(self._repo_root / "prompts", self._prompts_dir)
        shutil.copytree(self._repo_root / "skills", self._skills_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _make_cfg(self, *, webui: bool = False) -> KatBotConfig:
        cfg = KatBotConfig()
        cfg.data_dir = self._tmp_dir / "data"
        cfg.prompts.base_dir = self._prompts_dir
        cfg.prompts.pack = "Basic"
        cfg.skills_dir = self._skills_dir
        cfg.configs_dir = self._tmp_dir / "configs"
        cfg.bot.self_id = "999999"
        cfg.bot.name = "Kat"
        cfg.bot.admin_ids = ["10001"]
        cfg.bot.admin_labels = {"10001": "kyee (开发者)"}
        cfg.transport.send_interval_min_sec = 0.0
        cfg.transport.send_interval_max_sec = 0.0
        cfg.webui.enabled = webui
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0
        return cfg

    async def test_1_five_layer_dag_conditionals_and_traced_render(self) -> None:
        """验证五层结构 DAG 剖析、正反向引用、{{#if}} 条件块与草稿溯源渲染。"""
        from katbot import __version__

        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (1, 15, 0))
        pm = PromptManager(PromptsConfig(base_dir=self._prompts_dir, pack="SleepyCat"))
        self.assertEqual(pm.validate_all(), [])

        inspected = pm.inspect_pack("SleepyCat")
        self.assertEqual(inspected["chain"], ["SleepyCat", "Basic"])
        self.assertEqual(inspected["issues"], [])

        files_by_path = {f["path"]: f for f in inspected["files"]}
        self.assertIn("system.md", files_by_path)
        self.assertIn("persona/identity.md", files_by_path)
        self.assertIn("persona/chat_style.md", files_by_path)
        self.assertIn("harness/runtime_model.md", files_by_path)
        self.assertNotIn("tools/guide.md", files_by_path)
        self.assertIn("tools/overrides.toml", files_by_path)
        self.assertIn("state/psyche_block.md", files_by_path)
        self.assertIn("context/wake_observation.md", files_by_path)
        self.assertIn("subagents/memory_dedup.md", files_by_path)

        # SleepyCat 仅覆写了 persona/identity.md
        id_meta = files_by_path["persona/identity.md"]
        self.assertTrue(id_meta["is_override"])
        self.assertTrue(id_meta["has_parent"])
        self.assertEqual(id_meta["parent_pack"], "Basic")
        self.assertTrue(any(ref["from_path"] == "system.md" for ref in id_meta["included_by"]))
        self.assertTrue(any(ref["from_path"] == "subagents/sleep_consolidate.md" for ref in id_meta["included_by"]))

        # 溯源渲染：含开发者列表与 SleepyCat 局部覆写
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

        # 条件区块 {{#if is_direct}}：为真时渲染，为假时彻底不留空块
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

        # 内存草稿 draft_overrides 预览不写磁盘
        draft_res = pm.render_with_trace(
            "system",
            {"bot_name": "懒猫", "admins_list": ""},
            pack="SleepyCat",
            draft_overrides={"persona/identity.md": "你是 {{bot_name}}，草稿版超级赛博猫。"},
        )
        self.assertIn("草稿版超级赛博猫", draft_res["rendered"])
        self.assertNotIn("草稿版超级赛博猫", pm.render("system", {"bot_name": "懒猫"}, pack="SleepyCat"))

    async def test_2_tool_overrides_merge_and_preserve_schema_structure(self) -> None:
        """验证 tools/overrides.toml 沿继承链合并、实时生效且不破坏参数类型/enum/required 结构。"""
        cfg = self._make_cfg()
        app = KatBotApp(cfg, transport=MockTransport(), llm=_CaptureLLM(), capabilities=[])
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
            # description 取自 SleepyCat，params.text 自动继承自 Basic
            self.assertEqual(send_schema["function"]["description"], "懒猫包覆写：懒洋洋发一句")
            self.assertEqual(send_schema["function"]["parameters"]["properties"]["text"]["description"], "基础包覆写：短句正文")
            # 参数类型结构未被破坏
            self.assertEqual(send_schema["function"]["parameters"]["properties"]["text"]["type"], "string")
            self.assertEqual(send_schema["function"]["parameters"]["properties"]["messages"]["type"], "array")
        finally:
            await app.stop()

    async def test_3_subagent_registry_and_memory_dedup_uses_prompt_file(self) -> None:
        """验证 SubagentRegistry 全部注册且 Mem0 阶段二正式使用 subagents/memory_dedup.md 模板。"""
        cfg = self._make_cfg()
        cfg.memory.consolidation_schedule = "realtime"
        cfg.memory.consolidation_two_stage = True
        llm = _CaptureLLM(replies=['{"operations": []}'])
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            subs = app.subagents.serialize_all(cfg=cfg, prompts=app.prompts, pack="Basic")
            sub_ids = {s["id"] for s in subs}
            self.assertEqual(sub_ids, {"skim_chat", "sleep_consolidate", "memory_extract", "memory_dedup"})

            # 自定义 memory_dedup.md 验证阶段二真实调用磁盘模板而非 Python 硬编码常量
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
            sys_sent = llm.calls[0]["messages"][0]["content"]
            self.assertIn("CUSTOM_DEDUP_TAG for Kat", sys_sent)
        finally:
            await app.stop()

    async def test_4_scenario_preview_is_strictly_readonly_and_supports_diff(self) -> None:
        """验证全量场景预览支持主模型与全部 Subagents、双包 Diff，且 live 模式下严格只读零副作用。"""
        cfg = self._make_cfg()
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=_CaptureLLM())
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

            # Live 主模型预览 + 与 Basic 对比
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
            self.assertIn("request_payload", res_live)
            self.assertIn("thinking_level", res_live["model"])
            self.assertEqual(res_live["request_payload"]["messages"], res_live["messages"])
            self.assertIn("compare", res_live)
            self.assertIn("佛系群友", res_live["compare"]["system_diff"])
            self.assertGreater(res_live["metrics"]["total_est_tokens"], 0)

            # 追加工具历史；查人物后仍可核对更早的群聊原文。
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
            for request, result in zip(turns[::2], turns[1::2]):
                self.assertEqual(request["tool_calls"][0]["id"], result["tool_call_id"])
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

            # 断言严格只读：游标未推进，开发者通知未被消费！
            self.assertEqual(app.db.get_read_cursor("group:7001"), 0)
            self.assertEqual(len(app.state.console.peek_pending_for_wake()[0]), 1)

            # 全部 4 个 Subagent 场景均可预览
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

    async def test_5_prompt_studio_http_apis_end_to_end(self) -> None:
        """验证 WebUI /api/prompt-studio/* 全部端点（概览、文件覆写/还原、Skills、Tools、Subagents、预览、路径安全）。"""
        cfg = self._make_cfg(webui=True)
        app = KatBotApp(cfg, transport=MockTransport(), llm=_CaptureLLM(), capabilities=[])
        await app.start()
        try:
            assert app.webui is not None
            base_url = app.webui.url
            headers = {
                "Content-Type": "application/json",
                "Origin": base_url,
                "X-KatBot-CSRF": app.webui.csrf_token,
            }
            async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
                # 1. Overview
                r_ov = await client.get("/api/prompt-studio/overview?pack=Basic")
                self.assertEqual(r_ov.status_code, 200)
                ov = r_ov.json()
                self.assertEqual(ov["active_pack"], "Basic")
                self.assertEqual(len(ov["subagents"]), 4)
                self.assertEqual([s["name"] for s in ov["skills"]], ["casual_games"])
                self.assertEqual(ov["tools_summary"]["core_count"], 12)
                self.assertEqual(ov["inspected"]["issues"], [])

                # 2. 创建扩展包 -> 覆写文件 -> 还原继承 -> 删除包
                r_cp = await client.post(
                    "/api/prompt-studio/pack/create",
                    headers=headers,
                    json={"name": "StudioTestPack", "extends": "Basic", "description": "工坊测试包"},
                )
                self.assertEqual(r_cp.status_code, 200)

                r_sv = await client.post(
                    "/api/prompt-studio/file/save",
                    headers=headers,
                    json={
                        "pack": "StudioTestPack",
                        "path": "persona/voice.md",
                        "content": "测试语音手感覆写",
                    },
                )
                self.assertEqual(r_sv.status_code, 200)

                r_rd = await client.get("/api/prompt-studio/file?pack=StudioTestPack&path=persona/voice.md")
                self.assertEqual(r_rd.status_code, 200)
                finfo = r_rd.json()
                self.assertTrue(finfo["is_override"])
                self.assertTrue(finfo["can_revert"])
                self.assertIn("说话风格", finfo["parent_content"])

                r_rev = await client.post(
                    "/api/prompt-studio/file/revert",
                    headers=headers,
                    json={"pack": "StudioTestPack", "path": "persona/voice.md"},
                )
                self.assertEqual(r_rev.status_code, 200)
                r_rd2 = await client.get("/api/prompt-studio/file?pack=StudioTestPack&path=persona/voice.md")
                self.assertFalse(r_rd2.json()["is_override"])

                # 3. Tools 覆写与重置
                r_tov = await client.post(
                    "/api/prompt-studio/tools/overrides",
                    headers=headers,
                    json={
                        "pack": "StudioTestPack",
                        "overrides": {
                            "memory": {
                                "description": "工坊精校：回忆往事",
                                "params": {"query": "想查的线索"},
                            }
                        },
                    },
                )
                self.assertEqual(r_tov.status_code, 200)
                mem_tool = next(t for t in r_tov.json()["tools"] if t["name"] == "memory")
                self.assertEqual(mem_tool["effective_description"], "工坊精校：回忆往事")

                r_trst = await client.post(
                    "/api/prompt-studio/tools/overrides",
                    headers=headers,
                    json={"pack": "StudioTestPack", "reset": True},
                )
                self.assertEqual(r_trst.status_code, 200)
                mem_tool2 = next(t for t in r_trst.json()["tools"] if t["name"] == "memory")
                self.assertFalse(mem_tool2["is_overridden"])

                # 4. Skills 在线编辑热重载
                r_sk_save = await client.post(
                    "/api/prompt-studio/skill/save",
                    headers=headers,
                    json={
                        "name": "studio_demo",
                        "content": "---\nname: studio_demo\ndescription: 工坊测试技能\ntools: []\n---\n\n测试正文\n",
                    },
                )
                self.assertEqual(r_sk_save.status_code, 200)
                self.assertIsNotNone(app.skills.get("studio_demo"))
                r_sk_del = await client.post(
                    "/api/prompt-studio/skill/delete",
                    headers=headers,
                    json={"name": "studio_demo"},
                )
                self.assertEqual(r_sk_del.status_code, 200)
                self.assertIsNone(app.skills.get("studio_demo"))

                # 5. 场景预览 API
                r_prev = await client.post(
                    "/api/prompt-studio/preview",
                    headers=headers,
                    json={
                        "target": "main",
                        "pack": "StudioTestPack",
                        "rhythm": "active",
                        "wake_reason": "active_cycle",
                        "data_source": "mock",
                    },
                )
                self.assertEqual(r_prev.status_code, 200)
                self.assertIn("当前节律 · 活跃期", r_prev.json()["messages"][1]["content"])

                # 6. 路径穿越拦截
                r_bad = await client.get("/api/prompt-studio/file?pack=Basic&path=../config.toml")
                self.assertEqual(r_bad.status_code, 400)

                # 7. 删除测试包
                r_dp = await client.post(
                    "/api/prompt-studio/pack/delete",
                    headers=headers,
                    json={"name": "StudioTestPack"},
                )
                self.assertEqual(r_dp.status_code, 200)
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
