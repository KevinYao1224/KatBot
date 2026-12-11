"""End-to-end tests for all /api/prompt-studio/* WebUI HTTP routes via InProcessWebUIClient."""

from __future__ import annotations

import shutil
import unittest

from katbot.app import KatBotApp
from katbot.transport.mock import MockTransport
from tests.helpers import AsyncTestCase, InProcessWebUIClient, ScriptedLLM, make_test_config


class PromptStudioAPITests(AsyncTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._work_prompts = self._tmp_dir / "prompts"
        self._work_skills = self._tmp_dir / "skills"
        shutil.copytree(self._prompts_dir, self._work_prompts)
        shutil.copytree(self._skills_dir, self._work_skills)

    async def test_prompt_studio_all_http_endpoints_and_path_security(self) -> None:
        """验证全部 /api/prompt-studio/* 端点（含 overview/file/pack/activate/skills/subagents/tools/preview 与路径穿越防护）。"""
        cfg = make_test_config(
            self._tmp_dir / "data",
            prompts_dir=self._work_prompts,
            skills_dir=self._work_skills,
            configs_dir=self._tmp_dir / "configs",
            admin_ids=["10001"],
            webui_enabled=True,
        )
        cfg.bot.admin_labels = {"10001": "kyee (开发者)"}
        app = KatBotApp(cfg, transport=MockTransport(), llm=ScriptedLLM(), capabilities=[])
        try:
            async with InProcessWebUIClient(app) as client:
                # 1. Overview
                r_ov = await client.get("/api/prompt-studio/overview", params={"pack": "Basic"})
                self.assertEqual(r_ov.status_code, 200)
                ov = r_ov.json()
                self.assertEqual(ov["active_pack"], "Basic")
                self.assertEqual(len(ov["subagents"]), 4)
                self.assertEqual([s["name"] for s in ov["skills"]], ["casual_games"])
                self.assertEqual(ov["tools_summary"]["core_count"], 12)
                self.assertEqual(ov["inspected"]["issues"], [])

                # 2. Dedicated GET /skills and GET /subagents routes
                r_skills = await client.get("/api/prompt-studio/skills")
                self.assertEqual(r_skills.status_code, 200)
                sk_data = r_skills.json()
                self.assertEqual([s["name"] for s in sk_data["skills"]], ["casual_games"])
                self.assertIn("casual_games", sk_data["index_preview"])

                r_subs = await client.get("/api/prompt-studio/subagents", params={"pack": "SleepyCat"})
                self.assertEqual(r_subs.status_code, 200)
                sub_data = r_subs.json()
                self.assertEqual(sub_data["pack"], "SleepyCat")
                self.assertEqual(
                    {s["id"] for s in sub_data["subagents"]},
                    {"skim_chat", "sleep_consolidate", "memory_extract", "memory_dedup"},
                )

                # 3. Create pack -> save override -> read -> revert -> activate -> delete
                r_cp = await client.post(
                    "/api/prompt-studio/pack/create",
                    json={"name": "StudioTestPack", "extends": "Basic", "description": "工坊测试包"},
                )
                self.assertEqual(r_cp.status_code, 200)

                r_sv = await client.post(
                    "/api/prompt-studio/file/save",
                    json={
                        "pack": "StudioTestPack",
                        "path": "persona/voice.md",
                        "content": "测试语音手感覆写",
                    },
                )
                self.assertEqual(r_sv.status_code, 200)

                r_rd = await client.get(
                    "/api/prompt-studio/file", params={"pack": "StudioTestPack", "path": "persona/voice.md"}
                )
                self.assertEqual(r_rd.status_code, 200)
                finfo = r_rd.json()
                self.assertTrue(finfo["is_override"])
                self.assertTrue(finfo["can_revert"])
                self.assertIn("说话风格", finfo["parent_content"])

                r_rev = await client.post(
                    "/api/prompt-studio/file/revert",
                    json={"pack": "StudioTestPack", "path": "persona/voice.md"},
                )
                self.assertEqual(r_rev.status_code, 200)
                r_rd2 = await client.get(
                    "/api/prompt-studio/file", params={"pack": "StudioTestPack", "path": "persona/voice.md"}
                )
                self.assertFalse(r_rd2.json()["is_override"])

                # 4. POST /pack/activate (switch pack, toggle hot_reload, reject empty payload)
                r_act_bad = await client.post("/api/prompt-studio/pack/activate", json={})
                self.assertEqual(r_act_bad.status_code, 400)

                r_act = await client.post(
                    "/api/prompt-studio/pack/activate",
                    json={"pack": "StudioTestPack", "hot_reload": True},
                )
                self.assertEqual(r_act.status_code, 200)
                self.assertEqual(app.cfg.prompts.pack, "StudioTestPack")
                self.assertTrue(app.cfg.prompts.hot_reload)
                self.assertEqual(r_act.json()["overview"]["active_pack"], "StudioTestPack")

                # Switch back to Basic before deleting StudioTestPack
                r_act_back = await client.post(
                    "/api/prompt-studio/pack/activate",
                    json={"pack": "Basic", "hot_reload": False},
                )
                self.assertEqual(r_act_back.status_code, 200)
                self.assertEqual(app.cfg.prompts.pack, "Basic")

                # 5. Tools overrides & reset
                r_tov = await client.post(
                    "/api/prompt-studio/tools/overrides",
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
                    json={"pack": "StudioTestPack", "reset": True},
                )
                self.assertEqual(r_trst.status_code, 200)
                mem_tool2 = next(t for t in r_trst.json()["tools"] if t["name"] == "memory")
                self.assertFalse(mem_tool2["is_overridden"])

                # 6. Skills save / get / delete hot reload
                r_sk_save = await client.post(
                    "/api/prompt-studio/skill/save",
                    json={
                        "name": "studio_demo",
                        "content": "---\nname: studio_demo\ndescription: 工坊测试技能\ntools: []\n---\n\n测试正文\n",
                    },
                )
                self.assertEqual(r_sk_save.status_code, 200)
                self.assertIsNotNone(app.skills.get("studio_demo"))
                r_sk_get = await client.get("/api/prompt-studio/skill", params={"name": "studio_demo"})
                self.assertEqual(r_sk_get.status_code, 200)
                self.assertIn("测试正文", r_sk_get.json()["content"])
                r_sk_del = await client.post("/api/prompt-studio/skill/delete", json={"name": "studio_demo"})
                self.assertEqual(r_sk_del.status_code, 200)
                self.assertIsNone(app.skills.get("studio_demo"))

                # 7. Preview API
                r_prev = await client.post(
                    "/api/prompt-studio/preview",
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

                # 8. Path traversal blocked
                r_bad = await client.get(
                    "/api/prompt-studio/file", params={"pack": "Basic", "path": "../config.toml"}
                )
                self.assertEqual(r_bad.status_code, 400)

                # 9. Delete temporary pack
                r_dp = await client.post("/api/prompt-studio/pack/delete", json={"name": "StudioTestPack"})
                self.assertEqual(r_dp.status_code, 200)
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
