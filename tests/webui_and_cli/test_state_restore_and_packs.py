from __future__ import annotations

import copy
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from katbot.app import KatBotApp
from katbot.capabilities.fun_dice import FunDiceCapability
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.state.cli import clear_memory_data, export_memory_data, import_memory_data
from katbot.transport.mock import MockTransport
from tests.helpers import AsyncTestCase, InProcessWebUIClient, make_local_http_client, make_test_config

from katbot.config import KatBotConfig
from katbot.state.cli import clear_memory_data, export_state_bundle_dict, import_state_bundle_dict
from katbot.state.energy import local_day_key, local_month_bounds
from katbot.state.psyche import PsycheStateManager
from katbot.store.db import KatBotDB
from katbot.store.models import HandoffState, MemoryItem, Message
from katbot.webui.server import WebUIServer


class StateRestoreAndPacksTests(AsyncTestCase):
    def setUp(self) -> None:
        super().setUp()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cfg = KatBotConfig()
        self.cfg.data_dir = Path(temp.name)
        self.db = self._open_db(self.cfg.db_path)

    def _open_db(self, path: Path) -> KatBotDB:
        db = KatBotDB(path)
        self.addCleanup(db.close)
        return db

    @staticmethod
    def _record_usage(db: KatBotDB, ts: float, model: str) -> None:
        db.record_token_usage(
            ts=ts, day_key=local_day_key(ts), role="main", model=model,
            prompt_tokens=100, cached_tokens=20, completion_tokens=5, reasoning_tokens=2,
            effective_tokens=106, session_id="session-1", wake_reason="at_bot", step_index=2,
            thinking_enabled=True, thinking_requested=True, compact_chars=21,
        )

    @staticmethod
    def _record_feed(db: KatBotDB, ts: float, *, consumed_at: float | None = None) -> None:
        db.insert_token_feed_raw({
            "day_key": local_day_key(ts), "amount": 23, "note": "奖励", "source": "test",
            "created_at": ts, "consumed_at": consumed_at,
        })

    def test_export_exceeds_old_caps_and_is_a_single_wal_snapshot(self) -> None:
        now = time.time()
        with self.db.atomic():
            for idx in range(501):
                self._record_feed(self.db, now - idx)
            self.db.add_memory(MemoryItem(content="before"))
            self.db.set_state("mood", {"score": 63})
        writer = self._open_db(self.cfg.db_path)
        first_read = self.db.list_memories_with_embeddings

        def concurrent_commit(**kwargs):
            rows = first_read(**kwargs)
            with writer.atomic():
                writer.set_state("mood", {"score": 25})
                self._record_feed(writer, now + 1)
            return rows

        with patch.object(self.db, "list_memories_with_embeddings", side_effect=concurrent_commit):
            bundle = export_state_bundle_dict(self.cfg, db=self.db)
        self.assertEqual({row["created_at"] for row in bundle["token_feeds"]}, {now - i for i in range(501)})
        self.assertEqual(bundle["psyche"]["mood"]["score"], 63)
        self.assertEqual(self.db.get_state("mood")["score"], 25)

    async def test_replace_rejects_unrecognized_or_incomplete_packages_without_clearing(self) -> None:
        self.db.add_memory(MemoryItem(content="keep me"))
        bundle = export_state_bundle_dict(self.cfg, db=self.db)
        missing = copy.deepcopy(bundle)
        del missing["plans"]
        missing_psyche = copy.deepcopy(bundle)
        del missing_psyche["psyche"]["mood"]
        invalid_row = dict(bundle, memories=[{"content": []}])
        for invalid in (
            {}, {"format_version": 2, "memories": []}, dict(bundle, bundle_type="katbot_config_pack"),
            dict(bundle, format_version=99), dict(bundle, memories=[]), missing, missing_psyche, invalid_row,
        ):
            with self.subTest(bundle=invalid), self.assertRaises(ValueError):
                await import_state_bundle_dict(self.cfg, invalid, replace=True, db=self.db)
        self.assertEqual([row.content for row in self.db.list_active_memories()], ["keep me"])

        await import_state_bundle_dict(self.cfg, {"memories": [{"content": "legacy"}]}, db=self.db)
        self.assertEqual({row.content for row in self.db.list_active_memories()}, {"keep me", "legacy"})

    async def test_original_v3_psyche_shape_merges_and_replaces(self) -> None:
        # Pre-v1.16.0 v3 manifests did not contain planner or cost calibration state.
        bundle = {
            "format_version": 3, "bundle_type": "katbot_state_bundle",
            "scope": {
                "include_inactive": True, "include_usage": False,
                "counts": {
                    "memories": 0, "plans": 0, "user_profiles": 0,
                    "roi_stats": 0, "token_feeds": 0, "chat_interactions": 0,
                },
            },
            "memories": [], "plans": [], "user_profiles": [], "roi_stats": [],
            "token_feeds": [], "chat_interactions": [], "handoff": None, "last_wake": None,
            "psyche": {
                "mood": {"score": 78, "updated_at": time.time()},
                "social_battery": None, "energy_calibration": None, "energy_reservoirs": None,
                "energy_adaptive": None, "energy_recharging": None, "chatter_brake": None,
                "proactive_state": None,
            },
        }
        self.db.set_state("cost_variants", {"updated_at": 1})
        self.db.set_state("rhythm_planner", {"planned_at": 1})
        await import_state_bundle_dict(self.cfg, bundle, db=self.db)
        self.assertEqual(self.db.get_state("mood")["score"], 78)
        self.assertEqual(self.db.get_state("cost_variants"), {"updated_at": 1})
        self.assertEqual(self.db.get_state("rhythm_planner"), {"planned_at": 1})

        self.db.add_memory(MemoryItem(content="local memory"))
        await import_state_bundle_dict(self.cfg, bundle, db=self.db, replace=True, include_psyche=False)
        self.assertFalse(self.db.list_active_memories())
        self.assertEqual(self.db.get_state("cost_variants"), {"updated_at": 1})

        await import_state_bundle_dict(self.cfg, bundle, db=self.db, replace=True)
        self.assertEqual(self.db.get_state("mood")["score"], 78)
        self.assertIsNone(self.db.get_state("cost_variants"))
        self.assertIsNone(self.db.get_state("rhythm_planner"))

    def test_memory_clear_discards_pending_replay_but_keeps_raw_chat(self) -> None:
        msg = self.db.append_message(Message("group:1", "group", "123", "Alice", "raw chat"))
        self.db.add_memory(MemoryItem(content="memory to clear"))
        self.db.set_state(KatBotDB.SLEEP_QUEUE_KEY, {
            "spans": [{"chat_id": "group:1", "start_seq": msg.seq, "end_seq": msg.seq}],
            "memos": ["do not replay"],
        })
        clear_memory_data(self.cfg, scope="memory_all")
        self.assertFalse(self.db.list_active_memories())
        self.assertIsNone(self.db.get_state(KatBotDB.SLEEP_QUEUE_KEY))
        self.assertEqual(self.db.get_messages_range("group:1", msg.seq, msg.seq)[0].content, "raw chat")

    async def test_scoped_restore_preserves_omitted_history_and_initializes_live_state(self) -> None:
        source = self._open_db(self.cfg.data_dir / "source.db")
        now = time.time()
        source.save_handoff(HandoffState(mood="期待", last_focus_chat_id="group:1", updated_at=now))
        source.set_state("mood", {"score": 78, "updated_at": now})
        source.upsert_chat("group:1", "group", "group", now, status="left")
        source.update_chat_last_interaction("group:1", "imported interaction", now)
        bundle = export_state_bundle_dict(self.cfg, include_inactive=False, include_usage=False, db=source)

        self.db.add_memory(MemoryItem(content="remove"))
        self.db.add_memory(MemoryItem(content="archive", status="archived"))
        self.db.add_plan("remove pending")
        self.db.add_plan("keep completed", status="done")
        self._record_usage(self.db, now - 45 * 86400, "retained ledger")
        self.db.upsert_chat("group:1", "group", "current group", now)
        self.db.set_state("homeostasis", {"sent_ts": [now]})
        pending = {"memos": ["destination-local memo"]}
        self.db.set_state(KatBotDB.SLEEP_QUEUE_KEY, pending)
        generation = self.db.memory_work_generation()
        live = PsycheStateManager(self.db, self.cfg.rhythm, self.cfg.energy, self.cfg.session, full_cfg=self.cfg)
        self.assertEqual(live.evaluate(now).energy.msgs_15m, 1)
        app_state = SimpleNamespace(psyche=live)

        invalid = copy.deepcopy(bundle)
        invalid["psyche"]["mood"]["score"] = "not a number"
        with self.assertRaisesRegex(ValueError, "无法初始化"):
            await import_state_bundle_dict(self.cfg, invalid, replace=True, db=self.db, app_state=app_state)
        self.assertEqual([row.content for row in self.db.list_active_memories()], ["remove"])
        self.assertEqual(live.evaluate(now).energy.msgs_15m, 1)
        self.assertEqual(self.db.get_state(KatBotDB.SLEEP_QUEUE_KEY), pending)
        self.assertEqual(self.db.memory_work_generation(), generation)

        await import_state_bundle_dict(self.cfg, bundle, replace=True, db=self.db, app_state=app_state)
        self.assertIsNone(self.db.get_state(KatBotDB.SLEEP_QUEUE_KEY))
        self.assertNotEqual(self.db.memory_work_generation(), generation)
        self.assertEqual([row.content for row, _ in self.db.list_memories_with_embeddings(status="all")], ["archive"])
        self.assertEqual([row.content for row in self.db.list_all_plans()], ["keep completed"])
        self.assertEqual(self.db.load_handoff().last_focus_chat_id, "group:1")
        self.assertEqual(self.db.load_handoff().mood, "期待")
        self.assertEqual(self.db.get_chat("group:1").last_interaction_summary, "imported interaction")
        self.assertEqual(self.db.get_chat("group:1").status, "active")
        self.assertEqual(live.evaluate(now).mood.score, 78)
        self.assertEqual(live.evaluate(now).energy.msgs_15m, 0)
        self.assertEqual([row["model"] for row in self.db.list_token_usage_rows()], ["retained ledger"])

    async def test_default_replace_restores_full_ledger_and_preserves_live_month_without_duplicates(self) -> None:
        historical = local_month_bounds()[1] - 40 * 86400
        month_start = local_month_bounds()[1]
        source = self._open_db(self.cfg.data_dir / "source.db")
        self._record_usage(self.db, historical - 60, "old destination row")
        self._record_usage(self.db, month_start, "overlap")
        self._record_usage(self.db, month_start, "new local charge")
        self._record_usage(source, historical, "older than 30 days")
        self._record_usage(source, month_start, "overlap")
        self._record_usage(source, month_start, "overlap")
        self._record_feed(source, historical, consumed_at=historical + 1)
        bundle = export_state_bundle_dict(self.cfg, db=source)
        await import_state_bundle_dict(self.cfg, bundle, replace=True, include_usage=False, db=self.db)
        self.assertCountEqual(
            [row["model"] for row in self.db.list_token_usage_rows()],
            ["old destination row", "overlap", "new local charge"],
        )
        for _ in range(2):
            await import_state_bundle_dict(self.cfg, bundle, replace=True, db=self.db)
            self.assertCountEqual(
                [row["model"] for row in self.db.list_token_usage_rows()],
                ["older than 30 days", "overlap", "overlap", "new local charge"],
            )
            self.assertEqual(self.db.list_token_usage_rows()[0], bundle["token_usage"][0])
            self.assertEqual([row["consumed_at"] for row in self.db.list_recent_feeds()], [historical + 1])

        empty = self._open_db(self.cfg.data_dir / "empty.db")
        await import_state_bundle_dict(self.cfg, export_state_bundle_dict(self.cfg, db=empty), replace=True, db=self.db)
        self.assertEqual(self.db.list_recent_feeds(), [])
        self.assertCountEqual(
            [row["model"] for row in self.db.list_token_usage_rows()], ["overlap", "overlap", "new local charge"]
        )

    async def test_legacy_merge_does_not_reapply_consumed_feeds_or_usage(self) -> None:
        now = time.time()
        self._record_feed(self.db, now, consumed_at=now + 1)
        self._record_usage(self.db, now, "existing")
        feed = dict(self.db.list_recent_feeds()[0], consumed_at=None)
        row = self.db.list_token_usage_rows()[0]
        usage = {key: row[key] for key in (
            "ts", "day_key", "role", "model", "prompt_tokens", "cached_tokens", "completion_tokens",
            "reasoning_tokens", "effective_tokens",
        )}
        legacy = {"format_version": 2, "token_feeds": [feed], "token_usage": [usage]}
        await import_state_bundle_dict(self.cfg, legacy, include_usage=True, db=self.db)
        self.assertEqual([record["consumed_at"] for record in self.db.list_recent_feeds()], [now + 1])
        self.assertEqual(self.db.list_token_usage_rows(), [row])

    async def test_webui_never_downloads_a_bundle_too_large_to_reimport(self) -> None:
        self.db.add_memory(MemoryItem(content="portable memory"))
        server = WebUIServer(SimpleNamespace(cfg=self.cfg, db=self.db, state=None), port=0)
        await server.start()
        self.addAsyncCleanup(server.stop)
        async with make_local_http_client(server.url, timeout=5) as client:
            downloaded = await client.get("/api/state/export")
            self.assertEqual(downloaded.status_code, 200)
            cap = len(downloaded.content) + 1024
            self.db.clear_memories()
            with patch("katbot.webui.server._STATE_IMPORT_MAX_BYTES", cap):
                restored = await client.post(
                    "/api/state/import", json={"bundle": downloaded.json(), "replace": True}
                )
                self.assertEqual(restored.status_code, 200, restored.text)
                self.assertEqual([row.content for row in self.db.list_active_memories()], ["portable memory"])
                invalid_option = await client.post(
                    "/api/state/import", json={"bundle": downloaded.json(), "replace": "false"}
                )
                self.assertEqual(invalid_option.status_code, 400)

                self.db.add_memory(MemoryItem(content="大" * cap))
                rejected = await client.get("/api/state/export")
                self.assertEqual(rejected.status_code, 413)
                self.assertNotIn("content-disposition", rejected.headers)
                self.assertIn("katbot state export", rejected.json()["error"])
                rejected = await client.post("/api/state/import", json={"bundle": "a" * cap, "replace": True})
                self.assertEqual(rejected.status_code, 413)
                self.assertEqual(self.db.get_table_counts()["memories"], 2)

    async def test_memory_cli_export_clear_and_import_roundtrip(self) -> None:
        """验证记忆管理 CLI：无损 JSON 导出(含向量)、Markdown 导出、按 scope 细粒度清空与重新导入。"""
        from katbot.state.cli import clear_memory_data, export_memory_data, import_memory_data

        cfg = make_test_config(self._tmp_dir / 'sr_core')
        cfg.data_dir = self._tmp_dir
        llm = MockLLMClient(embed_fn=lambda texts: [[0.6, 0.8, 0.0] for _ in texts])
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        try:
            await transport.inject_message(
                chat_id="group:7007",
                chat_name="备份测试群",
                sender_id="u1",
                sender_name="阿明",
                content="留存一条原始聊天记录",
            )
            await app.memory.anote_impression(
                content="阿明爱喝冰美式",
                scope_type="user",
                scope_id="u1",
                keywords="冰美式 咖啡",
                importance=0.85,
            )
            app.db.add_plan("晚上看看群里动静")
            app.memory.build_and_save_handoff(
                short_term_memo="刚记下阿明喝冰美式", mood="清醒", last_focus_chat_id="group:7007"
            )
        finally:
            await app.stop()

        json_backup = self._tmp_dir / "mem_backup.json"
        md_backup = self._tmp_dir / "mem_backup.md"

        # 1. 导出 JSON 与 Markdown
        exp_json = export_memory_data(cfg, json_backup, fmt="json")
        self.assertEqual(exp_json["memories"], 1)
        self.assertEqual(exp_json["plans"], 1)
        export_memory_data(cfg, md_backup, fmt="md")
        self.assertIn("阿明爱喝冰美式", md_backup.read_text(encoding="utf-8"))

        # 2. 按 memory_all 清空：长期记忆、计划、交接全清，但原始消息流保留！
        removed = clear_memory_data(cfg, scope="memory_all")
        self.assertEqual(removed["memories"], 1)
        self.assertEqual(removed["plans"], 1)
        self.assertEqual(removed["handoff"], 1)

        from katbot.store.db import KatBotDB

        db_check = KatBotDB(cfg.db_path)
        try:
            counts = db_check.get_table_counts()
            self.assertEqual(counts["memories"], 0)
            self.assertEqual(counts["messages"], 1)  # 原始消息流未被误删
        finally:
            db_check.close()

        # 3. 从 JSON 导入恢复（含 float32 向量无损恢复）
        imp = await import_memory_data(cfg, json_backup, replace=False)
        self.assertEqual(imp["memories"], 1)
        self.assertEqual(imp["plans"], 1)
        self.assertEqual(imp["handoff"], 1)

        db_after = KatBotDB(cfg.db_path)
        try:
            embs = db_after.list_active_memory_embeddings()
            self.assertEqual(len(embs), 1)
            self.assertIn("冰美式", embs[0][0].content)
            self.assertEqual(db_after.load_handoff().short_term_memo, "刚记下阿明喝冰美式")
        finally:
            db_after.close()

    async def test_config_console_packs_prompts_editor_and_secret_isolation(self) -> None:
        """验证 v1.4.0 配置台、配置包（继承/保存/导出/导入/CLI）与人格提示词在线编辑，并严格校验零密钥泄露。"""

        from katbot.config import LLMSourceConfig, ModelPricingConfig, load_config
        from katbot.config_packs import ConfigPackManager

        repo_root = Path(__file__).resolve().parent.parent
        # 复制一份隔离的 prompts/ 与 configs/ 目录到临时测试目录，避免污染仓库文件
        import shutil

        tmp_prompts = self._tmp_dir / "prompts_v140"
        tmp_configs = self._tmp_dir / "configs_v140"
        shutil.copytree(self._prompts_dir, tmp_prompts)
        (tmp_configs / "BaseFixture").mkdir(parents=True, exist_ok=True)
        (tmp_configs / "BaseFixture" / "pack.toml").write_text(
            '[meta]\nname = "BaseFixture"\ndescription = "测试基础包"\n\n'
            '[energy]\nmonthly_effective_budget = 10000000\n\n'
            '[rhythm]\nat_wake_cooldown_sec = 45.0\n',
            encoding="utf-8",
        )
        (tmp_configs / "ChildFixture").mkdir(parents=True, exist_ok=True)
        (tmp_configs / "ChildFixture" / "pack.toml").write_text(
            '[meta]\nname = "ChildFixture"\ndescription = "测试继承包"\nextends = "BaseFixture"\n\n'
            '[energy]\nmonthly_effective_budget = 4000000\n\n'
            '[rhythm]\nat_wake_cooldown_sec = 75.0\n',
            encoding="utf-8",
        )

        secret_api_key = "sk-TOP-SECRET-NEVER-LEAK-123456"
        secret_ws_token = "ws-TOP-SECRET-TOKEN-999999"

        cfg = make_test_config(self._tmp_dir / 'cfg_console', prompts_dir=tmp_prompts)
        cfg.data_dir = self._tmp_dir
        cfg.configs_dir = tmp_configs
        cfg.transport.access_token = secret_ws_token
        cfg.llm.sources["zen"] = LLMSourceConfig(
            api_base="https://example.invalid/v1", api_key=secret_api_key, timeout_sec=60.0
        )
        cfg.llm.main.source = "zen"
        cfg.llm.main.model = "qwen3.8-flash"
        cfg.llm.pricing["qwen3.8-flash"] = ModelPricingConfig(
            currency="USD", input_per_1m=0.15, cached_input_per_1m=0.016, output_per_1m=0.47
        )
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0

        llm = MockLLMClient()
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        try:
            async with InProcessWebUIClient(app) as client:
                # 1. GET /api/config 返回脱敏源、定价目录与配置包，绝不含密钥
                r_cfg = await client.get("/api/config")
                self.assertEqual(r_cfg.status_code, 200)
                self.assertNotIn(secret_api_key, r_cfg.text)
                self.assertNotIn(secret_ws_token, r_cfg.text)
                cfg_data = r_cfg.json()
                self.assertEqual(cfg_data["sources"][0]["name"], "zen")
                self.assertTrue(cfg_data["sources"][0]["has_key"])
                pack_names = [p["name"] for p in cfg_data["packs"]]
                self.assertIn("BaseFixture", pack_names)
                self.assertIn("ChildFixture", pack_names)

                # 2. POST /api/config 热修改模型选型、四池成本与节律并持久化至 runtime_config.toml
                r_upd = await client.post(
                    "/api/config",
                    json={
                        "llm_preset": {
                            "main": {"source": "zen", "model": "deepseek-v4.1-flash", "temperature": 0.65, "max_tokens": 1200}
                        },
                        "energy": {
                            "hourly_effective_budget": 180_000,
                            "daily_effective_budget": 700_000,
                            "weekly_effective_budget": 3_800_000,
                            "monthly_effective_budget": 14_000_000,
                        },
                        "rhythm": {"at_wake_cooldown_sec": 60.0},
                    },
                )
                self.assertEqual(r_upd.status_code, 200)
                self.assertEqual(app.cfg.llm.main.model, "deepseek-v4.1-flash")
                self.assertEqual(app.cfg.energy.monthly_effective_budget, 14_000_000)
                self.assertEqual(app.cfg.rhythm.at_wake_cooldown_sec, 60.0)
                self.assertTrue(app.cfg.runtime_config_path.is_file())
                rt_text = app.cfg.runtime_config_path.read_text(encoding="utf-8")
                self.assertNotIn(secret_api_key, rt_text)
                self.assertNotIn(secret_ws_token, rt_text)

                # 3. 保存为新配置包 -> 导出 TOML/JSON -> 切换 ChildFixture -> 重新导入还原
                r_save = await client.post(
                    "/api/config/packs/save",
                    json={"name": "MyCustom", "description": "自定义配置包", "extends": "BaseFixture"},
                )
                self.assertEqual(r_save.status_code, 200)
                self.assertTrue((tmp_configs / "MyCustom" / "pack.toml").is_file())

                r_exp_toml = await client.get("/api/config/export", params={"fmt": "toml", "pack": "MyCustom"})
                self.assertEqual(r_exp_toml.status_code, 200)
                self.assertNotIn(secret_api_key, r_exp_toml.text)
                self.assertIn("14000000", r_exp_toml.text)

                r_eco = await client.post("/api/config/packs/apply", json={"pack": "ChildFixture"})
                self.assertEqual(r_eco.status_code, 200)
                self.assertEqual(app.cfg.energy.monthly_effective_budget, 4_000_000)
                self.assertEqual(app.cfg.rhythm.at_wake_cooldown_sec, 75.0)

                r_imp = await client.post(
                    "/api/config/import",
                    json={"content": r_exp_toml.text, "format": "toml", "save_as": "ImportedPack", "apply_now": True},
                )
                self.assertEqual(r_imp.status_code, 200)
                self.assertEqual(app.cfg.energy.monthly_effective_budget, 14_000_000)
                self.assertEqual(app.cfg.config_pack, "ImportedPack")

                # 4. 人格提示词包在线新建 + 读取继承文件 + 覆写保存热生效
                r_new_pp = await client.post(
                    "/api/prompts/pack",
                    json={
                        "name": "WebTestCat",
                        "extends": "Basic",
                        "description": "测试猫猫包",
                        "persona_content": "你是 {{bot_name}}，一只来自 WebUI 测试包的小黑猫喵。",
                        "activate": True,
                    },
                )
                self.assertEqual(r_new_pp.status_code, 200)
                self.assertEqual(app.cfg.prompts.pack, "WebTestCat")
                rendered_sys = app.prompts.render("system", {"bot_name": "Kat"})
                self.assertIn("来自 WebUI 测试包的小黑猫喵", rendered_sys)

                r_pf = await client.post(
                    "/api/prompts/file",
                    json={
                        "pack": "WebTestCat",
                        "path": "persona/identity.md",
                        "content": "你是 {{bot_name}}，已经通过 WebUI 热更新为橘猫喵。",
                    },
                )
                self.assertEqual(r_pf.status_code, 200)
                rendered_sys2 = app.prompts.render("system", {"bot_name": "Kat"})
                self.assertIn("热更新为橘猫喵", rendered_sys2)

            # 5. 验证重启后 load_config 自动叠加 runtime_config.toml，保留 WebUI 修改
            base_cfg_file = self._tmp_dir / "base_cfg.toml"
            base_cfg_file.write_text(
                f'data_dir = "{self._tmp_dir.as_posix()}"\n'
                f'configs_dir = "{tmp_configs.as_posix()}"\n'
                '[llm]\nprovider = "mock"\nmodels_file = ""\n'
                '[llm.main]\nmodel = "qwen3.8-flash"\n',
                encoding="utf-8",
            )
            reloaded = load_config(base_cfg_file)
            self.assertEqual(reloaded.energy.monthly_effective_budget, 14_000_000)
            self.assertEqual(reloaded.prompts.pack, "WebTestCat")
            _ = ConfigPackManager(reloaded)
        finally:
            await app.stop()

    async def test_state_bundle_v3_export_import_webui_and_cli(self) -> None:
        """验证 v3 状态包在 WebUI 与 CLI 下的导出与覆盖恢复（默认恢复用量账本）。"""

        from katbot.state.cli import export_memory_data, import_memory_data

        class _StaticVecLLM(MockLLMClient):
            async def embed(self, texts: list[str]) -> list[list[float]] | None:
                return [[0.8, 0.6] for _ in texts]

        cfg = make_test_config(self._tmp_dir / 'sr_core')
        cfg.data_dir = self._tmp_dir
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0

        llm = _StaticVecLLM()
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        try:
            # 灌入全量各域状态：长期记忆(含向量)、人物档案(含好感与时间戳)、计划、交接、心情、四池、ROI、投喂与用量
            await app.state.long_term.anote_impression(
                content="小明喜欢在周五晚上打斯普拉遁",
                scope_type="user",
                scope_id="61001",
                category="preference",
                keywords="小明 斯普拉遁",
                importance=0.85,
            )
            app.state.people.observe_sender("61001", "小明同学")
            app.state.people.update_impression("61001", impression="喷喷高手", familiarity="熟络", affinity_delta=0.25)
            app.state.people.record_at_success("61001")
            app.state.plans.add("周五问小明要不要组排", delay_minutes=120, chat_id="group:9911")
            app.state.short_term.build_and_save_handoff(
                short_term_memo="刚聊完喷喷祭典", mood="开心", last_focus_chat_id=None
            )
            app.state.psyche.mood.apply_delta(22.0, vibe="great")
            app.state.psyche.energy_engine.record_usage(
                role="main", model="qwen3.8-flash", prompt_tokens=15_000, completion_tokens=1_000
            )
            app.state.psyche.feed_tokens(30_000, note="导出测试鸡腿", source="webui")
            app.state.roi.record_outcome("group:9911", mood_delta=12.0, effective_tokens=4000.0)

            async with InProcessWebUIClient(app) as client:
                # 1. WebUI 导出 JSON 状态包与 Markdown 报告
                r_exp = await client.get("/api/state/export", params={"fmt": "json", "include_usage": "1"})
                self.assertEqual(r_exp.status_code, 200)
                bundle = r_exp.json()
                self.assertEqual(bundle["format_version"], 3)
                self.assertEqual(bundle["bundle_type"], "katbot_state_bundle")
                self.assertEqual(len(bundle["memories"]), 1)
                self.assertIsNotNone(bundle["memories"][0]["embedding_b64"])
                self.assertEqual(len(bundle["user_profiles"]), 1)
                self.assertGreaterEqual(len(bundle["user_profiles"][0]["at_success_ts"]), 1)
                self.assertEqual(len(bundle["plans"]), 1)
                self.assertEqual(len(bundle["roi_stats"]), 1)
                self.assertEqual(len(bundle["token_feeds"]), 1)
                self.assertGreaterEqual(len(bundle["token_usage"]), 1)
                self.assertIsNotNone(bundle["psyche"]["mood"])
                self.assertIsNotNone(bundle["psyche"]["rhythm_planner"])
                # 规划器单轨下不再污染已退场的旧社交电量/旧校准状态
                self.assertIsNone(bundle["psyche"]["social_battery"])
                self.assertIsNone(bundle["psyche"]["energy_calibration"])

                r_md = await client.get("/api/state/export", params={"fmt": "md"})
                self.assertEqual(r_md.status_code, 200)
                self.assertIn("节律规划器", r_md.text)

                # 2. 清空数据库全部记忆与状态，然后通过 WebUI POST /api/state/import 覆盖还原
                app.db.clear_memories()
                app.db.clear_user_profiles()
                app.db.clear_plans()
                app.db.clear_handoff()
                app.db.clear_roi_stats()
                app.db.clear_token_feeds()
                app.db.clear_token_usage()
                for k in ("mood", "rhythm_planner", "cost_variants", "social_battery", "energy_calibration", "chatter_brake"):
                    app.db.delete_state(k)

                r_imp = await client.post(
                    "/api/state/import",
                    json={"bundle": bundle, "replace": True},
                )
                self.assertEqual(r_imp.status_code, 200)
                imp_cnt = r_imp.json()["imported"]
                self.assertEqual(imp_cnt["memories"], 1)
                self.assertEqual(imp_cnt["profiles"], 1)
                self.assertEqual(imp_cnt["plans"], 1)
                self.assertEqual(imp_cnt["roi_stats"], 1)
                self.assertEqual(imp_cnt["feeds"], 1)
                self.assertGreaterEqual(imp_cnt["psyche"], 2)
                self.assertEqual(app.db.list_token_usage_rows(), bundle["token_usage"])

                # 校验各状态域无损还原
                self.assertGreater(app.state.psyche.mood.evaluate().score, 65.0)
                self.assertIsNotNone(app.db.get_roi_stat("group:9911"))
                restored_prof = app.state.people.get("61001")
                self.assertIsNotNone(restored_prof)
                self.assertAlmostEqual(restored_prof.affinity, 0.25, places=2)
                self.assertEqual(len(restored_prof.at_success_ts), 1)
        finally:
            await app.stop()

        # 3. 验证 CLI 导出/导入与 WebUI 完全同源
        cli_out = self._tmp_dir / "cli_state_v2.json"
        exp_cnt = export_memory_data(cfg, cli_out, fmt="json", include_inactive=True)
        self.assertEqual(exp_cnt["memories"], 1)
        self.assertEqual(exp_cnt["roi_stats"], 1)
        imp_res = await import_memory_data(cfg, cli_out, replace=True)
        self.assertEqual(imp_res["memories"], 1)
        self.assertEqual(imp_res["roi_stats"], 1)
        self.assertEqual(imp_res["feeds"], 1)
        self.assertEqual(imp_res["usage"], 0)  # 本月已有用量不会重复导入

if __name__ == "__main__":
    unittest.main()
