"""Centralized contract, budget, schema, config-pack, migration, and legacy compatibility tests."""

from __future__ import annotations

import json
import re
import sqlite3
import unittest

from katbot import __version__
from katbot.app import KatBotApp
from katbot.config import load_config
import tomllib
from katbot.config_packs import (
    apply_sanitized_payload_to_config,
    dump_toml_dict,
    snapshot_config_dict,
)
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.store.db import KatBotDB
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport
from tests.helpers import AsyncTestCase, InProcessWebUIClient, collect_tool_outputs, make_test_config


class ContractsAndCompatTests(AsyncTestCase):
    def test_version_semver_and_example_configs_load_cleanly(self) -> None:
        """验证版本号为规范语义版本，且仓库示例配置 config.example.toml / models.example.toml 可正常加载。"""
        self.assertRegex(__version__, r"^\d+\.\d+\.\d+")
        cfg = load_config(self._repo_root / "config.example.toml")
        self.assertEqual(cfg.bot.name, "Kat")
        self.assertTrue(bool(cfg.llm.pricing))

    async def test_core_tool_schema_and_basic_prompt_budgets(self) -> None:
        """集中守卫：12 个常驻核心工具 Schema、Basic System Prompt 字符预算，以及已彻底移除 think_next。"""
        cfg = make_test_config(self._tmp_dir / "budgets")
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            ctx = ToolExecutionContext(session_id="s_contract")
            schemas = app.broker.get_openai_tools(ctx)
            names = [s["function"]["name"] for s in schemas]
            self.assertEqual(len(names), 12)
            self.assertEqual(
                set(names),
                {
                    "read_chat",
                    "glance_keyword",
                    "send_message",
                    "react_or_poke",
                    "listen_chat",
                    "close_session",
                    "load_skill",
                    "memory",
                    "note_impression",
                    "check_person",
                    "update_person_impression",
                    "rename_person",
                },
            )

            # No core tool may reintroduce removed `think_next`
            for sc in schemas:
                props = (sc.get("function", {}).get("parameters") or {}).get("properties") or {}
                self.assertNotIn("think_next", props)
            rt_text = (self._prompts_dir / "Basic" / "harness" / "runtime_model.md").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("think_next", rt_text)

            schema_chars = len(json.dumps(schemas, ensure_ascii=False))
            self.assertLessEqual(schema_chars, 16_000)

            sys_prompt = app.prompts.render("system", {"bot_name": "Kat", "admins_list": ""})
            self.assertLessEqual(len(sys_prompt), 4_500)
        finally:
            await app.stop()

    def test_config_pack_full_roundtrip_and_zero_secrets(self) -> None:
        """集中验证全量脱敏配置包往返（含 thinking / rhythm / session / transport / profiles / memory）且零密钥泄露。"""
        cfg = make_test_config(self._tmp_dir / "pack_rt")
        cfg.llm.main.api_key = "sk-super-secret-must-not-leak"
        patch = {
            "thinking": {"default": "minimal", "active": "medium", "multi_chat": "high"},
            "profiles": {
                "base_at_accept_prob": 0.72,
                "max_at_accept_prob": 0.92,
                "familiarity_stranger_mult": 0.80,
                "familiarity_acquaintance_mult": 1.05,
                "familiarity_close_mult": 1.20,
            },
            "session": {"stale_check_threshold": 0, "max_messages_sent": 4},
            "transport": {"outbox_extreme_stale_msgs": 25},
            "energy": {
                "monthly_effective_budget": 12_000_000,
                "weekend_budget_mult": 1.4,
                "auto_activity_weights": False,
                "activity_learn_days": 21,
            },
            "memory": {
                "board_max_items": 8,
                "board_half_life_mid_hours": 6.0,
                "sleep_consolidation_max_retries_per_night": 3,
                "sleep_consolidation_retry_backoff_sec": 900.0,
            },
        }
        apply_sanitized_payload_to_config(cfg, patch)
        snap = snapshot_config_dict(cfg)
        toml_text = dump_toml_dict(snap)
        self.assertNotIn("sk-super-secret", toml_text)

        parsed = tomllib.loads(toml_text)
        cfg2 = make_test_config(self._tmp_dir / "pack_rt2")
        apply_sanitized_payload_to_config(cfg2, parsed)
        snap2 = snapshot_config_dict(cfg2)
        for sec in ("thinking", "profiles", "session", "transport", "energy", "memory"):
            for k, v in patch[sec].items():
                self.assertEqual(snap[sec][k], v)
                self.assertEqual(snap2[sec][k], v)

    async def test_legacy_compat_tool_aliases_and_shim_imports(self) -> None:
        """集中验证历史兼容垫片：旧模块导入垫片、旧工具别名（open_chat/scroll_up/list_chats）与 WebUI homeostasis 字段。"""
        # 1. Legacy module re-export shims still resolve cleanly
        from katbot.memory import AtGateEvaluation, MemoryManager, UserProfileManager
        from katbot.memory.cli import clear_memory_data, export_memory_data, import_memory_data
        from katbot.runtime.homeostasis import HomeostasisMonitor, HomeostasisSnapshot
        from katbot.runtime.rhythm import RhythmEngine, RhythmState

        for sym in (
            AtGateEvaluation,
            MemoryManager,
            UserProfileManager,
            clear_memory_data,
            export_memory_data,
            import_memory_data,
            HomeostasisMonitor,
            HomeostasisSnapshot,
            RhythmEngine,
            RhythmState,
        ):
            self.assertIsNotNone(sym)

        # 2. Hidden legacy tool aliases still route through ToolBroker without breaking old scripts
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(tool_calls=[ToolCall("a1", "list_chats", {})]),
                LLMResponse(tool_calls=[ToolCall("a2", "open_chat", {"chat_id": "group:555"})]),
                LLMResponse(tool_calls=[ToolCall("a3", "scroll_up", {"chat_id": "group:555", "steps": 1})]),
                LLMResponse(tool_calls=[ToolCall("a4", "close_session", {"short_term_memo": "compat ok"})]),
            ]
        )
        cfg = make_test_config(self._tmp_dir / "compat_aliases")
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            for i in range(1, 14):
                await transport.inject_message(
                    chat_id="group:555",
                    chat_name="兼容测试群",
                    sender_id="u1",
                    sender_name="阿明",
                    content=f"旧别名测试第{i}条",
                )
            await app.trigger_manual_wake()
            outs = collect_tool_outputs(llm.call_history)
            self.assertIn("兼容测试群", outs[0])
            self.assertIn("旧别名测试第13条", outs[1])
            self.assertIn("旧别名测试第1条", outs[2])

            # 3. WebUI overview keeps backward-compat `psyche.homeostasis` alias
            async with InProcessWebUIClient(app) as client:
                ov = (await client.get("/api/overview")).json()
                self.assertIn("homeostasis", ov["psyche"])
                self.assertIn("energy_pct", ov["psyche"]["homeostasis"])
        finally:
            await app.stop()

    def test_legacy_sqlite_forward_migration(self) -> None:
        """验证旧版 SQLite 表结构向前自动迁移（补列、唯一称呼回填、FTS5 同步）。"""
        legacy_db = self._tmp_dir / "legacy_migrate.db"
        raw = sqlite3.connect(str(legacy_db))
        raw.executescript(
            """
            CREATE TABLE chats (chat_id TEXT PRIMARY KEY, chat_type TEXT NOT NULL, name TEXT NOT NULL, last_active_at REAL NOT NULL);
            CREATE TABLE memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scope_type TEXT NOT NULL, scope_id TEXT NOT NULL, category TEXT NOT NULL,
                content TEXT NOT NULL, keywords TEXT NOT NULL, search_tokens TEXT NOT NULL,
                importance REAL NOT NULL, confidence REAL NOT NULL, access_count INTEGER NOT NULL,
                created_at REAL NOT NULL, last_accessed_at REAL NOT NULL, expires_at REAL, status TEXT NOT NULL
            );
            CREATE TABLE user_profiles (
                user_id TEXT PRIMARY KEY, last_nickname TEXT NOT NULL DEFAULT '',
                aliases_json TEXT NOT NULL DEFAULT '[]', impression TEXT NOT NULL DEFAULT '',
                familiarity TEXT NOT NULL DEFAULT '陌生', affinity REAL NOT NULL DEFAULT 0.0,
                at_attempt_ts_json TEXT NOT NULL DEFAULT '[]', at_success_ts_json TEXT NOT NULL DEFAULT '[]',
                updated_at REAL NOT NULL
            );
            INSERT INTO user_profiles(user_id, last_nickname, aliases_json, updated_at) VALUES ('1', '同名', '["同名"]', 100.0);
            INSERT INTO user_profiles(user_id, last_nickname, aliases_json, updated_at) VALUES ('2', '同名', '["同名"]', 200.0);
            """
        )
        raw.commit()
        raw.close()

        db = KatBotDB(legacy_db)
        try:
            self.assertEqual(db.get_user_profile("1").canonical_name, "同名")
            self.assertEqual(db.get_user_profile("2").canonical_name, "同名#2")
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
