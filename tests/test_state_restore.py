from __future__ import annotations

import copy
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from katbot.config import KatBotConfig
from katbot.state.cli import export_state_bundle_dict, import_state_bundle_dict
from katbot.state.energy import local_day_key, local_month_bounds
from katbot.state.psyche import PsycheStateManager
from katbot.store.db import KatBotDB
from katbot.store.models import HandoffState, MemoryItem
from katbot.webui.server import WebUIServer


class StateRestoreTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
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
        live = PsycheStateManager(self.db, self.cfg.rhythm, self.cfg.energy, self.cfg.session, full_cfg=self.cfg)
        self.assertEqual(live.evaluate(now).energy.msgs_15m, 1)
        app_state = SimpleNamespace(psyche=live)

        invalid = copy.deepcopy(bundle)
        invalid["psyche"]["mood"]["score"] = "not a number"
        with self.assertRaisesRegex(ValueError, "无法初始化"):
            await import_state_bundle_dict(self.cfg, invalid, replace=True, db=self.db, app_state=app_state)
        self.assertEqual([row.content for row in self.db.list_active_memories()], ["remove"])
        self.assertEqual(live.evaluate(now).energy.msgs_15m, 1)

        await import_state_bundle_dict(self.cfg, bundle, replace=True, db=self.db, app_state=app_state)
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
        async with httpx.AsyncClient(base_url=server.url, timeout=3.0, trust_env=False) as client:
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
