from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import httpx

from katbot.app import KatBotApp
from katbot.capabilities.base import Capability
from katbot.config import EmbeddingRouteConfig, KatBotConfig, LLMRouteConfig
from katbot.llm.base import LLMBudgetExhausted
from katbot.llm.openai_client import OpenAICompatibleLLMClient
from katbot.state.cli import export_state_bundle_dict, import_state_bundle_dict
from katbot.state.energy import local_day_key
from katbot.store.db import KatBotDB
from katbot.store.models import MemoryItem, WakeReason


class MonthlyBudgetTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.cfg = KatBotConfig(data_dir=Path(self.enterContext(tempfile.TemporaryDirectory())))
        self.cfg.energy.monthly_effective_budget = 10_000
        self.cfg.transport.mode = "mock"
        self.cfg.webui.enabled = False
        self.cfg.rhythm.sleep_start_hour = self.cfg.rhythm.sleep_end_hour = 0
        self.cfg.llm.main = LLMRouteConfig(api_base="https://provider.invalid/v1", model="test-main")
        self.cfg.llm.memory = LLMRouteConfig(api_base="https://provider.invalid/v1", model="test-memory")
        self.cfg.llm.embedding = EmbeddingRouteConfig(
            enabled=True, api_base="https://provider.invalid/v1", model="test-embedding"
        )

    def _app(
        self,
        provider: Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]] | None = None,
    ) -> KatBotApp:
        def unexpected_request(request: httpx.Request) -> httpx.Response:
            self.fail(f"unexpected HTTP request: {request.url}")

        llm = OpenAICompatibleLLMClient(self.cfg.llm)
        llm._client = httpx.AsyncClient(transport=httpx.MockTransport(provider or unexpected_request))
        app = KatBotApp(self.cfg, llm=llm, capabilities=[])
        self.addAsyncCleanup(app.stop)
        return app

    @staticmethod
    def _post_usage(db: KatBotDB, ts: float, tokens: int) -> None:
        db.record_token_usage(
            ts=ts,
            day_key=local_day_key(ts),
            role="main",
            model="test-main",
            prompt_tokens=tokens,
            cached_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            effective_tokens=tokens,
        )

    async def test_day_31_maintenance_keeps_month_ledger_until_rollover(self) -> None:
        july_start = datetime(2026, 7, 1).timestamp()
        july_end = datetime(2026, 7, 31, 23, 55).timestamp()
        august_start = datetime(2026, 8, 1).timestamp()
        self.enterContext(patch("katbot.state.energy.time.time", return_value=july_start))
        app = self._app()
        self._post_usage(app.db, july_start - 60, 300)
        self._post_usage(app.db, july_start, 10_000)
        self._post_usage(app.db, august_start, 500)

        self.assertTrue(app.state.run_rest_maintenance(july_end)[0])
        july = app.state.psyche.energy_engine.evaluate(july_end)
        self.assertEqual(july.used_month, 10_000)
        self.assertTrue(july.month_exhausted)
        self.assertEqual(app.db.sum_effective_tokens_since(0, until_ts=july_start), 0)
        august = app.state.psyche.energy_engine.evaluate(august_start)
        self.assertEqual(august.remaining_month, 9_500)
        self.assertFalse(august.month_exhausted)

    async def test_exhaustion_stops_sessions_submodels_and_embeddings_but_accounts_inflight(self) -> None:
        now = datetime(2026, 7, 14, 12).timestamp()
        self.enterContext(patch("katbot.state.energy.time.time", return_value=now))
        self.cfg.energy.enabled = False
        dispatched = []
        memory_sent = asyncio.Event()
        finish_memory = asyncio.Event()

        async def provider(request: httpx.Request) -> httpx.Response:
            model = json.loads(request.content)["model"]
            dispatched.append(model)
            if model == "test-memory":
                memory_sent.set()
                await finish_memory.wait()
                return httpx.Response(200, json={"usage": {"prompt_tokens": 20}})
            if model == "test-embedding":
                return httpx.Response(200, json={"data": [{"embedding": [1.0]}], "usage": {"total_tokens": 1}})
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "thinking"}}],
                # 4,800 uncached + 1,000 * 0.2 cached + 2,000 * 3 output = 11,000.
                "usage": {"prompt_tokens": 5_800, "prompt_tokens_details": {"cached_tokens": 1_000},
                          "completion_tokens": 2_000, "completion_tokens_details": {"reasoning_tokens": 500}},
            })

        app = self._app(provider)
        pending = asyncio.create_task(app.llm.chat_safe([], role="memory"))
        try:
            await asyncio.wait_for(memory_sent.wait(), timeout=2)
            admin = await app.trigger_manual_wake(reason=WakeReason.ADMIN_MESSAGE)
            self.assertEqual(admin.close_reason, "month_exhausted")
            disabled_snap = app.state.evaluate_psyche().energy
            self.assertEqual(disabled_snap.used_month, 11_000)
            self.assertTrue(disabled_snap.month_exhausted)

            # Refill and an explicit positive adjustment cannot refund billed usage.
            engine = app.state.psyche.energy_engine
            self.assertTrue(engine.adjust_state(refill_all=True).month_exhausted)
            self.assertTrue(engine.adjust_state(month_val=5_000, mode="delta").month_exhausted)
            for reason in (WakeReason.ADMIN_MESSAGE, WakeReason.PLAN_DUE, WakeReason.CUSTOM_HOOK):
                with self.subTest(reason=reason):
                    denied = await app.trigger_manual_wake(reason=reason)
                    self.assertEqual((denied.steps, denied.close_reason), (0, "month_exhausted"))
            for role in ("main", "skim", "memory"):
                with self.subTest(role=role):
                    with self.assertRaises(LLMBudgetExhausted):
                        await app.llm.chat_safe([], role=role)
            self.assertIsNone(await app.llm.embed(["no new request"]))

            finish_memory.set()
            await pending
            self.assertEqual(app.state.evaluate_psyche().energy.used_month, 11_020)
            self.assertEqual(dispatched, ["test-memory", "test-main"])
        finally:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)

        app.state.feed_tokens(2_000, notify_ai=False)
        self.assertEqual(await app.llm.embed(["new credit"]), [[1.0]])
        self.assertEqual(dispatched, ["test-memory", "test-main", "test-embedding"])

    async def test_maintenance_degrades_to_local_and_keeps_due_plan_for_after_credit(self) -> None:
        now = datetime(2026, 7, 14, 12).timestamp()
        self.enterContext(patch("katbot.state.energy.time.time", return_value=now))
        self.cfg.energy.enabled = False
        self.cfg.rhythm.rest_maintenance_interval_sec = 0
        requests = []
        maintenance_results = []

        class MaintenanceEmbedding(Capability):
            async def on_rest_tick(self, app: KatBotApp) -> None:
                maintenance_results.append(await app.llm.embed(["maintenance"]))

        def provider(request: httpx.Request) -> httpx.Response:
            requests.append(request.url.path)
            if request.url.path.endswith("/embeddings"):
                return httpx.Response(200, json={"data": [{"embedding": [1.0]}]})
            return httpx.Response(200, json={"usage": {"prompt_tokens": 1}})

        app = self._app(provider)
        app.register_capability(MaintenanceEmbedding())
        self._post_usage(app.db, now, 10_000)
        app.db.add_plan("仍须提醒", due_at=now - 10)

        self.assertIsNone(await app.scheduler._handle_heartbeat_tick())
        self.assertEqual(maintenance_results, [None])
        self.assertEqual(requests, [])

        app.state.feed_tokens(2_000, notify_ai=False)
        self.assertIsNotNone(await app.scheduler._handle_heartbeat_tick())
        self.assertEqual(app.db.load_last_wake().wake_reason, WakeReason.PLAN_DUE.value)

    async def test_overwrite_reembed_stops_batching_when_month_exhausted(self) -> None:
        now = datetime(2026, 7, 14, 12).timestamp()
        self.enterContext(patch("katbot.state.energy.time.time", return_value=now))
        batches = []

        def provider(request: httpx.Request) -> httpx.Response:
            texts = json.loads(request.content)["input"]
            batches.append(len(texts))
            return httpx.Response(200, json={
                "data": [{"index": i, "embedding": [1.0]} for i, _ in enumerate(texts)],
                "usage": {"total_tokens": 10_000},
            })

        db = KatBotDB(self.cfg.db_path)
        self.addCleanup(db.close)
        for i in range(33):
            db.add_memory(MemoryItem(scope_type="self", scope_id="global", content=f"记忆 {i}"))
        bundle = export_state_bundle_dict(self.cfg, db=db, include_inactive=True)
        client = OpenAICompatibleLLMClient(self.cfg.llm)
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(provider))
        with patch("katbot.state.cli.OpenAICompatibleLLMClient", return_value=client):
            counts = await import_state_bundle_dict(
                self.cfg,
                bundle,
                replace=True,
                reembed=True,
                include_usage=True,
                db=db,
            )
        self.assertEqual(counts["memories"], 33)
        self.assertEqual(batches, [32])
        self.assertEqual(db.sum_effective_tokens_since(now), 10_000)
