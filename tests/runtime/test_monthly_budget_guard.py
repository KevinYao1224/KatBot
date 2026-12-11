from __future__ import annotations
import time
from katbot.store.models import Message

import asyncio
import json
import tempfile
import unittest
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import httpx
from katbot.llm.mock_llm import MockLLMClient
from katbot.transport.mock import MockTransport
from tests.helpers import AsyncTestCase, InProcessWebUIClient, make_test_config

from katbot.app import KatBotApp
from katbot.capabilities.base import Capability
from katbot.config import EmbeddingRouteConfig, KatBotConfig, LLMRouteConfig
from katbot.llm.base import LLMBudgetExhausted
from katbot.llm.openai_client import OpenAICompatibleLLMClient
from katbot.state.cli import export_state_bundle_dict, import_state_bundle_dict
from katbot.state.energy import local_day_key
from katbot.store.db import KatBotDB
from katbot.store.models import MemoryItem, WakeReason


class MonthlyBudgetTests(AsyncTestCase):
    def setUp(self) -> None:
        super().setUp()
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

    async def test_effective_token_kv_cache_weighting_and_monthly_hard_cap(self) -> None:
        """验证等效 Token 加权计费（KV 缓存折扣）与月度硬上限耗尽守恒。"""
        cfg = make_test_config(self._tmp_dir / 'mb_core')
        cfg.data_dir = self._tmp_dir
        cfg.session.max_messages_sent = 2
        cfg.session.max_steps = 8
        cfg.rhythm.sleep_start_hour = 0
        cfg.rhythm.sleep_end_hour = 0
        cfg.energy.monthly_effective_budget = 15_000_000
        llm = MockLLMClient()
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            t0 = time.time()
            snap_fresh = app.state.psyche.energy_engine.evaluate(t0)
            self.assertEqual(snap_fresh.tier, "abundant")
            self.assertTrue(snap_fresh.allow_active)
            self.assertTrue(snap_fresh.allow_skim_llm)
            self.assertIsNotNone(snap_fresh.plan)

            # 记录带 KV 缓存命中的调用：prompt=2000, cached=1000(0.2x), completion=500(3.0x)
            # uncached=1000*1 + cached=1000*0.2 + completion=500*3 = 2700 effective
            eff = app.state.psyche.energy_engine.record_usage(
                role="main",
                model="test-flash",
                prompt_tokens=2000,
                cached_tokens=1000,
                completion_tokens=500,
                now=t0 - 120,
            )
            self.assertAlmostEqual(eff, 2700.0, places=2)

            # 耗尽整个月度硬性总额度后，静置 6 小时仍保持 month_exhausted / critical
            app.state.psyche.energy_engine.record_usage(
                role="main",
                model="test-flash",
                prompt_tokens=15_000_000,
                now=t0,
            )
            snap_empty = app.state.psyche.energy_engine.evaluate(t0 + 6 * 3600, is_admin_wake=True)
            self.assertTrue(snap_empty.month_exhausted)
            self.assertEqual(snap_empty.remaining_month, 0.0)
            self.assertEqual(snap_empty.tier, "critical")
            self.assertEqual(snap_empty.effective_max_steps, 0)
        finally:
            await app.stop()

    async def test_critical_energy_blocks_admin_group_chat_plans_and_webui_no_embedding_spam(self) -> None:
        """验证当月预算耗尽（critical）时暂缓普通/特别私聊与到点计划，且 WebUI 用户详情零远程 Embedding 调用。"""
        
        embed_calls = 0

        class _CountingEmbLLM(MockLLMClient):
            async def embed(self, texts: list[str]) -> list[list[float]] | None:
                nonlocal embed_calls
                embed_calls += 1
                return [[0.5, 0.5] for _ in texts]

        cfg = make_test_config(self._tmp_dir / 'mb_core')
        cfg.data_dir = self._tmp_dir
        cfg.rhythm.sleep_start_hour = 0
        cfg.rhythm.sleep_end_hour = 0
        cfg.energy.monthly_effective_budget = 9_000_000
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0

        llm = _CountingEmbLLM()
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            # 模拟当月额度耗尽进入 critical 档
            app.state.psyche.energy_engine.adjust_state(month_val=0.0, mode="percent")
            self.assertEqual(app.state.psyche.energy_engine.evaluate().tier, "critical")
            app.bus.drain_wakes()

            # 1. 开发者在群里发普通消息（未 @）-> 不触发任何强唤醒
            await transport.inject_message(
                chat_id="group:9900",
                chat_name="测试群",
                sender_id="10000",
                sender_name="开发者",
                content="我在群里和别人正常水群",
            )
            self.assertEqual(app.bus.drain_wakes(), [])

            # 2. 开发者在群里 @Bot -> 与开发者私聊完全等价，即使在 critical 电量下也立即以 ADMIN_MESSAGE 唤醒！
            await transport.inject_message(
                chat_id="group:9900",
                chat_name="测试群",
                sender_id="10000",
                sender_name="开发者",
                content="@Kat 出来聊两句",
                is_at_bot=True,
            )
            at_wakes = app.bus.drain_wakes()
            self.assertEqual(len(at_wakes), 1)
            self.assertEqual(at_wakes[0].reason, WakeReason.ADMIN_MESSAGE)
            self.assertEqual(at_wakes[0].priority, 80)

            # 3. 特别私聊在 critical 档也被暂缓，避免 0 配额空烧 Token
            await transport.inject_message(
                chat_id="private:88888",
                chat_name="特别好友",
                sender_id="88888",
                sender_name="特别好友",
                content="在吗",
            )
            self.assertEqual(app.bus.drain_wakes(), [])

            # 4. 到点计划在 critical 档自动延后，0 Token 跳过
            app.state.plans.add("巡检群聊", delay_minutes=0, chat_id="group:9900")
            tick_out = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNone(tick_out)

            # 5. 开发者私聊（唯一紧急应急通道）-> 立即唤醒！
            await transport.inject_message(
                chat_id="private:10000",
                chat_name="开发者",
                sender_id="10000",
                sender_name="开发者",
                content="紧急检查状态",
            )
            wakes = app.bus.drain_wakes()
            self.assertEqual(len(wakes), 1)
            self.assertEqual(wakes[0].reason, WakeReason.ADMIN_MESSAGE)

            # 6. WebUI /api/users/<uid> 自动刷新绝不触发远程 Embedding，仅 /api/memories/search 才调用
            embed_calls = 0
            async with InProcessWebUIClient(app) as client:
                r_u = await client.get("/api/users/10000")
                self.assertEqual(r_u.status_code, 200)
                self.assertEqual(embed_calls, 0)

                r_rag = await client.get("/api/memories/search", params={"q": "测试"})
                self.assertEqual(r_rag.status_code, 200)
                self.assertEqual(embed_calls, 1)
        finally:
            await app.stop()

if __name__ == "__main__":
    unittest.main()
