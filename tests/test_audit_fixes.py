"""KatBot v1.5.1 审计修复专项测试（覆盖全部 P0、P1 与高价值 P2 修复项）。"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx

from katbot.app import KatBotApp
from katbot.config import (
    KatBotConfig,
    LLMSourceConfig,
    PromptsConfig,
)
from katbot.config_packs import apply_sanitized_payload_to_config
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.llm.openai_client import OpenAICompatibleLLMClient
from katbot.prompts.manager import PromptManager
from katbot.state.cli import export_state_bundle_dict, import_state_bundle_dict
from katbot.state.long_term import LongTermMemoryState, _extract_json
from katbot.state.psyche import RhythmState, TokenEnergyEngine, local_day_key
from katbot.store.db import KatBotDB
from katbot.store.models import (
    LastWakeRecord,
    MemoryItem,
    Message,
    ObservedSpan,
    SessionClosedEvent,
    WakeReason,
    WakeSignal,
)
from katbot.transport.mock import MockTransport
from katbot.transport.onebot_ws import OneBotReverseWSTransport


def _make_cfg(tmp_dir: Path, *, prompts_dir: Path | None = None) -> KatBotConfig:
    repo_root = Path(__file__).resolve().parent.parent
    cfg = KatBotConfig()
    cfg.data_dir = tmp_dir
    cfg.skills_dir = repo_root / "skills"
    cfg.prompts.base_dir = prompts_dir or (repo_root / "prompts")
    cfg.prompts.pack = "Basic"
    cfg.prompts.base_pack = "Basic"
    cfg.llm.provider = "mock"
    cfg.llm.models_file = ""
    cfg.transport.mode = "mock"
    cfg.transport.send_interval_min_sec = 0.0
    cfg.transport.send_interval_max_sec = 0.0
    cfg.bot.self_id = "888888"
    cfg.bot.name = "Kat"
    cfg.bot.admin_ids = ["10000"]
    cfg.bot.special_private_ids = ["20000"]
    cfg.rhythm.message_debounce_sec = 0.0
    cfg.rhythm.sleep_start_hour = 0
    cfg.rhythm.sleep_end_hour = 0
    cfg.session.listen_debounce_sec = 0.0
    cfg.webui.enabled = False
    return cfg


class AuditFixesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp_root = Path(__file__).resolve().parent / "_tmp_audit_fixes"
        if self._tmp_root.exists():
            shutil.rmtree(self._tmp_root, ignore_errors=True)
        self._tmp_root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self._tmp_root.exists():
            shutil.rmtree(self._tmp_root, ignore_errors=True)

    # ------------------------------------------------------------------
    # P0-1: WebUI CSRF Guard & RFC 5987 Content-Disposition
    # ------------------------------------------------------------------

    async def test_p0_1_webui_csrf_guard_and_content_disposition(self) -> None:
        tmp = self._tmp_root / "p0_1"
        cfg = _make_cfg(tmp)
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0

        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        await app.start()
        try:
            assert app.webui is not None
            async with httpx.AsyncClient(base_url=app.webui.url, timeout=5.0) as client:
                # 1. GET / injects <meta name="katbot-csrf" ...>
                r_idx = await client.get("/")
                self.assertEqual(r_idx.status_code, 200)
                self.assertIn(f'<meta name="katbot-csrf" content="{app.webui.csrf_token}"', r_idx.text)

                # 2. Cross-origin Origin rejected with 403
                r_bad_origin = await client.post(
                    "/api/feed",
                    json={"amount": 1000},
                    headers={
                        "Origin": "https://evil.example",
                        "X-KatBot-CSRF": app.webui.csrf_token,
                    },
                )
                self.assertEqual(r_bad_origin.status_code, 403)

                # 3. Cross-origin Referer rejected with 403
                r_bad_ref = await client.post(
                    "/api/feed",
                    json={"amount": 1000},
                    headers={"Referer": "https://evil.example/steal"},
                )
                self.assertEqual(r_bad_ref.status_code, 403)

                # 4. Non-JSON Content-Type (simple form/text CSRF) rejected with 403
                r_text = await client.post(
                    "/api/feed",
                    content='{"amount": 1000}',
                    headers={"Content-Type": "text/plain"},
                )
                self.assertEqual(r_text.status_code, 403)

                r_form = await client.post(
                    "/api/feed",
                    content="amount=1000",
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                self.assertEqual(r_form.status_code, 403)

                # 5. Browser same-origin POST missing or invalid CSRF token rejected with 403
                r_no_csrf = await client.post(
                    "/api/feed",
                    json={"amount": 1000},
                    headers={"Origin": app.webui.url},
                )
                self.assertEqual(r_no_csrf.status_code, 403)

                r_wrong_csrf = await client.post(
                    "/api/feed",
                    json={"amount": 1000},
                    headers={"Origin": app.webui.url, "X-KatBot-CSRF": "wrong-token"},
                )
                self.assertEqual(r_wrong_csrf.status_code, 403)

                # 6. Browser same-origin POST with valid CSRF token succeeds
                r_browser_ok = await client.post(
                    "/api/feed",
                    json={"amount": 2000, "note": "browser"},
                    headers={"Origin": app.webui.url, "X-KatBot-CSRF": app.webui.csrf_token},
                )
                self.assertEqual(r_browser_ok.status_code, 200)

                # 7. Programmatic localhost JSON POST without Origin/Referer succeeds
                r_prog_ok = await client.post("/api/feed", json={"amount": 3000, "note": "cli"})
                self.assertEqual(r_prog_ok.status_code, 200)

                # 8. RFC 5987 UTF-8 Content-Disposition on non-ASCII export filename
                r_exp = await client.get(
                    "/api/config/export", params={"fmt": "toml", "name": "中文配置包"}
                )
                self.assertEqual(r_exp.status_code, 200)
                cd = r_exp.headers.get("content-disposition", "")
                self.assertIn("filename*=UTF-8''", cd)
                self.assertIn('filename="', cd)
        finally:
            await app.stop()

    # ------------------------------------------------------------------
    # P0-2: Path Traversal Fixes (WebUI Prompts + PromptManager Include)
    # ------------------------------------------------------------------

    async def test_p0_2_path_traversal_blocked(self) -> None:
        tmp = self._tmp_root / "p0_2"
        prompts_dir = tmp / "prompts"
        basic_dir = prompts_dir / "Basic"
        sibling_dir = prompts_dir / "BasicEvil"
        outside_file = tmp / "secret.md"
        basic_dir.mkdir(parents=True, exist_ok=True)
        sibling_dir.mkdir(parents=True, exist_ok=True)
        outside_file.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")
        (sibling_dir / "leak.md").write_text("SIBLING_SECRET", encoding="utf-8")
        (basic_dir / "system.md").write_text(
            f"Hello {{{outside_file.resolve().as_posix()}}} end", encoding="utf-8"
        )

        # 1. PromptManager blocks absolute include outside base_dir
        pm = PromptManager(PromptsConfig(base_dir=prompts_dir, pack="Basic", base_pack="Basic"))
        rendered = pm.render("system", {"bot_name": "Kat"})
        self.assertNotIn("TOP_SECRET_OUTSIDE", rendered)
        self.assertIn("Hello", rendered)

        # 2. WebUI _safe_prompt_relpath & _read/_save reject drive letters, absolute paths, and ..
        cfg = _make_cfg(tmp / "data", prompts_dir=prompts_dir)
        cfg.webui.enabled = True
        cfg.webui.port = 0
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            assert app.webui is not None
            for bad_path in (
                "C:\\Windows\\win.ini.md",
                "D:evil.md",
                "/etc/passwd.md",
                "../BasicEvil/leak.md",
                "sub/../../secret.md",
                "a\x00b.md",
            ):
                with self.assertRaises(ValueError):
                    app.webui._safe_prompt_relpath(bad_path)
                with self.assertRaises(ValueError):
                    app.webui._read_prompt_file(pack="Basic", rel_path=bad_path)
                with self.assertRaises(ValueError):
                    app.webui._save_prompt_file(pack="Basic", rel_path=bad_path, content="x")
        finally:
            await app.stop()

    # ------------------------------------------------------------------
    # P0-3: OneBot send_message status check + WS disconnect & payload guards
    # ------------------------------------------------------------------

    async def test_p0_3_onebot_send_status_and_ws_disconnect(self) -> None:
        cfg = _make_cfg(self._tmp_root / "p0_3")
        tr = OneBotReverseWSTransport(cfg.transport, cfg.bot)

        # 1. send_message raises RuntimeError on non-ok status or non-zero retcode
        async def _fail_status(action: str, params: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
            return {"status": "failed", "retcode": 100, "wording": "群已禁言"}

        tr._call_api = _fail_status  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError) as cm:
            await tr.send_message("group:1234", "hi")
        self.assertIn("群已禁言", str(cm.exception))

        async def _fail_retcode(action: str, params: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
            return {"status": "ok", "retcode": 1200, "msg": "rate_limited"}

        tr._call_api = _fail_retcode  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            await tr.send_message("group:1234", "hi")

        async def _ok_send(action: str, params: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
            return {"status": "ok", "retcode": 0, "data": {"message_id": 98765}}

        tr._call_api = _ok_send  # type: ignore[method-assign]
        mid = await tr.send_message("group:1234", "hi")
        self.assertEqual(mid, "98765")

        # 2. _handle_connection handles non-dict JSON, fails pending_echo on disconnect, guards group_id=None
        received: list[Message] = []

        async def _on_msg(m: Message, name: str) -> None:
            received.append(m)

        tr.set_on_message(_on_msg)

        class _FakeWS:
            def __init__(self, frames: list[str]) -> None:
                self._frames = frames

            def __aiter__(self):
                return self

            async def __anext__(self) -> str:
                if not self._frames:
                    raise StopAsyncIteration
                return self._frames.pop(0)

            async def close(self, **_kwargs: Any) -> None:
                pass

        loop = asyncio.get_running_loop()
        pending_fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        tr._pending_echo["echo_hanging"] = pending_fut

        fake_ws = _FakeWS(
            [
                json.dumps([1, 2, 3]),  # non-dict JSON
                json.dumps(
                    {
                        "post_type": "message",
                        "message_type": "group",
                        "group_id": None,
                        "user_id": 111,
                        "message": "bad group",
                    }
                ),
            ]
        )
        # Skip the connection's real group-list API request in this test.
        with patch.object(tr, "_sync_group_list", return_value=None):
            await tr._handle_connection(fake_ws)
            await tr.stop()

        self.assertEqual(received, [])
        self.assertTrue(pending_fut.done())
        with self.assertRaises(ConnectionError):
            pending_fut.result()

    # ------------------------------------------------------------------
    # P0-4: Transactional State Import + Batched --reembed
    # ------------------------------------------------------------------

    async def test_p0_4_transactional_import_and_batched_reembed(self) -> None:
        tmp = self._tmp_root / "p0_4"
        cfg = _make_cfg(tmp)
        db = KatBotDB(cfg.db_path)
        try:
            db.add_memory(MemoryItem(scope_type="self", scope_id="global", content="原始珍贵记忆"))
            self.assertEqual(db.get_table_counts()["memories"], 1)

            # 1. Malformed embedding_b64 must fail BEFORE wiping DB
            corrupt_bundle = export_state_bundle_dict(cfg, db=db)
            corrupt_bundle["memories"][0]["embedding_b64"] = "!!!NOT_VALID_BASE64!!!"
            with self.assertRaisesRegex(ValueError, "base64|Base64|Only"):
                await import_state_bundle_dict(cfg, corrupt_bundle, replace=True, db=db)
            mems_after_bad = db.list_active_memories(limit=10)
            self.assertEqual(len(mems_after_bad), 1)
            self.assertEqual(mems_after_bad[0].content, "原始珍贵记忆")

            # 2. Mid-transaction DB error must roll back replace=True clears completely
            valid_bundle = export_state_bundle_dict(cfg, db=db)
            valid_bundle["memories"] = [{"content": "新记忆1"}, {"content": "新记忆2"}]
            valid_bundle["scope"]["counts"]["memories"] = 2
            call_count = 0
            orig_add = db.add_memory_raw

            def _boom_on_second(item: MemoryItem, *, embedding_blob: bytes | None = None) -> MemoryItem:
                nonlocal call_count
                call_count += 1
                if call_count == 2:
                    raise RuntimeError("simulated disk full")
                return orig_add(item, embedding_blob=embedding_blob)

            with patch.object(db, "add_memory_raw", side_effect=_boom_on_second):
                with self.assertRaises(RuntimeError):
                    await import_state_bundle_dict(cfg, valid_bundle, replace=True, db=db)

            # Original memory must still be intact after rollback!
            mems_after_rb = db.list_active_memories(limit=10)
            self.assertEqual(len(mems_after_rb), 1)
            self.assertEqual(mems_after_rb[0].content, "原始珍贵记忆")

            # 3. Batched --reembed splits 70 items into chunks of [32, 32, 6]
            batch_sizes: list[int] = []

            class _BatchLLM(MockLLMClient):
                async def embed(self, texts: list[str]) -> list[list[float]] | None:
                    batch_sizes.append(len(texts))
                    return [[0.5, 0.5] for _ in texts]

            big_bundle = export_state_bundle_dict(cfg, db=db)
            big_bundle["memories"] = [{"content": f"记忆条目 #{i}"} for i in range(70)]
            big_bundle["scope"]["counts"]["memories"] = 70
            counts = await import_state_bundle_dict(
                cfg,
                big_bundle,
                replace=True,
                reembed=True,
                db=db,
                llm_client=_BatchLLM(),
            )
            self.assertEqual(counts["memories"], 70)
            self.assertEqual(batch_sizes, [32, 32, 6])
        finally:
            db.close()

    # ------------------------------------------------------------------
    # P0-5 + P1-5 + P1-6: ODE Fast-Forward, Cold-Start Feed No Double-Count, Budget Hot-Reload
    # ------------------------------------------------------------------

    async def test_p0_5_p1_5_p1_6_ode_fast_forward_feed_and_budget_hot_reload(self) -> None:
        tmp = self._tmp_root / "ode"
        cfg = _make_cfg(tmp)
        cfg.energy.monthly_effective_budget = 10_000_000
        cfg.energy.weekly_effective_budget = 3_000_000
        cfg.energy.daily_effective_budget = 600_000
        cfg.energy.hourly_effective_budget = 150_000
        db = KatBotDB(cfg.db_path)
        try:
            eng = TokenEnergyEngine(db, cfg.energy, cfg.session, cfg.rhythm)
            t0 = 1_700_000_000.0  # 2023-11

            # 1. P0-5: 24-month jump finishes in < 50ms and refills pools
            db.set_state(
                "energy_reservoirs",
                {
                    "month_key": "2023-11",
                    "month_rem": 100.0,
                    "week_rem": 50.0,
                    "day_rem": 20.0,
                    "hour_rem": 0.0,
                    "updated_at": t0,
                    "monthly_budget": 10_000_000,
                },
            )
            t_2yr = t0 + 730.0 * 86400.0
            start_perf = time.perf_counter()
            snap_2yr = eng.evaluate(t_2yr)
            elapsed_ms = (time.perf_counter() - start_perf) * 1000.0
            self.assertLess(elapsed_ms, 50.0)
            self.assertGreaterEqual(snap_2yr.remaining_month, 9_999_999.0)
            self.assertGreater(snap_2yr.hour_energy_pct, 99.0)

            # 2. P0-5: Invalid updated_at (<=0 or far future) re-hydrates cleanly
            db.set_state(
                "energy_reservoirs",
                {
                    "month_key": "2023-11",
                    "month_rem": 123.0,
                    "week_rem": 123.0,
                    "day_rem": 123.0,
                    "hour_rem": 123.0,
                    "updated_at": t_2yr + 99999.0,
                    "monthly_budget": 10_000_000,
                },
            )
            snap_rehyd = eng.evaluate(t_2yr)
            self.assertGreater(snap_rehyd.remaining_month, 9_000_000.0)

            # 3. P1-6: Hot-reloading monthly_effective_budget shifts remaining_month
            t_cur = 1_760_000_000.0
            db.delete_state("energy_reservoirs")
            db.clear_token_usage()
            db.clear_token_feeds()
            eng.record_usage(role="main", model="m", prompt_tokens=200_000, now=t_cur)
            snap_before = eng.evaluate(t_cur)
            self.assertAlmostEqual(snap_before.remaining_month, 9_800_000.0, delta=10.0)

            cfg.energy.monthly_effective_budget = 6_000_000
            snap_after = eng.evaluate(t_cur)
            self.assertAlmostEqual(snap_after.remaining_month, 5_800_000.0, delta=10.0)

            # 4. P1-5: Cold-start feed does NOT double-count amount
            cfg.energy.monthly_effective_budget = 10_000_000
            db.delete_state("energy_reservoirs")
            db.clear_token_usage()
            db.clear_token_feeds()
            # Insert prior usage without energy_reservoirs
            db.record_token_usage(
                ts=t_cur - 600.0,
                day_key=local_day_key(t_cur),
                role="main",
                model="m",
                prompt_tokens=100_000,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                effective_tokens=100_000.0,
            )
            self.assertIsNone(db.get_state("energy_reservoirs"))
            db.add_token_feed(
                day_key=local_day_key(t_cur),
                amount=50_000,
                mood_bonus=3.0,
                note="加鸡腿",
                created_at=t_cur,
            )
            eng.apply_feed(50_000, now=t_cur)
            snap_fed = eng.evaluate(t_cur)
            # Expected: 10,000,000 - 100,000 + 50,000 = 9,950,000 (NOT 10,000,000!)
            self.assertAlmostEqual(snap_fed.remaining_month, 9_950_000.0, delta=10.0)
        finally:
            db.close()

    # ------------------------------------------------------------------
    # P1-1: PLAN_DUE Sleep Guard & Exponential Backoff
    # ------------------------------------------------------------------

    async def test_p1_1_plan_due_sleep_guard_and_backoff(self) -> None:
        tmp = self._tmp_root / "p1_1"
        cfg = _make_cfg(tmp)
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(tool_calls=[ToolCall("c1", "close_session", {"short_term_memo": "ok"})]),
                LLMResponse(tool_calls=[ToolCall("c2", "close_session", {"short_term_memo": "ok"})]),
                LLMResponse(tool_calls=[ToolCall("c3", "close_session", {"short_term_memo": "ok"})]),
            ]
        )
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            plan = app.db.add_plan("记得提醒群友喝水", due_at=time.time() - 10.0, chat_id="group:1")

            # 1. While sleeping, PLAN_DUE must NOT wake
            app.state.psyche.rhythm.state = RhythmState.SLEEPING
            import datetime
            cur_h = datetime.datetime.now().hour
            cfg.rhythm.sleep_start_hour = cur_h
            cfg.rhythm.sleep_end_hour = (cur_h + 2) % 24
            res_sleep = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNone(res_sleep)

            # 2. Awake: 1st reminder wakes
            cfg.rhythm.sleep_start_hour = 0
            cfg.rhythm.sleep_end_hour = 0
            app.state.psyche.rhythm.state = RhythmState.RESTING
            res1 = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNotNone(res1)
            self.assertEqual(app.scheduler._plan_reminded[plan.id][1], 1)

            # Immediately after: suppressed by 30m backoff
            res1_dup = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNone(res1_dup)

            # Simulate 31m elapsed -> 2nd reminder wakes
            app.scheduler._plan_reminded[plan.id] = (time.time() - 1860.0, 1)
            res2 = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNotNone(res2)
            self.assertEqual(app.scheduler._plan_reminded[plan.id][1], 2)

            # Simulate 1h elapsed (< 2h backoff) -> suppressed
            app.scheduler._plan_reminded[plan.id] = (time.time() - 3600.0, 2)
            res2_dup = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNone(res2_dup)

            # Simulate 2h+1m elapsed -> 3rd reminder wakes
            app.scheduler._plan_reminded[plan.id] = (time.time() - 7260.0, 2)
            res3 = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNotNone(res3)
            self.assertEqual(app.scheduler._plan_reminded[plan.id][1], 3)

            # After 3 reminders: never wakes again, and expires after 6h
            app.scheduler._plan_reminded[plan.id] = (time.time() - 22000.0, 3)
            res4 = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNone(res4)
            self.assertEqual(app.db.list_pending_plans(), [])
        finally:
            await app.stop()

    # ------------------------------------------------------------------
    # P1-2: Admin Group @ Exempt & Gate Ordering (sleep/cooldown before roll)
    # ------------------------------------------------------------------

    async def test_p1_2_admin_at_exempt_and_gate_ordering(self) -> None:
        tmp = self._tmp_root / "p1_2"
        cfg = _make_cfg(tmp)
        cfg.rhythm.at_wake_cooldown_sec = 60.0
        cfg.rhythm.ignore_at_during_sleep = True
        cfg.profiles.base_at_accept_prob = 0.0
        cfg.profiles.min_at_accept_prob = 0.0

        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            # 1. P1-2: During cooldown, normal user @ does NOT pollute at_attempt_ts
            app.scheduler._last_at_wake_at = time.time()
            await transport.inject_message(
                chat_id="group:501",
                chat_name="测试群",
                sender_id="u_norm",
                sender_name="普通人",
                content="@你 嗨",
                is_at_bot=True,
            )
            prof_cd = app.db.get_user_profile("u_norm")
            self.assertIsNotNone(prof_cd)
            assert prof_cd is not None
            self.assertEqual(len(prof_cd.at_attempt_ts), 0)
            self.assertEqual(app.bus.drain_wakes(), [])

            # 2. P1-2: Admin group @ bypasses BOTH cooldown AND sleep!
            import datetime
            cur_h = datetime.datetime.now().hour
            cfg.rhythm.sleep_start_hour = cur_h
            cfg.rhythm.sleep_end_hour = (cur_h + 2) % 24
            app.state.psyche.rhythm.state = RhythmState.SLEEPING

            await transport.inject_message(
                chat_id="group:501",
                chat_name="测试群",
                sender_id="10000",  # admin
                sender_name="开发者",
                content="@你 睡着也回我",
                is_at_bot=True,
            )
            wakes_admin = app.bus.drain_wakes()
            self.assertEqual(len(wakes_admin), 1)
            self.assertEqual(wakes_admin[0].reason, WakeReason.ADMIN_MESSAGE)

            # 3. P1-2: Normal user private DM during sleep also does NOT pollute at_attempt_ts
            await transport.inject_message(
                chat_id="private:u_dm",
                chat_name="私聊路人",
                sender_id="u_dm",
                sender_name="私聊路人",
                content="半夜私聊",
            )
            prof_dm = app.db.get_user_profile("u_dm")
            self.assertIsNotNone(prof_dm)
            assert prof_dm is not None
            self.assertEqual(len(prof_dm.at_attempt_ts), 0)
        finally:
            await app.stop()

    # ------------------------------------------------------------------
    # P1-4: DB Index + /api/users Batch Evaluation (No N+1)
    # ------------------------------------------------------------------

    async def test_p1_4_db_index_and_users_batch_no_n_plus_1(self) -> None:
        tmp = self._tmp_root / "p1_4"
        cfg = _make_cfg(tmp)
        cfg.webui.enabled = True
        cfg.webui.port = 0
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            # Verify index exists
            idx_row = app.db._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_messages_sender_time'"
            ).fetchone()
            self.assertIsNotNone(idx_row)

            # Seed 10 users with normal messages
            for i in range(10):
                uid = f"u_{i}"
                for j in range(i + 1):
                    await transport.inject_message(
                        chat_id="group:700",
                        chat_name="大群",
                        sender_id=uid,
                        sender_name=f"群友{i}",
                        content=f"hello {j}",
                    )

            # Ensure _build_users does NOT call per-user count_user_normal_messages_since
            assert app.webui is not None
            with patch.object(
                app.db,
                "count_user_normal_messages_since",
                side_effect=AssertionError("N+1 per-user query should not be called!"),
            ):
                users_payload = app.webui._build_users()

            by_uid = {u["user_id"]: u for u in users_payload["users"]}
            self.assertEqual(len(by_uid), 10)
            for i in range(10):
                self.assertEqual(by_uid[f"u_{i}"]["at_gate"]["normal_msgs_60m"], i + 1)
        finally:
            await app.stop()

    # ------------------------------------------------------------------
    # P1-7: WebUI source switch clears inline api_base/api_key + clamping
    # ------------------------------------------------------------------

    def test_p1_7_source_switch_clears_inline_and_clamps(self) -> None:
        cfg = _make_cfg(self._tmp_root / "p1_7")
        cfg.llm.sources["src_a"] = LLMSourceConfig(api_base="https://a.invalid/v1", api_key="key_a")
        cfg.llm.sources["src_b"] = LLMSourceConfig(api_base="https://b.invalid/v1", api_key="key_b")
        cfg.llm.main.source = "src_a"
        cfg.llm.main.api_base = "https://stale-inline.invalid/v1"
        cfg.llm.main.api_key = "stale-inline-key"

        apply_sanitized_payload_to_config(
            cfg,
            {
                "llm_preset": {
                    "main": {"source": "src_b", "model": "model-b"},
                    "embedding": {"enabled": True, "source": "src_b", "model": "emb-b"},
                },
                "session": {"max_duration_sec": -50},
                "horizon": {"near_max_messages": 0, "dynamic_near_max_mult": 0.1},
                "memory": {"default_half_life_days": -10, "recall_default_top_k": 999},
            },
        )
        self.assertEqual(cfg.llm.main.api_base, "")
        self.assertEqual(cfg.llm.main.api_key, "")
        resolved = cfg.llm.route("main")
        self.assertEqual(resolved.api_base, "https://b.invalid/v1")
        self.assertEqual(resolved.api_key, "key_b")

        self.assertGreaterEqual(cfg.session.max_duration_sec, 10.0)
        self.assertGreaterEqual(cfg.horizon.near_max_messages, 5)
        self.assertGreaterEqual(cfg.horizon.dynamic_near_max_mult, 1.0)
        self.assertGreaterEqual(cfg.memory.default_half_life_days, 1.0)
        self.assertLessEqual(cfg.memory.recall_default_top_k, 30)

    # ------------------------------------------------------------------
    # P1-8: Memory Decay ASC + TTL Archive + Trigger UPDATE OF search_tokens
    # ------------------------------------------------------------------

    def test_p1_8_decay_asc_ttl_and_fts_trigger(self) -> None:
        cfg = _make_cfg(self._tmp_root / "p1_8")
        db = KatBotDB(cfg.db_path)
        try:
            trig = db._conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='memories_au'"
            ).fetchone()
            self.assertIsNotNone(trig)
            self.assertIn("UPDATE OF search_tokens", str(trig["sql"]))

            now = time.time()
            # 1 expired TTL memory
            exp_mem = db.add_memory(
                MemoryItem(
                    scope_type="self",
                    scope_id="global",
                    content="已过期的临时感冒记录",
                    importance=0.9,
                    created_at=now - 86400,
                    last_accessed_at=now,
                    expires_at=now - 10.0,
                )
            )
            # 1 very old decayed memory
            old_mem = db.add_memory(
                MemoryItem(
                    scope_type="self",
                    scope_id="global",
                    category="episode",
                    content="很久以前忘记的小事",
                    importance=0.2,
                    created_at=now - 200 * 86400,
                    last_accessed_at=now - 200 * 86400,
                )
            )
            # 1 fresh memory
            fresh_mem = db.add_memory(
                MemoryItem(
                    scope_type="self",
                    scope_id="global",
                    content="今天刚记住的重要事情",
                    importance=0.9,
                    created_at=now,
                    last_accessed_at=now,
                )
            )
            ltm = LongTermMemoryState(db, MockLLMClient(), cfg.memory, cfg.horizon)
            archived_cnt = ltm.run_decay_maintenance()
            self.assertEqual(archived_cnt, 2)

            rows = {m.id: m.status for m, _ in db.list_memories_with_embeddings(status="all")}
            self.assertEqual(rows[exp_mem.id], "archived")
            self.assertEqual(rows[old_mem.id], "archived")
            self.assertEqual(rows[fresh_mem.id], "active")
        finally:
            db.close()

    # ------------------------------------------------------------------
    # P1-9: glance_keyword Per-Chat min_seq + Newest Skipped Unread
    # ------------------------------------------------------------------

    async def test_p1_9_glance_keyword_per_chat_offset_and_newest_unread(self) -> None:
        tmp = self._tmp_root / "p1_9"
        cfg = _make_cfg(tmp)
        cfg.horizon.mid_max_messages = 30
        cfg.horizon.dynamic_unread_near_ratio = 0.0
        cfg.horizon.open_chat_latest_count = 5

        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(
                    tool_calls=[
                        ToolCall("sk1", "load_skill", {"skill_name": "chat_extras"})
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall("g1", "glance_keyword", {"chat_id": "group:quiet", "keyword": "秘密暗号"})
                    ]
                ),
                LLMResponse(tool_calls=[ToolCall("o1", "open_chat", {"chat_id": "group:busy"})]),
                LLMResponse(tool_calls=[ToolCall("c1", "close_session", {"short_term_memo": "done"})]),
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            # 1. Put 3 messages in quiet group including keyword
            await transport.inject_message(
                chat_id="group:quiet",
                chat_name="安静群",
                sender_id="u1",
                sender_name="阿静",
                content="这是秘密暗号123",
            )
            # Flood 520 messages into busy group to push global seq way ahead!
            for i in range(520):
                app.db.append_message(
                    Message(
                        chat_id="group:busy",
                        chat_type="group",
                        sender_id="u2",
                        sender_name="话痨",
                        content=f"刷屏消息 #{i}",
                    ),
                    chat_name="刷屏大群",
                )
            # Add 1 more message in quiet group so quiet's latest_seq is > 520 while quiet only has 2 msgs
            await transport.inject_message(
                chat_id="group:quiet",
                chat_name="安静群",
                sender_id="u1",
                sender_name="阿静",
                content="安静群最新一句",
            )

            await app.trigger_manual_wake()
            tool_outputs = [
                m["content"]
                for c in llm.call_history
                if c["role"] == "main"
                for m in c["messages"]
                if m["role"] == "tool"
            ]
            self.assertIn("chat_extras", tool_outputs[0])
            self.assertIn("秘密暗号123", tool_outputs[1])
            # And in busy group (520 msgs, latest 5 shown, 515 skipped), earlier_unread_cnt capped at newest 500
            self.assertIn("约 500 条更早的未读消息", tool_outputs[2])
        finally:
            await app.stop()

    # ------------------------------------------------------------------
    # P1-10: Consolidation Lock, Deferred Spans Retained on Failure, Malformed Op Isolation, _extract_json
    # ------------------------------------------------------------------

    async def test_p1_10_consolidation_hardening(self) -> None:
        # 1. _extract_json handles fenced markdown + extra text
        raw_fenced = (
            '好的，这是提取结果：\n```json\n{"operations": [{"action": "ADD", "content": "测试"}], "profile_updates": []}\n```\n'
            "注意：{这里有无关花括号}"
        )
        parsed = _extract_json(raw_fenced)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(len(parsed["operations"]), 1)

        tmp = self._tmp_root / "p1_10"
        cfg = _make_cfg(tmp)
        db = KatBotDB(cfg.db_path)
        try:
            m1 = db.append_message(
                Message(chat_id="group:1", chat_type="group", sender_id="u1", sender_name="小明", content="我爱喝拿铁"),
                chat_name="咖啡群",
            )

            class _FlakyLLM(MockLLMClient):
                def __init__(self) -> None:
                    super().__init__()
                    self.calls = 0

                async def chat(self, *args: Any, **kwargs: Any) -> LLMResponse:
                    self.calls += 1
                    if self.calls == 1:
                        raise RuntimeError("temporary 503")
                    return LLMResponse(
                        content=json.dumps(
                            {
                                "operations": [
                                    {"action": "ADD", "content": "坏条目", "importance": "not-a-float"},
                                    {"action": "ADD", "content": "小明爱喝拿铁", "importance": 0.8},
                                ],
                                "profile_updates": [],
                            },
                            ensure_ascii=False,
                        )
                    )

            cfg.memory.consolidation_schedule = "realtime"
            flaky = _FlakyLLM()
            ltm = LongTermMemoryState(db, flaky, cfg.memory, cfg.horizon)
            ev = SessionClosedEvent(
                session_id="s1",
                started_at=time.time() - 5,
                ended_at=time.time(),
                close_reason="model_closed",
                observed_spans=[
                    ObservedSpan(chat_id="group:1", chat_type="group", start_seq=m1.seq, end_seq=m1.seq)
                ],
                short_term_memo="聊咖啡",
            )

            # First call fails -> spans MUST remain in _deferred_spans!
            res1 = await ltm.handle_session_closed(ev, consolidation_mode="normal")
            self.assertEqual(res1["applied"], 0)
            self.assertEqual(len(ltm._deferred_spans), 1)

            # Second call succeeds -> retries deferred span, skips malformed op, saves valid op!
            ev2 = SessionClosedEvent(
                session_id="s2",
                started_at=time.time(),
                ended_at=time.time(),
                close_reason="model_closed",
                observed_spans=[],
            )
            res2 = await ltm.handle_session_closed(ev2, consolidation_mode="normal")
            self.assertEqual(res2["applied"], 1)
            self.assertEqual(len(ltm._deferred_spans), 0)
            mems = db.list_active_memories(limit=10)
            self.assertEqual(len(mems), 1)
            self.assertEqual(mems[0].content, "小明爱喝拿铁")
        finally:
            db.close()

    # ------------------------------------------------------------------
    # P1-11: Dual Deadband Adaptive Controller Math Fixes
    # ------------------------------------------------------------------

    async def test_p1_11_adaptive_controller_math(self) -> None:
        tmp = self._tmp_root / "p1_11"
        cfg = _make_cfg(tmp)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            t0 = 1_760_000_000.0
            mood = app.state.psyche.mood
            # 1. Exact analytic average after 200h idle converges very close to baseline (50.0)
            ema_after_200h = mood._evolve_ema(
                prev_ema=50.0, prev_score=95.0, cur_score=50.0, dt_hours=200.0
            )
            # Midpoint approximation would have returned ~72.1; exact analytic average is ~51.9
            self.assertLess(ema_after_200h, 55.0)

            # 2. sample_long_term called twice at identical timestamp does NOT double-step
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
            m2 = mood.sample_long_term(now=t0 + 3600.0)  # dt == 0
            self.assertEqual(m1.pos_gain, m2.pos_gain)
            self.assertEqual(m1.delta_bias, m2.delta_bias)

            # 3. EnergyPaceController tiny dt (5s) does NOT jump by 6.9%
            app.db.set_state(
                "energy_adaptive",
                {
                    "energy_ema": 0.50,
                    "tick_pace_mult": 1.0,
                    "at_willingness_mult": 1.0,
                    "proactive_pace_mult": 1.0,
                    "updated_at": t0,
                },
            )
            e_low = app.state.psyche.energy_engine.evaluate(t0)
            e_low.hour_energy = 0.0
            e_low.day_energy = 0.0
            ea_tiny = app.state.psyche.energy_pace.sample(e_low, now=t0 + 5.0, is_sleeping=False)
            self.assertGreater(ea_tiny.energy_ema, 0.49)  # moved < 1%, not 6.9%!
        finally:
            await app.stop()

    # ------------------------------------------------------------------
    # P2 Fixes: Session cancel, empty group proactive, short_term label, context sleep desc, openai_client args
    # ------------------------------------------------------------------

    async def test_p2_high_value_fixes(self) -> None:
        tmp = self._tmp_root / "p2"
        cfg = _make_cfg(tmp)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            # 1. proactive.py skips groups with 0 messages
            app.db.upsert_chat("group:empty", "group", "空群")
            ev_pro = app.state.evaluate_proactive()
            self.assertEqual([c.chat_id for c in ev_pro.candidates], [])

            # 2. short_term.py renders PROACTIVE_TOPIC in Chinese
            now = time.time()
            lw = LastWakeRecord(
                session_id="s_pro",
                wake_reason=WakeReason.PROACTIVE_TOPIC.value,
                close_reason="cancelled",
                steps=1,
                messages_sent=0,
                started_at=now - 10,
                ended_at=now - 5,
            )
            sec = app.state.short_term.format_wake_section(last_wake=lw, now=now)
            self.assertIn("主动挑起话题", sec)
            self.assertIn("中断取消收尾", sec)

            # 3. context.py heartbeat_desc distinguishes sleeping vs resting vs active
            app.state.psyche.rhythm.state = RhythmState.SLEEPING
            obs_sleep = app.context_builder.build_wake_observation(
                WakeSignal(reason=WakeReason.HEARTBEAT)
            )
            self.assertIn("深夜休眠期", obs_sleep)
            self.assertNotIn("活跃期巡检", obs_sleep)

            # 4. session.py handles CancelledError cleanly & skips background consolidation
            class _SlowLLM(MockLLMClient):
                async def chat(self, *args: Any, **kwargs: Any) -> LLMResponse:
                    await asyncio.sleep(5.0)
                    return LLMResponse(content="never")

            closed_events: list[SessionClosedEvent] = []

            async def _on_closed(ev: SessionClosedEvent) -> None:
                closed_events.append(ev)

            app.bus.on_session_closed(_on_closed)
            app.session_runner._llm = _SlowLLM()
            task = asyncio.create_task(
                app.session_runner.run(WakeSignal(reason=WakeReason.HEARTBEAT))
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0.05)
            self.assertEqual(closed_events, [])
            saved_lw = app.db.load_last_wake()
            self.assertIsNotNone(saved_lw)
            assert saved_lw is not None
            self.assertEqual(saved_lw.close_reason, "cancelled")

            # 5. openai_client.py downgrades non-dict JSON arguments (e.g. JSON list) to {}
            client = OpenAICompatibleLLMClient(cfg.llm)

            class _FakeResp:
                def raise_for_status(self) -> None:
                    pass

                def json(self) -> dict[str, Any]:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "tc1",
                                            "function": {"name": "open_chat", "arguments": "[1, 2, 3]"},
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }

            class _FakeHttpClient:
                async def post(self, *args: Any, **kwargs: Any) -> _FakeResp:
                    return _FakeResp()

                async def aclose(self) -> None:
                    pass

            client._client = _FakeHttpClient()
            llm_resp = await client.chat([{"role": "user", "content": "hi"}])
            self.assertEqual(llm_resp.tool_calls[0].arguments, {})
            await client.close()
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
