"""WebUI API, CSRF/HTTP wire security, path-traversal guards, pricing, analytics, and memory purge tests."""

from __future__ import annotations

import time
import unittest
from unittest.mock import patch
from pathlib import Path
from typing import Any

from katbot.app import KatBotApp
from katbot.capabilities.fun_dice import FunDiceCapability
from katbot.config import KatBotConfig, LLMConfig, LLMSourceConfig, ModelPricingConfig, PromptsConfig
from katbot.config_packs import ConfigPackManager, apply_sanitized_payload_to_config
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.prompts.manager import PromptManager
from katbot.state.cli import export_state_bundle_dict, import_state_bundle_dict
from katbot.store.db import KatBotDB
from katbot.store.models import MemoryItem, Message, ObservedSpan, WakeReason
from katbot.transport.mock import MockTransport
from katbot.webui.server import WebUIServer, _content_disposition_attachment
from tests.helpers import AsyncTestCase, InProcessWebUIClient, make_local_http_client, make_test_config


class WebUIAndSecurityTests(AsyncTestCase):
    async def test_p0_1_webui_csrf_guard_and_content_disposition(self) -> None:
        tmp = self._tmp_dir / "p0_1"
        cfg = make_test_config(tmp)
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0

        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        await app.start()
        try:
            assert app.webui is not None
            async with make_local_http_client(app.webui.url) as client:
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

    async def test_p0_2_path_traversal_blocked(self) -> None:
        tmp = self._tmp_dir / "p0_2"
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
        cfg = make_test_config(tmp / "data", prompts_dir=prompts_dir)
        cfg.webui.enabled = True
        cfg.webui.port = 0
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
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

    async def test_p0_4_transactional_import_and_batched_reembed(self) -> None:
        tmp = self._tmp_dir / "p0_4"
        cfg = make_test_config(tmp)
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

    async def test_p1_4_db_index_and_users_batch_no_n_plus_1(self) -> None:
        tmp = self._tmp_dir / "p1_4"
        cfg = make_test_config(tmp)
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

    def test_p1_7_source_switch_clears_inline_and_clamps(self) -> None:
        cfg = make_test_config(self._tmp_dir / "p1_7")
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

    async def test_webui_dashboard_and_rag_search_endpoints(self) -> None:
        """验证独立 WebUI 模块（127.0.0.1）：总览/精力/游标/RAG同源搜索(不污染计数)/用户惩罚拆解/实时Trace。"""

        # 自定义带确定性语义向量的 MockLLMClient，验证 WebUI RAG 与模型 recall 完全一致
        class _RagMockLLM(MockLLMClient):
            async def embed(self, texts: list[str]) -> list[list[float]] | None:
                vecs: list[list[float]] = []
                for t in texts:
                    if any(k in t for k in ("火锅", "麻辣", "川菜")):
                        vecs.append([0.95, 0.1, 0.0])
                    else:
                        vecs.append([0.05, 0.95, 0.0])
                return vecs

        llm = _RagMockLLM(
            scripted_responses=[
                LLMResponse(
                    content="看看群里聊啥",
                    tool_calls=[ToolCall("w1", "read_chat", {"action": "open", "chat_id": "group:9700"})],
                ),
                LLMResponse(
                    content="潜水结束",
                    tool_calls=[
                        ToolCall(
                            "w2",
                            "close_session",
                            {"short_term_memo": "瞄了一眼火锅群", "mood": "馋", "next_mode": "rest"},
                        )
                    ],
                ),
            ]
        )
        cfg = make_test_config(self._tmp_dir / 'ws_core')
        cfg.data_dir = self._tmp_dir
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0  # 由操作系统分配空闲端口，避免并发测试冲突
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        try:

            # 注入消息、人物印象、计划与带向量的长期记忆
            await transport.inject_message(
                chat_id="group:9700",
                chat_name="吃货群",
                sender_id="42001",
                sender_name="老饕",
                content="今晚去吃毛肚火锅",
            )
            await app.trigger_manual_wake()
            # 醒后再来一条新未读，验证游标分界
            await transport.inject_message(
                chat_id="group:9700",
                chat_name="吃货群",
                sender_id="42001",
                sender_name="老饕",
                content="再点一份虾滑",
            )
            app.state.people.update_impression(
                "42001", impression="超爱吃辣的美食家", familiarity="熟络", affinity_delta=-0.20
            )
            app.state.people.record_at_success("42001")
            app.state.plans.add("明天问老饕火锅店名", delay_minutes=60, chat_id="group:9700")
            m_hotpot = await app.state.long_term.anote_impression(
                content="老饕最爱吃九宫格牛油麻辣火锅",
                scope_type="user",
                scope_id="42001",
                category="preference",
                keywords="老饕 麻辣 火锅",
                importance=0.9,
            )
            await app.state.long_term.anote_impression(
                content="周末准备去修自行车",
                scope_type="self",
                scope_id="global",
                category="episode",
                keywords="自行车",
                importance=0.4,
            )

            async with InProcessWebUIClient(app) as client:
                # 1. 首页 HTML
                r_home = await client.get("/")
                self.assertEqual(r_home.status_code, 200)
                self.assertIn("KatBot 状态观测台", r_home.text)

                # 2. /api/overview
                ov = (await client.get("/api/overview")).json()
                self.assertIn("rhythm_plan", ov)
                self.assertEqual(ov["short_term"]["handoff"]["mood"], "馋")
                self.assertIsNotNone(ov["short_term"]["last_wake"])
                self.assertEqual(len(ov["plans"]["pending"]), 1)
                self.assertIn("catchup_bonus", ov["runtime"])

                # 3. /api/chats & /api/chats/<id>/messages（验证游标与未读分界）
                chats_data = (await client.get("/api/chats")).json()
                self.assertEqual(len(chats_data["chats"]), 1)
                self.assertEqual(chats_data["chats"][0]["unread_count"], 1)

                chat_msgs = (await client.get("/api/chats/group%3A9700/messages")).json()
                self.assertEqual(len(chat_msgs["messages"]), 2)
                self.assertFalse(chat_msgs["messages"][0]["is_unread"])
                self.assertTrue(chat_msgs["messages"][1]["is_unread"])

                # 4. /api/memories/search（RAG 同源搜索 + touch=False 不污染 access_count）
                rag = (await client.get("/api/memories/search", params={"q": "川菜推荐", "top_k": 5})).json()
                self.assertEqual(rag["mode"], "hybrid_rrf")
                self.assertTrue(rag["embedding_used"])
                self.assertGreaterEqual(len(rag["hits"]), 1)
                self.assertEqual(rag["hits"][0]["item"]["id"], m_hotpot.id)
                self.assertGreater(rag["hits"][0]["vec_sim"], 0.9)
                # 确认 WebUI 搜索没有污染数据库里的 access_count
                mem_after = [m for m in app.db.list_active_memories() if m.id == m_hotpot.id][0]
                self.assertEqual(mem_after.access_count, 0)

                # 5. /api/users & /api/users/<uid>（好感度、@ 触发惩罚因子与专属记忆）
                users_data = (await client.get("/api/users")).json()
                self.assertEqual(len(users_data["users"]), 1)
                u_detail = (await client.get("/api/users/42001")).json()
                self.assertEqual(u_detail["user"]["canonical_name"], "老饕")
                self.assertAlmostEqual(u_detail["user"]["affinity"], -0.20, places=3)
                gate = u_detail["user"]["at_gate"]
                self.assertEqual(gate["success_60m"], 1)
                self.assertLess(gate["rate_factor"], 1.0)
                self.assertLess(gate["affinity_mult"], 1.0)
                self.assertEqual(len(u_detail["scoped_memories"]), 1)

                # 6. /api/traces（内存环形缓冲捕获到了刚才的 Session 轨迹）
                traces = (await client.get("/api/traces")).json()["traces"]
                self.assertTrue(any(t["kind"] == "session_start" for t in traces))
                self.assertTrue(any("read_chat" in t["text"] for t in traces))
        finally:
            await app.stop()

    async def test_model_pricing_cost_calculation_webui_and_feed_conversion(self) -> None:
        """验证 v1.3.1 模型定价加载（models.example.toml）、精确成本核算、预算/投喂金额换算与 WebUI 接口。"""

        from katbot.config import ModelPricingConfig, load_config
        from katbot.state.cli import feed_tokens_cli

        # 1. 验证仓库自带 config.example.toml + models.example.toml 正确加载 3 个模型的官方定价
        repo_root = self._repo_root
        ex_cfg = load_config(repo_root / "config.example.toml")
        # config.example.toml 默认指向 models.toml；显式测 models.example.toml 的加载
        tmp_cfg_path = self._tmp_dir / "pricing_test.toml"
        tmp_cfg_path.write_text(
            f'models_file = "{(repo_root / "models.example.toml").as_posix()}"\n'
            '[llm]\n'
            f'models_file = "{(repo_root / "models.example.toml").as_posix()}"\n'
            '[llm.main]\nsource = "opencode_zen"\nmodel = "qwen3.8-flash"\n'
            '[llm.skim]\nsource = "opencode_zen"\nmodel = "deepseek-v4.1-flash"\n'
            '[llm.memory]\nsource = "deepseek_official"\nmodel = "deepseek-flash"\n'
            '[llm.embedding]\nenabled = true\nsource = "siliconflow"\nmodel = "BAAI/bge-m3"\n',
            encoding="utf-8",
        )
        loaded = load_config(tmp_cfg_path)
        p_qwen = loaded.llm.resolve_pricing("qwen3.8-flash", role="main")
        p_ds = loaded.llm.resolve_pricing("deepseek-v4.1-flash", role="skim")
        p_ds_direct = loaded.llm.resolve_pricing("deepseek-flash", role="memory")
        p_bge = loaded.llm.resolve_pricing("BAAI/bge-m3", role="embedding")
        self.assertIsNotNone(p_qwen)
        self.assertIsNotNone(p_ds)
        self.assertIsNotNone(p_ds_direct)
        self.assertIsNotNone(p_bge)
        self.assertAlmostEqual(p_qwen.effective_input_rate(), 0.15, places=4)
        self.assertAlmostEqual(p_qwen.effective_cached_rate(), 0.016, places=4)
        self.assertAlmostEqual(p_qwen.effective_output_rate(), 0.47, places=4)
        self.assertEqual(
            (p_ds.effective_input_rate(), p_ds.effective_cached_rate(), p_ds.effective_output_rate()),
            (0.12, 0.0024, 0.48),
        )
        self.assertEqual(
            (p_ds_direct.effective_input_rate(), p_ds_direct.effective_cached_rate(), p_ds_direct.effective_output_rate()),
            (0.30, 0.006, 1.20),
        )
        self.assertAlmostEqual(p_bge.effective_input_rate(), 0.0, places=4)
        _ = ex_cfg

        # 2. 验证精确成本核算 + WebUI /api/overview & /api/feed + CLI 投喂金额折算
        cfg = make_test_config(self._tmp_dir / 'ws_core')
        cfg.data_dir = self._tmp_dir
        cfg.llm.main.model = "qwen3.8-flash"
        cfg.llm.pricing["qwen3.8-flash"] = ModelPricingConfig(
            currency="USD",
            input_per_1m=0.15,
            cached_input_per_1m=0.016,
            output_per_1m=0.47,
        )
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0

        llm = MockLLMClient()
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        try:
            # 写入一条真实用量：prompt=200k(其中cached=100k -> uncached=100k), completion=50k
            # 精确成本 = (100k*0.15 + 100k*0.016 + 50k*0.47) / 1M = (0.015 + 0.0016 + 0.0235) = $0.0401
            app.state.psyche.energy_engine.record_usage(
                role="main",
                model="qwen3.8-flash",
                prompt_tokens=200_000,
                cached_tokens=100_000,
                completion_tokens=50_000,
            )

            async with InProcessWebUIClient(app) as client:
                ov = (await client.get("/api/overview")).json()
                pr = ov["pricing"]
                self.assertTrue(pr["has_any_pricing"])
                self.assertAlmostEqual(pr["today_cost"]["totals_by_currency"]["USD"], 0.0401, places=5)
                self.assertEqual(pr["today_cost"]["total_formatted"], "$0.040")
                self.assertIsNotNone(pr["budget_cost"])
                self.assertGreater(pr["budget_cost"]["daily_effective_budget"]["est_cost"], 0.0)
                self.assertTrue(
                    any(b.get("cost_formatted") for b in ov["token_usage"]["hourly_24h"])
                )

                # WebUI 投喂返回换算金额
                r_feed = await client.post("/api/feed", json={"amount": 50_000, "note": "折算测试"})
                self.assertEqual(r_feed.status_code, 200)
                fbody = r_feed.json()
                self.assertIsNotNone(fbody["cost"])
                self.assertEqual(fbody["cost"]["currency"], "USD")
                self.assertTrue(fbody["cost"]["est_formatted"].startswith("$"))

            # CLI 投喂同样返回换算金额
            cli_res = feed_tokens_cli(cfg, 50_000, note="CLI折算测试")
            self.assertIsNotNone(cli_res["cost"])
            self.assertIsNotNone(cli_res["daily_budget_cost"])
            self.assertTrue(cli_res["cost"]["est_formatted"].startswith("$"))
        finally:
            await app.stop()

    async def test_5_token_analytics_and_webui_endpoint(self) -> None:
        """验证细粒度 Token 归因统计（Thinking 开启率、按角色/唤醒原因拆分、最近唤醒账单）与 WebUI /api/analytics。"""
        cfg = make_test_config(self._tmp_dir / 'ws_ana')
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        webui = WebUIServer(app)
        try:
            now = time.time()
            # 写入 1 轮 3 步 @Bot 唤醒（Step1 关思考, Step2 开思考, Step3 关思考）+ 1 次后台 memory 调用
            app.state.psyche.record_llm_usage(
                role="main", model="qwen3.8-flash", prompt_tokens=1600, cached_tokens=0, completion_tokens=60, reasoning_tokens=0,
                meta={"session_id": "sess_a", "wake_reason": "at_bot", "step_index": 1, "thinking_enabled": False, "thinking_requested": False, "compact_chars": 0},
                now=now - 30,
            )
            app.state.psyche.record_llm_usage(
                role="main", model="qwen3.8-flash", prompt_tokens=2000, cached_tokens=1500, completion_tokens=300, reasoning_tokens=200,
                meta={"session_id": "sess_a", "wake_reason": "at_bot", "step_index": 2, "thinking_enabled": True, "thinking_requested": True, "compact_chars": 120},
                now=now - 20,
            )
            app.state.psyche.record_llm_usage(
                role="main", model="qwen3.8-flash", prompt_tokens=1950, cached_tokens=1500, completion_tokens=50, reasoning_tokens=0,
                meta={"session_id": "sess_a", "wake_reason": "at_bot", "step_index": 3, "thinking_enabled": False, "thinking_requested": False, "compact_chars": 95},
                now=now - 10,
            )
            app.state.psyche.record_llm_usage(
                role="memory", model="qwen3.8-flash", prompt_tokens=900, cached_tokens=0, completion_tokens=120, reasoning_tokens=0,
                meta={"session_id": "sess_a", "wake_reason": "", "step_index": 0, "thinking_enabled": False, "thinking_requested": False, "compact_chars": 0},
                now=now - 5,
            )

            data = webui._build_analytics(hours=24, limit=10)
            self.assertEqual(data["totals"]["calls"], 4)
            self.assertEqual(data["totals"]["sessions"], 1)
            # Step 2+ 共 2 步，其中 1 步开启思考 -> 50.0%
            self.assertEqual(data["thinking"]["eligible_steps"], 2)
            self.assertEqual(data["thinking"]["requested_steps"], 1)
            self.assertAlmostEqual(data["thinking"]["request_rate"], 0.5, places=3)
            self.assertGreater(data["thinking"]["on_avg_eff"], data["thinking"]["off_avg_eff"])

            role_buckets = {r["bucket"] for r in data["by_role"]}
            self.assertEqual(role_buckets, {"main_fast", "main_think", "memory"})

            wake_reasons = {w["wake_reason"] for w in data["by_wake_reason"]}
            self.assertIn("at_bot", wake_reasons)

            sess = data["recent_sessions"][0]
            self.assertEqual(sess["session_id"], "sess_a")
            self.assertEqual(sess["main_steps"], 3)
            self.assertEqual(sess["thinking_steps"], 1)
            self.assertEqual(sess["sub_calls"], 1)
            self.assertGreater(sess["avg_compact_chars"], 90.0)
        finally:
            await app.stop()

    async def test_5_webui_manual_rag_delete_and_purge_person_endpoints(self) -> None:
        """验证 WebUI 手动删除/作废 RAG 条目（同步清理 FTS5 与标签）以及一键清空全部人物记忆与档案。"""
        cfg = make_test_config(self._tmp_dir / "t5")
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        server = WebUIServer(app, host="127.0.0.1", port=0)
        try:
            await server.start()
            base = server.url

            app.state.people.observe_sender("7001", "小王", raw_nickname="小王", chat_id="group:500", chat_name="大群")
            m_polluted = app.state.long_term.note_impression(
                content="被污染的错误记忆：小王其实是一只企鹅",
                scope_type="user",
                scope_id="7001",
                keywords="企鹅 小王",
                person_ids=["7001"],
            )
            m_person_tag = app.state.long_term.note_impression(
                content="小王喜欢周末去爬山",
                scope_type="group",
                scope_id="500",
                keywords="爬山 小王",
                person_ids=["7001"],
            )
            m_group_meme = app.state.long_term.note_impression(
                content="群里常用“疯狂星期四”当开场白",
                scope_type="group",
                scope_id="500",
                category="meme",
                keywords="疯狂星期四 群梗",
            )

            async with InProcessWebUIClient(app) as client:
                # 1. GET /api/memories 返回 person_names 标签
                r_list = await client.get("/api/memories?status=active")
                self.assertEqual(r_list.status_code, 200)
                items = r_list.json()["items"]
                self.assertEqual(len(items), 3)
                p_entry = next(x for x in items if x["id"] == m_polluted.id)
                self.assertEqual(p_entry["person_names"], ["小王"])

                # 2. RAG 检索命中污染条目后，POST /api/memories/delete 硬删
                r_rag1 = await client.get("/api/memories/search", params={"q": "企鹅"})
                self.assertEqual(r_rag1.status_code, 200)
                self.assertTrue(any(h["item"]["id"] == m_polluted.id for h in r_rag1.json()["hits"]))

                r_del = await client.post(
                    "/api/memories/delete",
                    json={"id": m_polluted.id, "hard_delete": True},
                )
                self.assertEqual(r_del.status_code, 200)
                self.assertEqual(r_del.json()["deleted"], 1)

                # 彻底删除后，数据库、标签与 RAG FTS5 均查不到
                self.assertIsNone(app.db.get_memory(m_polluted.id))
                r_rag2 = await client.get("/api/memories/search", params={"q": "企鹅"})
                self.assertEqual(len(r_rag2.json()["hits"]), 0)

                # 3. POST /api/memories/purge_person 一键清理剩余人物记忆与档案，同时保留纯群梗记忆
                r_purge = await client.post(
                    "/api/memories/purge_person",
                    json={"include_profiles": True},
                )
                self.assertEqual(r_purge.status_code, 200)
                pdata = r_purge.json()
                self.assertEqual(pdata["memories_deleted"], 1)  # m_person_tag
                self.assertEqual(pdata["profiles_deleted"], 1)  # 7001
                self.assertEqual(len(app.db.list_user_profiles()), 0)

                rem = app.db.list_active_memories()
                self.assertEqual(len(rem), 1)
                self.assertEqual(rem[0].id, m_group_meme.id)

                # 4. 确认 dashboard.html 包含删除与人物清理按钮
                html_resp = await client.get("/")
                self.assertIn("deleteMemoryEntry", html_resp.text)
                self.assertIn("btn-mem-purge-person", html_resp.text)
                self.assertIn("btn-mem-purge-all", html_resp.text)
                self.assertIn("btn-dbg-purge-all", html_resp.text)
                self.assertIn("/api/memories/purge_all", html_resp.text)
        finally:
            await server.stop()
            await app.stop()

    async def test_5b_webui_purge_all_memories_and_profiles_endpoint(self) -> None:
        """验证 v1.16.1 POST /api/memories/purge_all 原子清空全部作用域 RAG 长期记忆、人物档案与睡眠队列，且保留聊天记录与中期笔记正文。"""
        cfg = make_test_config(self._tmp_dir / "t5b")
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        server = WebUIServer(app, host="127.0.0.1", port=0)
        try:
            await server.start()
            base = server.url

            # 准备群聊原始消息、多作用域/多状态长期记忆、人物档案、中期笔记及睡眠整理队列
            app.db.upsert_chat("group:500", "group", "大群")
            app.db.append_message(
                Message(
                    chat_id="group:500",
                    chat_type="group",
                    sender_id="7001",
                    sender_name="小王",
                    content="大家好呀",
                )
            )
            app.state.people.observe_sender("7001", "小王", raw_nickname="小王", chat_id="group:500", chat_name="大群")
            app.state.people.update_impression("7001", impression="很热心", affinity_delta=0.2)

            app.state.long_term.note_impression(
                content="小王喜欢喝美式咖啡",
                scope_type="user",
                scope_id="7001",
                keywords="咖啡 小王",
                person_ids=["7001"],
            )
            m_group = app.state.long_term.note_impression(
                content="大群每周四都会玩疯狂星期四梗",
                scope_type="group",
                scope_id="500",
                category="meme",
                keywords="疯狂星期四",
            )
            m_self_archived = app.state.long_term.note_impression(
                content="自己以前在群里说过喜欢听摇滚",
                scope_type="self",
                scope_id="global",
                keywords="摇滚",
            )
            app.db.update_memory(m_self_archived.id, status="archived")
            app.db.add_plan("周末提醒大家看比赛", chat_id="group:500", person_ids=["7001"])
            app.db.set_state("sleep_consolidation_queue", {"spans": [{"chat_id": "group:500", "start_seq": 1, "end_seq": 1}], "memos": ["测试"]})

            async with InProcessWebUIClient(app) as client:
                # 1. 全未勾选应返回 400
                r_bad = await client.post(
                    "/api/memories/purge_all",
                    json={
                        "include_memories": False,
                        "include_profiles": False,
                        "clear_sleep_queue": False,
                    },
                )
                self.assertEqual(r_bad.status_code, 400)

                # 2. 仅清空睡眠队列不应误删记忆与档案
                r_sleep_only = await client.post(
                    "/api/memories/purge_all",
                    json={
                        "include_memories": False,
                        "include_profiles": False,
                        "clear_sleep_queue": True,
                    },
                )
                self.assertEqual(r_sleep_only.status_code, 200)
                self.assertEqual(r_sleep_only.json()["sleep_queue_cleared"], 1)
                self.assertEqual(r_sleep_only.json()["memories_deleted"], 0)
                self.assertEqual(r_sleep_only.json()["profiles_deleted"], 0)
                self.assertIsNotNone(app.db.get_memory(m_group.id))
                self.assertEqual(len(app.db.list_user_profiles()), 1)

                # 重新放入睡眠队列后执行全量清空
                app.db.set_state("sleep_consolidation_queue", {"spans": [{"chat_id": "group:500", "start_seq": 1, "end_seq": 1}], "memos": ["测试2"]})
                r_all = await client.post(
                    "/api/memories/purge_all",
                    json={
                        "include_memories": True,
                        "include_profiles": True,
                        "clear_midterm_person_tags": True,
                        "clear_sleep_queue": True,
                    },
                )
                self.assertEqual(r_all.status_code, 200)
                data = r_all.json()
                self.assertTrue(data["ok"])
                self.assertEqual(data["memories_deleted"], 3)  # user + group + archived self
                self.assertEqual(data["tags_deleted"], 1)
                self.assertEqual(data["profiles_deleted"], 1)
                self.assertEqual(data["plans_untagged"], 1)
                self.assertEqual(data["sleep_queue_cleared"], 1)

                # 校验全部记忆（含归档）、FTS5、档案与睡眠队列均已清空
                self.assertEqual(len(app.db.list_memories_with_embeddings(status="all", limit=50)), 0)
                self.assertEqual(len(app.db.list_user_profiles()), 0)
                self.assertIsNone(app.db.get_state("sleep_consolidation_queue"))
                r_rag = await client.get("/api/memories/search", params={"q": "疯狂星期四"})
                self.assertEqual(r_rag.status_code, 200)
                self.assertEqual(len(r_rag.json()["hits"]), 0)

                # 校验原始聊天记录与中期笔记正文得以保留（仅去掉人物标签）
                counts = app.db.get_table_counts()
                self.assertEqual(counts["messages"], 1)
                self.assertEqual(counts["plans"], 1)
                plans = app.db.list_pending_plans()
                self.assertEqual(plans[0].content, "周末提醒大家看比赛")
                self.assertEqual(plans[0].person_ids, [])

                # 校验写入了调试台审计事件
                recent_events = app.state.console.list_recent_events(limit=5)
                self.assertTrue(any(ev["action"] == "memory_purge_all" for ev in recent_events))
        finally:
            await server.stop()
            await app.stop()

if __name__ == "__main__":
    unittest.main()
