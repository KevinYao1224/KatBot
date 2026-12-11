"""KatBot v1.14.0 昼夜双轨主观记忆体系测试：
1. 白天主模型 notes.people 0 额外步数主观印象/好感微调 + 0-Token 熟络度自动演进；
2. 白天 sleep_nightly 模式 0 LLM 调用持久化观察区间缓冲（重启不丢，严格所见即所记）；
3. 夜晚 SLEEPING 全局单次整理（注入激活包人格 + 中期池 + 今日新旧记忆查重合并 + 活跃档案 + 已观察片段）+ 当日幂等冷却；
4. WebUI 调试台 sleep_consolidate 手动触发与 /api/overview 状态透出。
"""

from __future__ import annotations
from katbot.capabilities.fun_dice import FunDiceCapability
from katbot.store.db import KatBotDB
from katbot.llm.mock_llm import MockLLMClient
from katbot.state.long_term import _extract_json
from katbot.store.models import MemoryItem

import asyncio
import datetime
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from tests.helpers import AsyncTestCase, InProcessWebUIClient, collect_tool_outputs, make_test_config

from katbot import __version__
from katbot.app import KatBotApp
from katbot.config import KatBotConfig
from katbot.llm.base import BaseLLMClient, LLMResponse, ToolCall
from katbot.state.long_term import LongTermMemoryState
from katbot.store.db import KatBotDB
from katbot.store.models import Message, ObservedSpan, SessionClosedEvent, WakeReason, WakeSignal
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport
from katbot.transport.outbox import OutboxItem
from katbot.webui.console_routes import handle_console_action
from katbot.webui.server import WebUIServer


def _make_v1140_config(tmp_dir: Path, repo_root: Path) -> KatBotConfig:
    cfg = KatBotConfig()
    cfg.data_dir = tmp_dir
    cfg.prompts.base_dir = repo_root / "prompts"
    cfg.prompts.pack = "Basic"
    cfg.skills_dir = repo_root / "skills"
    cfg.configs_dir = tmp_dir / "configs"
    cfg.bot.self_id = "999999"
    cfg.bot.name = "测试猫"
    cfg.bot.admin_ids = ["10001"]
    cfg.bot.admin_labels = {"10001": "开发者"}
    cfg.transport.send_interval_min_sec = 0.0
    cfg.transport.send_interval_max_sec = 0.0
    cfg.rhythm.sleep_start_hour = 1
    cfg.rhythm.sleep_end_hour = 8
    cfg.memory.enable_background_consolidation = True
    cfg.memory.consolidation_schedule = "sleep_nightly"
    return cfg


class _SleepProbeLLM(BaseLLMClient):
    def __init__(self, reply_payload: dict[str, Any] | None = None, *, main_steps: list[LLMResponse] | None = None) -> None:
        super().__init__()
        self._reply = reply_payload or {"operations": [], "profile_updates": []}
        self._main_steps = list(main_steps or [LLMResponse()])
        self.main_calls = 0
        self.memory_calls: list[dict[str, Any]] = []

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
        if role == "memory":
            self.memory_calls.append(
                {
                    "system": messages[0]["content"] if messages else "",
                    "user": messages[-1]["content"] if messages else "",
                }
            )
            self._emit_usage(
                role=role, model="probe", prompt_tokens=500, cached_tokens=100,
                completion_tokens=60, meta=usage_meta,
            )
            return LLMResponse(content=json.dumps(self._reply, ensure_ascii=False))
        idx = min(self.main_calls, len(self._main_steps) - 1)
        self.main_calls += 1
        return self._main_steps[idx]


class DayNightMemoryTests(AsyncTestCase):
    def _build_app(self, llm: MockLLMClient):
        cfg = make_test_config(self._tmp_dir / "core_mem")
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        return app, transport
    def setUp(self) -> None:
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="katbot_v1140_"))
        self._repo_root = Path(__file__).resolve().parents[2]
        self.addCleanup(shutil.rmtree, self._tmp_dir, ignore_errors=True)

    async def test_1_version_budget_subjective_notes_people_and_auto_familiarity(self) -> None:
        """验证 v1.14.0 版本、字符红线、退场 notes.people 主观人物印象直写与 0-Token 熟络度自动演进。"""
        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (0, 14, 0))
        cfg = _make_v1140_config(self._tmp_dir / "t1", self._repo_root)
        llm = _SleepProbeLLM(
            main_steps=[
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "s1",
                            "send_message",
                            {
                                "chat_id": "group:5001",
                                "text": "哈哈行吧算你狠",
                                "and_close": True,
                                "notes": {
                                    "add": [{"text": "阿杰约大家周末吃烤肉", "priority": "mid", "people": ["阿杰"]}],
                                    "people": [{"name": "阿杰", "imp": "爱玩抽象梗还总约饭，挺乐的", "aff": 0.12}],
                                },
                            },
                        )
                    ]
                )
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            # 1. 验证 System Prompt < 2200 与 Core Schema（含 12 个核心自然语言工具）在合理预算内，且 Tool Schema 含 notes
            sp = app.context_builder.build_system_prompt()
            schema_txt = json.dumps(
                app.broker.get_openai_tools(ToolExecutionContext(session_id="chk")),
                ensure_ascii=False,
            )
            self.assertLess(len(sp), 2200)
            self.assertLess(len(schema_txt), 12000)
            self.assertIn("notes", schema_txt)

            # 2. 注入消息后跑 1 步 send_message(..., and_close=True, notes={add, people})
            await transport.inject_message(
                chat_id="group:5001",
                chat_name="烤肉群",
                sender_id="7001",
                sender_name="阿杰",
                content="周末谁去吃烤肉",
                raw={"sender": {"nickname": "阿杰"}},
            )
            out = await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.HEARTBEAT, priority=10)
            )
            self.assertEqual(out.close_reason, "model_closed")
            # 0 额外步数写入中期池 + 主观人物印象 + 好感 + 自动升「眼熟」
            self.assertEqual(len(app.state.plans.list_pending()), 1)
            prof = app.state.people.get("7001")
            self.assertIsNotNone(prof)
            assert prof is not None
            self.assertEqual(prof.impression, "爱玩抽象梗还总约饭，挺乐的")
            self.assertAlmostEqual(prof.affinity, 0.12, places=2)
            self.assertEqual(prof.familiarity, "眼熟")

            # 3. 累计发言 >= 35 条且有互动 -> 0-Token 自动演进为「熟络」，且管理员永远保持「开发者」
            for i in range(36):
                await transport.inject_message(
                    chat_id="group:5001",
                    chat_name="烤肉群",
                    sender_id="7001",
                    sender_name="阿杰",
                    content=f"日常水群第{i}句",
                    raw={"sender": {"nickname": "阿杰"}},
                )
            promoted = app.state.people.maybe_auto_promote_familiarity("7001")
            self.assertEqual(promoted, "熟络")
            self.assertEqual(app.state.people.get("7001").familiarity, "熟络")

            # 管理员永不被改写
            app.state.people.observe_sender("10001", "开发者", is_admin=True)
            self.assertIsNone(app.state.people.maybe_auto_promote_familiarity("10001"))
            self.assertEqual(app.state.people.get("10001").familiarity, "开发者")
        finally:
            await app.stop()

    async def test_2_daytime_sleep_nightly_buffers_persistently_across_restarts_with_zero_llm(self) -> None:
        """验证默认 sleep_nightly 模式下，白天 Session 结束 0 LLM 调用、持久化观察区间且重启不丢。"""
        data_dir = self._tmp_dir / "t2"
        cfg1 = _make_v1140_config(data_dir, self._repo_root)
        llm1 = _SleepProbeLLM()
        t1 = MockTransport()
        app1 = KatBotApp(cfg1, transport=t1, llm=llm1, capabilities=[])
        try:
            m1 = await t1.inject_message(
                chat_id="group:6001",
                chat_name="摸鱼群",
                sender_id="8001",
                sender_name="老周",
                content="今天下雪了路好滑",
                raw={"sender": {"nickname": "老周"}},
            )
            ev = SessionClosedEvent(
                session_id="s_day1",
                started_at=time.time() - 10,
                ended_at=time.time(),
                close_reason="model_closed",
                observed_spans=[
                    ObservedSpan(chat_id="group:6001", chat_type="group", start_seq=m1.seq, end_seq=m1.seq)
                ],
                short_term_memo="看了一眼摸鱼群聊下雪",
            )
            await app1.state.handle_session_closed(ev)
            # 白天 0 次后台 memory LLM 调用
            self.assertEqual(len(llm1.memory_calls), 0)
            st1 = app1.state.long_term.get_sleep_consolidation_status()
            self.assertEqual(st1["pending_spans"], 1)
            self.assertEqual(st1["pending_memos"], 1)
        finally:
            await app1.stop()

        # 模拟重启：全新 KatBotApp 实例加载同一个 SQLite DB，待整理队列必须完好保留
        cfg2 = _make_v1140_config(data_dir, self._repo_root)
        app2 = KatBotApp(cfg2, transport=MockTransport(), llm=_SleepProbeLLM(), capabilities=[])
        try:
            st2 = app2.state.long_term.get_sleep_consolidation_status()
            self.assertEqual(st2["pending_spans"], 1)
            self.assertEqual(st2["pending_memos"], 1)
        finally:
            await app2.stop()

    async def test_3_nightly_sleep_consolidation_injects_persona_midterm_new_memories_and_dedups(self) -> None:
        """验证夜晚睡眠整理注入激活包人格 + 中期池 + 今日新旧记忆 + 活跃档案 + 观察片段，并完成查重合并与当日幂等。"""
        cfg = _make_v1140_config(self._tmp_dir / "t3", self._repo_root)
        cfg.prompts.pack = "SleepyCat"  # 故意切到 SleepyCat 验证激活包人格自动注入！

        # 先准备一个临时 app 创建新旧记忆与观察片段，再注入精准返包验证 UPDATE + INVALIDATE + ADD + profile_updates
        probe_reply: dict[str, Any] = {"operations": [], "profile_updates": []}
        llm = _SleepProbeLLM(probe_reply)
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            tomorrow = datetime.date.today() + datetime.timedelta(days=1)
            t_night = datetime.datetime.combine(tomorrow, datetime.time(2, 15)).timestamp()
            t_day = t_night - 12 * 3600
            t_next_night = t_night + 24 * 3600 + 900

            # 构造 1 条旧记忆 + 1 条今天新增的近似重复记忆
            old_mem = app.state.long_term.note_impression(
                content="老周喜欢在下雪天骑车上班",
                scope_type="user",
                scope_id="8001",
                category="fact",
                keywords="老周 下雪 骑车",
                importance=0.6,
            )
            # 把旧记忆创建时间拨回 3 天前
            app.db._conn.execute("UPDATE memories SET created_at = ? WHERE id = ?", (t_night - 3 * 86400, old_mem.id))
            app.db._conn.commit()

            new_dup = app.state.long_term.note_impression(
                content="老周今天说下雪路滑骑车差点摔跤",
                scope_type="user",
                scope_id="8001",
                category="episode",
                keywords="老周 下雪 摔跤",
                importance=0.5,
            )
            app.db._conn.execute("UPDATE memories SET created_at = ? WHERE id = ?", (t_day, new_dup.id))
            app.db._conn.commit()

            # 写入一条中期记忆池热事
            app.state.plans.apply_batch_ops(
                {"add": [{"text": "群里今天都在吐槽食堂涨价", "priority": "mid"}]},
                chat_id="group:6001",
                now=t_day,
            )

            # 写入 2 条消息：仅第 1 条在 observed_spans 中，第 2 条未被观察（绝不可泄露给整理 Agent！）
            m_seen = await transport.inject_message(
                chat_id="group:6001",
                chat_name="摸鱼群",
                sender_id="8001",
                sender_name="老周",
                content="冬天路滑我决定以后下雪坐地铁",
                raw={"sender": {"nickname": "老周"}},
            )
            await transport.inject_message(
                chat_id="group:6001",
                chat_name="摸鱼群",
                sender_id="8002",
                sender_name="路人甲",
                content="这条未观察机密暗号绝不能出现",
                raw={"sender": {"nickname": "路人甲"}},
            )
            app.state.people.update_impression("8001", impression="白天主模型记的：爱折腾通勤路线")
            app.state.long_term.enqueue_sleep_observations(
                [ObservedSpan(chat_id="group:6001", chat_type="group", start_seq=m_seen.seq, end_seq=m_seen.seq)],
                memo="聊冬天通勤",
                now=t_day,
            )

            # 配置夜晚整理模型返回：UPDATE 合并旧记忆 + INVALIDATE 作废重复新条目 + ADD 新梗 + 主观人物更新
            probe_reply["operations"] = [
                {
                    "action": "UPDATE",
                    "id": old_mem.id,
                    "content": "老周原本爱下雪天骑车，后来摔怕了改坐地铁",
                    "people": ["老周"],
                    "importance": 0.72,
                },
                {"action": "INVALIDATE", "id": new_dup.id},
                {
                    "action": "ADD",
                    "scope_type": "group",
                    "scope_id": "6001",
                    "people": ["老周"],
                    "category": "meme",
                    "content": "摸鱼群冬天常拿老周雪地通勤梗开玩笑",
                    "keywords": "老周 通勤 下雪",
                    "importance": 0.65,
                },
            ]
            probe_reply["profile_updates"] = [
                {
                    "user_id": "8001",
                    "nickname": "老周",
                    "impression": "爱折腾通勤路线的老熟人，下雪摔怕了终于肯坐地铁，聊起来挺逗",
                    "affinity_delta": 0.08,
                }
            ]

            engine = app.state.psyche.energy_engine
            engine.record_usage(
                role="memory", model="probe", prompt_tokens=10000,
                meta={"session_id": f"sleep_{tomorrow.isoformat()}"},
            )
            # 1. 夜晚进入 SLEEPING 自动触发全局整理
            stats1 = await app.state.maybe_run_sleep_consolidation(now=t_night)
            self.assertTrue(stats1["ran"])
            self.assertEqual(len(llm.memory_calls), 1)
            self.assertEqual(stats1["spans_consumed"], 1)
            self.assertEqual(stats1["new_memories_reviewed"], 1)
            self.assertEqual(stats1["effective_tokens"], engine.compute_effective_tokens(
                role="memory", model="probe", prompt_tokens=500, cached_tokens=100, completion_tokens=60,
            ))
            self.assertEqual(app.db.get_state("cost_variants")["variants"]["sleep_consolidate"]["samples"], 1)

            # 核查喂给整理 Agent 的 System & User Prompt 内容完整且严守 Observed-Only
            call = llm.memory_calls[0]
            self.assertIn("睡眠整理时间", call["system"])
            # SleepyCat 扩展包人格已注入
            self.assertIn("猫", call["system"])
            # 中期记忆池、今日新增、旧记忆、白天主观印象、已观察片段全注入
            self.assertIn("群里今天都在吐槽食堂涨价", call["user"])
            self.assertIn("[今日新增]", call["user"])
            self.assertIn("[已有旧记忆]", call["user"])
            self.assertIn("白天主模型记的：爱折腾通勤路线", call["user"])
            self.assertIn("冬天路滑我决定以后下雪坐地铁", call["user"])
            # 未观察消息绝不泄露！
            self.assertNotIn("这条未观察机密暗号绝不能出现", call["user"])

            # 验证数据库落盘：UPDATE / INVALIDATE / ADD / profile_updates 全生效 + 队列已清空
            m_old_after = app.db.get_memory(old_mem.id)
            m_dup_after = app.db.get_memory(new_dup.id)
            self.assertIsNotNone(m_old_after)
            self.assertIn("改坐地铁", m_old_after.content)
            self.assertEqual(m_dup_after.status, "invalidated")
            self.assertIn("终于肯坐地铁", app.state.people.get("8001").impression)
            self.assertEqual(app.state.long_term.get_sleep_consolidation_status(t_night)["pending_spans"], 0)

            # 2. 同一晚第二次检查必须幂等跳过（0 额外调用）
            stats2 = await app.state.maybe_run_sleep_consolidation(now=t_night + 1800)
            self.assertFalse(stats2["ran"])
            self.assertEqual(stats2["skipped_reason"], "already_ran_today")
            self.assertEqual(len(llm.memory_calls), 1)

            # 3. 次日夜里若无任何新观察或新记忆 -> 依然跳过（0 空转消耗）
            stats3 = await app.state.maybe_run_sleep_consolidation(now=t_next_night)
            self.assertFalse(stats3["ran"])
            self.assertEqual(stats3["skipped_reason"], "nothing_new")
            self.assertEqual(len(llm.memory_calls), 1)
        finally:
            await app.stop()

    async def test_4_console_sleep_consolidate_manual_trigger(self) -> None:
        """验证 WebUI 调试台 action='sleep_consolidate' 可手动强制触发一次全局整理并落盘审计记录。"""
        cfg = _make_v1140_config(self._tmp_dir / "t4", self._repo_root)
        llm = _SleepProbeLLM({"operations": [], "profile_updates": []})
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            res = await handle_console_action(
                app,
                {"action": "sleep_consolidate", "force": True, "notify_ai": False},
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["action"], "sleep_consolidate")
            self.assertTrue(res["stats"]["ran"])
            self.assertEqual(len(llm.memory_calls), 1)
            self.assertEqual(res["event"]["action"], "sleep_consolidate")
        finally:
            await app.stop()

    async def test_invalid_nightly_results_leave_all_evidence_available_for_retry(self) -> None:
        cfg = _make_v1140_config(self._tmp_dir / "invalid-night", self._repo_root)
        cfg.memory.sleep_consolidation_max_retries_per_night = 10
        cfg.memory.sleep_consolidation_retry_backoff_sec = 0.0
        llm = _SleepProbeLLM()
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        self.addAsyncCleanup(app.stop)
        memory = app.state.long_term
        now = time.time()
        outside = memory.note_impression(content="unrelated unreviewed entry")
        app.db.update_memory(outside.id, status="archived")
        msg = app.db.append_message(Message("group:1", "group", "102", "Alice", "captured evidence"))
        memory.enqueue_sleep_observations([ObservedSpan(msg.chat_id, msg.chat_type, msg.seq, msg.seq)])
        invalid_target = {"operations": [
            {"action": "ADD", "content": "must not be partially saved"},
            {"action": "INVALIDATE", "id": outside.id},
        ]}
        for response in (
            LLMResponse(content='{"operations": ['),
            LLMResponse(content='[{"operations": []}]'),
            LLMResponse(content='{"operations": []}', finish_reason="content_filter"),
            LLMResponse(content='{"operations": null}'),
            LLMResponse(content=json.dumps(invalid_target)),
        ):
            with self.subTest(response=response), patch.object(llm, "chat_safe", return_value=response):
                stats = await memory.run_sleep_consolidation(now=now)
                self.assertFalse(stats["ran"])
                self.assertFalse(app.db.list_active_memories())
                self.assertEqual(app.db.get_memory(outside.id).status, "archived")
                status = memory.get_sleep_consolidation_status(now)
                self.assertEqual(status["pending_spans"], 1)
                self.assertEqual(status["last_run_day"], "")

        self.assertTrue((await memory.run_sleep_consolidation(now=now))["ran"])
        self.assertIn("captured evidence", llm.memory_calls[-1]["user"])
        self.assertEqual(memory.get_sleep_consolidation_status(now)["pending_spans"], 0)

    async def test_nightly_sleep_consolidation_scales_max_tokens_and_caps_retries(self) -> None:
        """验证睡眠整理按思考预算动态放大 max_tokens 防截断，且每晚失败重试受退避与次数上限保护。"""
        cfg = _make_v1140_config(self._tmp_dir / "sleep-retry-cap", self._repo_root)
        cfg.thinking.sleep_consolidate = "medium"
        cfg.thinking.budget_medium = 1536
        cfg.memory.sleep_consolidation_max_retries_per_night = 2
        cfg.memory.sleep_consolidation_retry_backoff_sec = 1800.0
        llm = _SleepProbeLLM()
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        self.addAsyncCleanup(app.stop)
        memory = app.state.long_term
        import datetime as _dt
        now = _dt.datetime(2026, 12, 11, 2, 0, 0).timestamp()
        msg = app.db.append_message(Message("group:1", "group", "102", "Alice", "测试睡眠整理截断保护"))
        memory.enqueue_sleep_observations([ObservedSpan(msg.chat_id, msg.chat_type, msg.seq, msg.seq)], now=now)

        truncated = LLMResponse(content="", finish_reason="length")
        with patch.object(llm, "chat_safe", wraps=llm.chat_safe) as spied:
            with patch.object(llm, "chat_safe", return_value=truncated) as mocked:
                s1 = await app.state.maybe_run_sleep_consolidation(now=now)
                self.assertFalse(s1["ran"])
                self.assertEqual(s1["fail_count"], 1)
                self.assertEqual(mocked.call_count, 1)
                # max_tokens 必须大于 budget_medium(1536) 至少留出 1400 给 JSON 正文
                self.assertGreaterEqual(mocked.call_args.kwargs["max_tokens"], 2900)

                # 10 分钟后仍在 30 分钟退避期内 -> 直接跳过，不再调用 LLM
                s_backoff = await app.state.maybe_run_sleep_consolidation(now=now + 600)
                self.assertFalse(s_backoff["ran"])
                self.assertEqual(s_backoff["skipped_reason"], "retry_backoff")
                self.assertEqual(mocked.call_count, 1)

                # 35 分钟后第 2 次重试仍失败 -> 达到每晚 2 次上限
                s2 = await app.state.maybe_run_sleep_consolidation(now=now + 2100)
                self.assertFalse(s2["ran"])
                self.assertEqual(s2["fail_count"], 2)
                self.assertEqual(mocked.call_count, 2)

                # 2 小时后依然受当晚重试上限拦截，绝不再整夜死循环烧钱
                s3 = await app.state.maybe_run_sleep_consolidation(now=now + 7200)
                self.assertFalse(s3["ran"])
                self.assertIn("retry_limit_reached", s3["skipped_reason"])
                self.assertEqual(mocked.call_count, 2)
            _ = spied

        # 手动 force=True 仍可强制恢复，成功后清零失败计数
        s_force = await app.state.maybe_run_sleep_consolidation(force=True, now=now + 7500)
        self.assertTrue(s_force["ran"])
        st = memory.get_sleep_consolidation_status(now + 7500)
        self.assertEqual(st["fail_count"], 0)
        self.assertEqual(st["fail_day"], "")

    async def test_realtime_batch_with_only_malformed_operations_retries_captured_evidence(self) -> None:
        cfg = _make_v1140_config(self._tmp_dir / "realtime-retry", self._repo_root)
        cfg.memory.consolidation_schedule = "realtime"
        reply = {"operations": [{"action": "ADD", "content": "invalid", "importance": "invalid"}]}
        llm = _SleepProbeLLM(reply)
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        self.addAsyncCleanup(app.stop)
        memory = app.state.long_term
        msg = app.db.append_message(Message("group:1", "group", "102", "Alice", "evidence from earlier session"))
        now = time.time()
        event = SessionClosedEvent(
            "first", now, now, "model_closed",
            observed_spans=[ObservedSpan(msg.chat_id, msg.chat_type, msg.seq, msg.seq)],
        )
        self.assertEqual((await memory.handle_session_closed(event))["applied"], 0)

        reply["operations"] = [
            {"action": "INVALIDATE", "id": "invalid"},
            {"action": "ADD", "content": "recovered from the prior observation"},
        ]
        retry = SessionClosedEvent("second", now, now, "model_closed")
        self.assertEqual((await memory.handle_session_closed(retry))["applied"], 1)
        self.assertIn("evidence from earlier session", llm.memory_calls[-1]["user"])
        self.assertEqual([m.content for m in app.db.list_active_memories()], ["recovered from the prior observation"])

    async def test_cancelled_preparation_and_failed_commit_keep_entire_nightly_batch(self) -> None:
        cfg = _make_v1140_config(self._tmp_dir / "night-atomic", self._repo_root)
        llm = _SleepProbeLLM()
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        self.addAsyncCleanup(app.stop)
        memory = app.state.long_term
        now = time.time()
        existing = memory.note_impression(content="unchanged original")
        msg = app.db.append_message(Message("group:1", "group", "102", "Alice", "captured evidence"))
        memory.enqueue_sleep_observations(
            [ObservedSpan(msg.chat_id, msg.chat_type, msg.seq, msg.seq)], memo="retry my memo"
        )
        llm._reply = {
            "operations": [
                {"action": "INVALIDATE", "id": existing.id},
                {"action": "ADD", "content": "prepared new entry"},
            ],
            "profile_updates": [{"user_id": "102", "nickname": "Alice", "impression": "observant"}],
        }
        preparing = asyncio.Event()

        async def blocked_embed(_texts):
            preparing.set()
            await asyncio.Future()

        def assert_pending() -> None:
            self.assertEqual([m.content for m in app.db.list_active_memories()], [existing.content])
            self.assertIsNone(app.state.people.get("102"))
            status = memory.get_sleep_consolidation_status(now)
            self.assertEqual((status["pending_spans"], status["pending_memos"]), (1, 1))
            self.assertEqual(status["last_run_day"], "")

        with patch.object(llm, "embed", side_effect=blocked_embed):
            task = asyncio.create_task(memory.run_sleep_consolidation(now=now))
            try:
                await asyncio.wait_for(preparing.wait(), timeout=2)
                assert_pending()
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        assert_pending()

        app.db._conn.execute("""
            CREATE TRIGGER reject_run_marker BEFORE INSERT ON runtime_state
            WHEN NEW.key = 'sleep_consolidation_state'
            BEGIN SELECT RAISE(ABORT, 'failed run marker'); END
        """)
        try:
            self.assertFalse((await memory.run_sleep_consolidation(now=now))["ran"])
            assert_pending()
        finally:
            app.db._conn.execute("DROP TRIGGER reject_run_marker")
        self.assertTrue((await memory.run_sleep_consolidation(now=now))["ran"])
        self.assertEqual(app.db.get_memory(existing.id).status, "invalidated")
        self.assertEqual(app.state.people.get("102").impression, "observant")

    async def test_nightly_acknowledges_only_rendered_and_captured_evidence(self) -> None:
        cfg = _make_v1140_config(self._tmp_dir / "night-ack", self._repo_root)
        cfg.memory.sleep_consolidation_max_transcript_chars = 600
        llm = _SleepProbeLLM()
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        self.addAsyncCleanup(app.stop)
        peer = KatBotDB(cfg.db_path)
        self.addCleanup(peer.close)
        memory = app.state.long_term
        peer_memory = LongTermMemoryState(peer, llm, cfg.memory, cfg.horizon)
        msgs = [
            app.db.append_message(Message("group:1", "group", "102", "Alice", f"known-{i} " + "x" * 130))
            for i in range(8)
        ]
        memory.enqueue_sleep_observations(
            [ObservedSpan("group:1", "group", msgs[0].seq, msgs[-1].seq)], memo="repeated memo"
        )
        arrived = asyncio.Event()
        unblock = asyncio.Event()
        original_chat = llm.chat_safe

        async def wait_for_writer(*args, **kwargs):
            arrived.set()
            await unblock.wait()
            return await original_chat(*args, **kwargs)

        with patch.object(llm, "chat_safe", side_effect=wait_for_writer):
            task = asyncio.create_task(memory.run_sleep_consolidation())
            try:
                await asyncio.wait_for(arrived.wait(), timeout=2)
                later = peer.append_message(Message("group:1", "group", "102", "Alice", "arrived during request"))
                peer_memory.enqueue_sleep_observations(
                    [ObservedSpan(later.chat_id, later.chat_type, later.seq, later.seq)], memo="repeated memo"
                )
            finally:
                unblock.set()
                stats = await asyncio.wait_for(task, timeout=2)
        self.assertTrue(stats["ran"])
        first = llm.memory_calls[-1]["user"]
        self.assertIn("known-0", first)
        self.assertNotIn("known-7", first)
        self.assertNotIn("arrived during request", first)
        pending = peer_memory.build_sleep_consolidation_payload()["user_prompt"]
        self.assertNotIn("known-0", pending)
        self.assertIn("repeated memo", pending)
        self.assertEqual(peer_memory.get_sleep_consolidation_status()["pending_spans"], 2)
        # The early unrendered tail may still fill the next request; drain it before checking the new enqueue.
        for _ in range(3):
            if "arrived during request" in pending:
                break
            self.assertTrue((await memory.run_sleep_consolidation(force=True))["ran"])
            pending = peer_memory.build_sleep_consolidation_payload()["user_prompt"]
        self.assertIn("arrived during request", pending)

    async def test_rendering_a_later_span_does_not_ack_an_earlier_truncated_tail(self) -> None:
        cfg = _make_v1140_config(self._tmp_dir / "night-disjoint", self._repo_root)
        cfg.memory.sleep_consolidation_max_transcript_chars = 600
        llm = _SleepProbeLLM()
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        self.addAsyncCleanup(app.stop)
        memory = app.state.long_term
        messages = [
            app.db.append_message(Message("group:1", "group", "102", "Alice", text))
            for text in ("first " + "x"*130, "second " + "y"*130, "tail " + "z"*130,
                         "not observed", "separate later observation")
        ]
        memory.enqueue_sleep_observations([
            ObservedSpan("group:1", "group", messages[0].seq, messages[2].seq),
            ObservedSpan("group:1", "group", messages[4].seq, messages[4].seq),
        ])
        self.assertTrue((await memory.run_sleep_consolidation(force=True))["ran"])
        first = llm.memory_calls[-1]["user"]
        self.assertIn(messages[0].content, first)
        self.assertIn(messages[4].content, first)
        self.assertNotIn(messages[2].content, first)
        self.assertTrue((await memory.run_sleep_consolidation(force=True))["ran"])
        second = llm.memory_calls[-1]["user"]
        self.assertIn(messages[2].content, second)
        self.assertNotIn(messages[4].content, second)
        self.assertNotIn(messages[3].content, first + second)

    async def test_other_connection_reset_invalidates_prepared_work_and_pre_reset_session(self) -> None:
        cfg = _make_v1140_config(self._tmp_dir / "night-reset", self._repo_root)
        llm = _SleepProbeLLM({"operations": [{"action": "ADD", "content": "deleted evidence resurrected"}]})
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        self.addAsyncCleanup(app.stop)
        peer = KatBotDB(cfg.db_path)
        self.addCleanup(peer.close)
        memory = app.state.long_term
        old = app.db.append_message(Message("group:1", "group", "102", "Alice", "old observed chat"))
        old_span = ObservedSpan(old.chat_id, old.chat_type, old.seq, old.seq)
        memory.enqueue_sleep_observations([old_span])
        event = SessionClosedEvent(
            "pre-reset", time.time(), time.time(), "model_closed",
            observed_spans=[old_span], memory_generation=app.db.memory_work_generation(),
        )
        preparing = asyncio.Event()
        unblock = asyncio.Event()

        async def wait_for_purge(_texts):
            preparing.set()
            await unblock.wait()
            return [[1.0, 2.0]]

        with patch.object(llm, "embed", side_effect=wait_for_purge):
            task = asyncio.create_task(memory.run_sleep_consolidation())
            try:
                await asyncio.wait_for(preparing.wait(), timeout=2)
                peer.purge_all_memories_and_profiles()
                await memory.handle_session_closed(event)
                later = peer.append_message(Message("group:1", "group", "103", "Bob", "new observed chat"))
                memory.enqueue_sleep_observations([ObservedSpan(later.chat_id, later.chat_type, later.seq, later.seq)])
            finally:
                unblock.set()
                stats = await asyncio.wait_for(task, timeout=2)
        self.assertFalse(stats["ran"])
        self.assertFalse(app.db.list_active_memories())
        self.assertEqual(memory.get_sleep_consolidation_status()["last_run_day"], "")
        pending = memory.build_sleep_consolidation_payload()["user_prompt"]
        self.assertIn("new observed chat", pending)
        self.assertNotIn("old observed chat", pending)

    async def test_reset_aborts_the_entire_in_flight_midterm_promotion_batch(self) -> None:
        cfg = _make_v1140_config(self._tmp_dir / "promotion-reset", self._repo_root)
        cfg.memory.board_promote_min_age_hours = 0.5
        cfg.memory.board_promote_min_eff_priority = 0.05
        llm = _SleepProbeLLM()
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        self.addAsyncCleanup(app.stop)
        peer = KatBotDB(cfg.db_path)
        self.addCleanup(peer.close)
        now = time.time()
        plans = [
            app.db.add_plan(content, created_at=now - 3600, base_priority=1.0)
            for content in ("first promotable note", "second promotable note")
        ]
        preparing = asyncio.Event()
        unblock = asyncio.Event()

        async def wait_for_purge(_texts):
            preparing.set()
            await unblock.wait()
            return None

        with patch.object(llm, "embed", side_effect=wait_for_purge):
            task = asyncio.create_task(app.state.promote_due_midterm_items(now))
            try:
                await asyncio.wait_for(preparing.wait(), timeout=2)
                peer.purge_all_memories_and_profiles(include_profiles=False, clear_sleep_queue=False)
            finally:
                unblock.set()
                promoted = await asyncio.wait_for(task, timeout=2)
        self.assertEqual(promoted, 0)
        self.assertFalse(app.db.list_active_memories())
        self.assertEqual([app.db.get_plan(plan.id) for plan in plans], plans)

    async def test_confirmed_outbox_text_is_replayed_after_restart(self) -> None:
        cfg = _make_v1140_config(self._tmp_dir / "outbox-night", self._repo_root)
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=_SleepProbeLLM(), capabilities=[])
        try:
            app.db.upsert_chat("group:1", "group", "test group")
            app.outbox.enqueue_batch([OutboxItem("group:1", "group", "test group", text="confirmed outbox text")])
            self.assertTrue(await app.outbox.wait_idle(timeout=2))
            self.assertEqual([x["text"] for x in transport.sent_log], ["confirmed outbox text"])
        finally:
            await app.stop()

        llm = _SleepProbeLLM()
        restarted = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        self.addAsyncCleanup(restarted.stop)
        self.assertTrue((await restarted.state.long_term.run_sleep_consolidation())["ran"])
        self.assertIn("confirmed outbox text", llm.memory_calls[-1]["user"])

    async def test_purge_rejects_non_booleans_and_leaves_unselected_data_intact(self) -> None:
        cfg = _make_v1140_config(self._tmp_dir / "purge-selection", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=_SleepProbeLLM(), capabilities=[])
        self.addAsyncCleanup(app.stop)
        server = WebUIServer(app, port=0)
        self.addAsyncCleanup(server.stop)
        app.state.people.observe_sender("102", "Alice")
        app.state.long_term.note_impression(content="tagged lifetime memory", person_ids=["102"])
        plan = app.db.add_plan("midterm note", person_ids=["102"])
        app.state.long_term.enqueue_sleep_observations([], memo="queued memo")

        async with InProcessWebUIClient(server) as client:
            for endpoint, flags in (
                ("purge_person", ("include_profiles", "clear_midterm_person_tags")),
                ("purge_all", ("include_memories", "include_profiles", "clear_midterm_person_tags", "clear_sleep_queue")),
            ):
                for flag in flags:
                    response = await client.post(f"/api/memories/{endpoint}", json={flag: "false"})
                    self.assertEqual(response.status_code, 400)
            self.assertEqual(app.db.get_plan(plan.id).person_ids, ["102"])
            self.assertEqual(len(app.db.list_active_memories()), 1)
            self.assertIsNotNone(app.state.people.get("102"))

            response = await client.post("/api/memories/purge_all", json={
                "include_memories": False, "include_profiles": True,
                "clear_midterm_person_tags": False, "clear_sleep_queue": False,
            })
            self.assertEqual(response.status_code, 200, response.text)
            displayed = (await client.get("/api/memories")).json()["items"]
            self.assertEqual(displayed[0]["person_names"], ["102"])
            self.assertIsNone(app.state.people.get("102"))
            app.state.people.observe_sender("102", "new display name")
            self.assertEqual(app.state.people.get("102").canonical_name, "new display name")

            response = await client.post("/api/memories/purge_all", json={
                "include_memories": True, "include_profiles": False, "clear_sleep_queue": False,
            })
            self.assertEqual(response.status_code, 200, response.text)
            self.assertFalse(app.db.list_active_memories())
            self.assertEqual(app.db.get_plan(plan.id).person_ids, ["102"])
            self.assertIsNotNone(app.state.people.get("102"))
            self.assertEqual(app.state.long_term.get_sleep_consolidation_status()["pending_memos"], 1)



    async def test_memory_recall_serendipity_and_progressive_skill(self) -> None:
        """验证统一长期记忆池召回、随机联想抽样以及 Skill 动态挂载按需工具。"""
        llm = MockLLMClient(
            scripted_responses=[
                # 1. 打开群聊
                LLMResponse(tool_calls=[ToolCall("m1", "open_chat", {"chat_id": "group:4004"})]),
                # 2. 统一记忆池中 recall_memory 可同时检索 user 与 group 印象
                LLMResponse(
                    tool_calls=[ToolCall("m2", "recall_memory", {"query": "烤肉 奶茶"})]
                ),
                # 3. 尚未加载 skill 时尝试调用动态工具 roll_or_pick 应被拦截
                LLMResponse(
                    tool_calls=[ToolCall("m3", "roll_or_pick", {"mode": "coin"})]
                ),
                # 4. 加载 casual_games Skill 后再调用 roll_or_pick 应成功
                LLMResponse(
                    tool_calls=[ToolCall("m4", "load_skill", {"skill_name": "casual_games"})]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall("m5", "roll_or_pick", {"mode": "pick", "options": ["火锅", "烧烤"]})
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall("m6", "close_session", {"short_term_memo": "测试完毕"})
                    ]
                ),
            ]
        )
        app, transport = self._build_app(llm)
        try:
            app.memory.note_impression(
                content="小明之前提过超爱吃韩式烤肉",
                scope_type="user",
                scope_id="2001",
                keywords="烤肉 小明",
                importance=0.9,
            )
            app.memory.note_impression(
                content="群里大家都觉得周四拼奶茶最划算",
                scope_type="group",
                scope_id="4004",
                keywords="奶茶 周四",
                importance=0.8,
            )
            await transport.inject_message(
                chat_id="group:4004",
                chat_name="吃货群",
                sender_id="u2",
                sender_name="小红",
                content="晚上吃火锅还是烧烤？",
            )

            await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT)

            # 验证非紧急心跳的 Wake Observation 里包含随机联想区块与 Skill 目录
            wake_msg = llm.call_history[0]["messages"][1]["content"]
            self.assertIn("随机飘过的零星联想", wake_msg)
            self.assertIn("casual_games", wake_msg)

            tool_outputs = collect_tool_outputs(llm.call_history)

            # 统一记忆池应同时召回 user 与 group 印象
            self.assertIn("拼奶茶", tool_outputs[1])
            self.assertIn("韩式烤肉", tool_outputs[1])

            # 未 load_skill 前调用动态工具应提示未启用；load_skill 后成功返回挑选项
            self.assertIn("尚未启用", tool_outputs[2])
            self.assertIn("已为你解锁专属工具：roll_or_pick", tool_outputs[3])
            self.assertTrue("火锅" in tool_outputs[4] or "烧烤" in tool_outputs[4])
        finally:
            await app.stop()

    async def test_observed_only_memory_consolidation_and_example_config(self) -> None:
        """验证“所见即所记”后台记忆巩固，并校验 config.example.toml 可正常加载。"""
        from katbot.config import load_config

        example_cfg = load_config(self._repo_root / "config.example.toml")
        self.assertEqual(example_cfg.bot.name, "Kat")
        self.assertEqual(example_cfg.horizon.handoff_tail_count, 8)
        self.assertEqual(example_cfg.llm.models_file, "models.toml")
        self.assertEqual(example_cfg.prompts.base_pack, "Basic")
        self.assertEqual(example_cfg.prompts.pack, "Basic")
        self.assertEqual(example_cfg.prompts.system, "system.md")

        # 验证独立 models.toml 源加载与角色引用解析
        tmp_cfg_dir = self._tmp_dir / "cfg_split"
        tmp_cfg_dir.mkdir(parents=True, exist_ok=True)
        (tmp_cfg_dir / "models.toml").write_text(
            '[sources.test_hub]\napi_base = "https://example.invalid/v1"\napi_key = "sk-test-local"\n',
            encoding="utf-8",
        )
        (tmp_cfg_dir / "config.toml").write_text(
            '[llm]\nmodels_file = "models.toml"\n'
            '[llm.main]\nsource = "test_hub"\nmodel = "qwen3.8-flash"\n'
            '[llm.skim]\nsource = "test_hub"\nmodel = "deepseek-v4.1-flash"\n',
            encoding="utf-8",
        )
        split_cfg = load_config(tmp_cfg_dir / "config.toml")
        self.assertEqual(split_cfg.llm.route("main").api_base, "https://example.invalid/v1")
        self.assertEqual(split_cfg.llm.route("main").api_key, "sk-test-local")
        self.assertEqual(split_cfg.llm.route("skim").model, "deepseek-v4.1-flash")

        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(tool_calls=[ToolCall("o1", "open_chat", {"chat_id": "group:6006"})]),
                LLMResponse(
                    tool_calls=[ToolCall("o2", "close_session", {"short_term_memo": "只看了最新几句"})]
                ),
            ]
        )
        cfg = make_test_config(self._tmp_dir / 'obs_cfg')
        cfg.data_dir = self._tmp_dir
        cfg.memory.enable_background_consolidation = True
        cfg.memory.consolidation_schedule = "realtime"
        cfg.horizon.open_chat_latest_count = 3
        cfg.horizon.wake_preview_enabled = False
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[FunDiceCapability()])
        try:
            # 灌入 10 条消息：前 7 条机器人不会看到，只看最后 3 条
            for i in range(1, 11):
                await transport.inject_message(
                    chat_id="group:6006",
                    chat_name="所见即所记测试群",
                    sender_id="u1",
                    sender_name="阿明",
                    content=f"消息内容_{i:02d}",
                )

            await app.trigger_manual_wake()
            await app.bus.wait_background_tasks(timeout=3.0)

            mem_calls = [c for c in llm.call_history if c["role"] == "memory"]
            self.assertEqual(len(mem_calls), 1)
            mem_prompt = mem_calls[0]["messages"][1]["content"]
            # 只有机器人实际看过的第 08、09、10 条被送进后台巩固，前 7 条绝不偷看
            self.assertIn("消息内容_10", mem_prompt)
            self.assertIn("消息内容_08", mem_prompt)
            self.assertNotIn("消息内容_01", mem_prompt)
            self.assertNotIn("消息内容_05", mem_prompt)
        finally:
            await app.stop()

    async def test_embedding_hybrid_rrf_recall_and_graceful_fallback(self) -> None:
        """验证 Embedding float32 BLOB 落库、无字面重合的语义召回(RRF)以及接口异常时静默降级为纯 FTS5。"""

        def fake_embed(texts: list[str]) -> list[list[float]]:
            vecs: list[list[float]] = []
            for t in texts:
                if any(k in t for k in ("怕冷", "羽绒服", "冬天", "保暖")):
                    vecs.append([1.0, 0.0, 0.0])
                elif any(k in t for k in ("游戏", "显卡", "开黑")):
                    vecs.append([0.0, 1.0, 0.0])
                else:
                    vecs.append([0.0, 0.0, 1.0])
            return vecs

        llm = MockLLMClient(embed_fn=fake_embed)
        app, _transport = self._build_app(llm)
        try:
            await app.memory.anote_impression(
                content="阿明特别怕冷，天一凉就裹羽绒服",
                scope_type="user",
                scope_id="2001",
                keywords="阿明 羽绒服",
                importance=0.8,
            )
            await app.memory.anote_impression(
                content="老王刚换了新显卡准备周末开黑",
                scope_type="user",
                scope_id="2002",
                keywords="老王 显卡",
                importance=0.8,
            )

            # 1. 查询词“冬天保暖习惯”与原文“怕冷/羽绒服”完全零字面重合，全靠 Embedding 语义召回！
            hits = await app.memory.recall("冬天保暖习惯", top_k=2)
            self.assertTrue(len(hits) >= 1)
            self.assertIn("羽绒服", hits[0].content)

            # 2. 模拟 Embedding 接口突发故障抛错 -> 应静默降级为纯 FTS5，不抛异常且仍可召回字面匹配
            def broken_embed(_texts: list[str]) -> list[list[float]]:
                raise RuntimeError("embedding api timeout")

            llm._embed_fn = broken_embed
            fallback_hits = await app.memory.recall("老王 显卡", top_k=2)
            self.assertEqual(len(fallback_hits), 1)
            self.assertIn("新显卡", fallback_hits[0].content)
        finally:
            await app.stop()

    async def test_3_cjk_fts5_blindspot_fix_two_stage_mem0_and_speaker_attribution(self) -> None:
        """验证 CJK FTS5 长查询修复、两阶段 Mem0 精确去重更新（UPDATE 而非重复 ADD）与 note_impression 群友归属。"""

        class _TwoStageLLM(BaseLLMClient):
            def __init__(self) -> None:
                super().__init__()
                self.mem_calls: list[list[dict[str, Any]]] = []

            async def chat(
                self,
                messages: list[dict[str, Any]],
                *,
                tools: list[dict[str, Any]] | None = None,
                role: str = "main",
                temperature: float | None = None,
                max_tokens: int | None = None,
            ) -> LLMResponse:
                self.mem_calls.append(messages)
                if len(self.mem_calls) == 1:
                    # 阶段一：抽出候选原子事实
                    return LLMResponse(
                        content=json.dumps(
                            {
                                "candidates": [
                                    {
                                        "scope_type": "user",
                                        "scope_id": "u_wang",
                                        "category": "preference",
                                        "content": "小王现在改喝冰美式了，不喝拿铁了",
                                        "keywords": "小王 冰美式 拿铁 咖啡",
                                        "importance": 0.8,
                                        "confidence": 0.9,
                                    }
                                ],
                                "profile_updates": [],
                            },
                            ensure_ascii=False,
                        )
                    )
                # 阶段二：看到逐条检索到的旧记忆 id -> 精确 UPDATE
                user_txt = messages[1]["content"]
                assert "小王喜欢喝拿铁咖啡" in user_txt, f"stage2 missing old memory: {user_txt}"
                # 提取旧记忆 id
                import re

                m_id = re.search(r"id=(\d+)", user_txt)
                assert m_id is not None
                old_id = int(m_id.group(1))
                return LLMResponse(
                    content=json.dumps(
                        {
                            "operations": [
                                {
                                    "action": "UPDATE",
                                    "target_id": old_id,
                                    "scope_type": "user",
                                    "scope_id": "u_wang",
                                    "category": "preference",
                                    "content": "小王以前爱喝拿铁，现在改喝冰美式了",
                                    "keywords": "小王 冰美式 拿铁 咖啡",
                                    "importance": 0.85,
                                    "confidence": 0.92,
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                )

        cfg = make_test_config(self._tmp_dir / 'fts_t3', background_consolidation=True)
        cfg.memory.consolidation_schedule = "realtime"
        cfg.memory.consolidation_two_stage = True
        llm = _TwoStageLLM()
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            app.state.people.observe_sender("u_wang", "小王")

            # 1. 验证 note_impression(about_nickname="小王") 自动归属到 user:u_wang
            ctx = ToolExecutionContext(session_id="s_mem", focus_chat_id="group:800", focus_chat_type="group")
            await app.broker.execute(
                "note_impression",
                {
                    "content": "小王喜欢喝拿铁咖啡",
                    "about_nickname": "小王",
                    "category": "preference",
                    "keywords": "拿铁 咖啡",
                },
                ctx,
            )
            mems_init = app.db.list_active_memories(limit=10)
            self.assertEqual(len(mems_init), 1)
            self.assertEqual(mems_init[0].scope_type, "user")
            self.assertEqual(mems_init[0].scope_id, "u_wang")

            # 2. 验证 CJK FTS5 盲区修复：长段落尾部第 25+ 汉字处的关键词依然能召回
            long_query = "今天中午大家聊了天气预报和周末出游安排以及各种无关琐事之后突然提起拿铁咖啡"
            fts_hits = app.db.search_memories_fts(long_query, limit=5)
            self.assertGreaterEqual(len(fts_hits), 1)
            self.assertEqual(fts_hits[0][0].id, mems_init[0].id)

            # 3. 触发两阶段 Mem0 巩固 -> 应更新原记忆而非重复 ADD 出第二条
            msg = app.db.append_message(
                Message(
                    chat_id="group:800",
                    chat_type="group",
                    sender_id="u_wang",
                    sender_name="小王",
                    content="最近戒奶了，改成天天喝冰美式",
                ),
                chat_name="咖啡群",
            )
            ev = SessionClosedEvent(
                session_id="s_mem",
                started_at=time.time() - 10,
                ended_at=time.time(),
                close_reason="model_closed",
                observed_spans=[ObservedSpan("group:800", "group", msg.seq, msg.seq)],
                short_term_memo="小王说改喝冰美式了",
            )
            res = await app.state.long_term.handle_session_closed(ev)
            self.assertEqual(len(llm.mem_calls), 2)
            self.assertEqual(res["applied"], 1)
            mems_after = app.db.list_active_memories(limit=10)
            self.assertEqual(len(mems_after), 1)
            self.assertIn("冰美式", mems_after[0].content)
        finally:
            await app.stop()

    async def test_4_consolidation_passes_existing_impressions_and_parses_people_tags(self) -> None:
        """验证后台巩固会把本轮发言人已有印象传给整理 LLM（防盲目覆写），并解析 candidates.people 多人物标签。"""

        class _ConsolidationProbeLLM(BaseLLMClient):
            def __init__(self) -> None:
                super().__init__()
                self.captured_user_prompts: list[str] = []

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
                self.captured_user_prompts.append(str(messages[-1]["content"]))
                return LLMResponse(
                    content=json.dumps(
                        {
                            "candidates": [
                                {
                                    "scope_type": "group",
                                    "scope_id": "400",
                                    "people": ["阿林", "6002"],
                                    "category": "relation",
                                    "content": "阿林和老周是大学舍友，经常互相吐槽",
                                    "keywords": "阿林 老周 舍友",
                                    "importance": 0.78,
                                    "confidence": 0.9,
                                }
                            ],
                            "profile_updates": [
                                {
                                    "user_id": "6001",
                                    "nickname": "阿林",
                                    "impression": "爱喝冰美式的熬夜党，也是老周的大学舍友",
                                    "familiarity": "熟络",
                                }
                            ],
                        },
                        ensure_ascii=False,
                    )
                )

        cfg = make_test_config(self._tmp_dir / 'tags_t4')
        cfg.memory.enable_background_consolidation = True
        cfg.memory.consolidation_schedule = "realtime"
        probe_llm = _ConsolidationProbeLLM()
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=probe_llm, capabilities=[])
        try:
            app.state.people.observe_sender("6001", "阿林", raw_nickname="阿林", chat_id="group:400", chat_name="老友群")
            app.state.people.observe_sender("6002", "老周", raw_nickname="老周", chat_id="group:400", chat_name="老友群")
            app.state.people.update_impression("6001", impression="爱喝冰美式的熬夜党", familiarity="眼熟")

            await transport.inject_message(
                chat_id="group:400",
                chat_name="老友群",
                sender_id="6001",
                sender_name="阿林",
                content="我和老周大学当了四年舍友",
                raw={"sender": {"nickname": "阿林"}},
            )
            await transport.inject_message(
                chat_id="group:400",
                chat_name="老友群",
                sender_id="6002",
                sender_name="老周",
                content="别提了天天听你敲机械键盘",
                raw={"sender": {"nickname": "老周"}},
            )

            latest = app.db.get_latest_messages("group:400", 5)
            ev = SessionClosedEvent(
                session_id="sess_cons",
                started_at=time.time() - 5,
                ended_at=time.time(),
                close_reason="close_session",
                observed_spans=[
                    ObservedSpan("group:400", "group", latest[0].seq, latest[-1].seq, mode="verbatim")
                ],
                short_term_memo="听阿林和老周聊大学舍友趣事",
                focus_chat_id="group:400",
            )
            await app.state.handle_session_closed(ev)

            # 1. 验证传给巩固 LLM 的 Prompt 包含旧印象（增量融合依据）
            self.assertEqual(len(probe_llm.captured_user_prompts), 1)
            self.assertIn("爱喝冰美式的熬夜党", probe_llm.captured_user_prompts[0])
            self.assertIn("增量融合", probe_llm.captured_user_prompts[0])

            # 2. 验证合并后画像生效且长期记忆挂载双人物标签 (6001 & 6002)
            p_lin = app.db.get_user_profile("6001")
            self.assertIn("冰美式", p_lin.impression)
            self.assertIn("舍友", p_lin.impression)
            mems_lin = app.db.list_memories_by_person("6001")
            mems_zhou = app.db.list_memories_by_person("6002")
            self.assertEqual(len(mems_lin), 1)
            self.assertEqual(mems_lin[0].id, mems_zhou[0].id)
            self.assertEqual(set(mems_lin[0].person_ids), {"6001", "6002"})
        finally:
            await app.stop()

    def test_p1_8_decay_asc_ttl_and_fts_trigger(self) -> None:
        cfg = make_test_config(self._tmp_dir / "p1_8")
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

        tmp = self._tmp_dir / "p1_10"
        cfg = make_test_config(tmp)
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

            cfg.memory.enable_background_consolidation = True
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

if __name__ == "__main__":
    unittest.main()
