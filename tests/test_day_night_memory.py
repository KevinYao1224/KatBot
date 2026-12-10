"""KatBot v1.14.0 昼夜双轨主观记忆体系测试：
1. 白天主模型 notes.people 0 额外步数主观印象/好感微调 + 0-Token 熟络度自动演进；
2. 白天 sleep_nightly 模式 0 LLM 调用持久化观察区间缓冲（重启不丢，严格所见即所记）；
3. 夜晚 SLEEPING 全局单次整理（注入激活包人格 + 中期池 + 今日新旧记忆查重合并 + 活跃档案 + 已观察片段）+ 当日幂等冷却；
4. WebUI 调试台 sleep_consolidate 手动触发与 /api/overview 状态透出。
"""

from __future__ import annotations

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

import httpx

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


class TestV1140DayNightMemory(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="katbot_v1140_"))
        self._repo_root = Path(__file__).resolve().parent.parent
        self.addCleanup(shutil.rmtree, self._tmp_dir, ignore_errors=True)

    async def test_1_version_budget_subjective_notes_people_and_auto_familiarity(self) -> None:
        """验证 v1.14.0 版本、字符红线、退场 notes.people 主观人物印象直写与 0-Token 熟络度自动演进。"""
        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (1, 14, 0))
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
        await server.start()
        self.addAsyncCleanup(server.stop)
        app.state.people.observe_sender("102", "Alice")
        app.state.long_term.note_impression(content="tagged lifetime memory", person_ids=["102"])
        plan = app.db.add_plan("midterm note", person_ids=["102"])
        app.state.long_term.enqueue_sleep_observations([], memo="queued memo")

        async with httpx.AsyncClient(base_url=server.url, timeout=2, trust_env=False) as client:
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


if __name__ == "__main__":
    unittest.main()
