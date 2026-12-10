"""KatBot v1.8.2 专项端到端测试：
1. 分档字符预算预览（心跳轻量 vs 高意向加宽）+ 混合 Embedding RAG 高阈值预注入（vec_sim 门控、touch=False、超时降级）；
2. 每群/每人最近一次互动锚点（0 额外 LLM 写入、预览窗口内自动去重、跨时段浮现、纯潜水不覆盖且保留上轮交接）；
3. close_session(react=...) 1 步只贴表情或回戳不说话（含中文别名与 poke:目标 解析、备忘可选）；
4. 休息期温和未读蓄水门槛（rest_min_unread=2 + rest_max_unread_age_sec 超时兜底，不影响 @ 与 2+ 正常对话）；
5. v1.8.2 版本号、Core Tool Schema / System Prompt 紧凑预算与配置包字段往返校验。
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from katbot import __version__
from katbot.app import KatBotApp
from katbot.config import (
    BotIdentityConfig,
    KatBotConfig,
    LLMConfig,
    PromptsConfig,
    TransportConfig,
    WebUIConfig,
)
from katbot.config_packs import apply_sanitized_payload_to_config, snapshot_config_dict
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.store.db import pack_embedding
from katbot.store.models import MemoryItem, Message, WakeReason, WakeSignal
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport


def _make_v182_config(tmp_dir: Path, repo_root: Path) -> KatBotConfig:
    return KatBotConfig(
        data_dir=tmp_dir,
        skills_dir=repo_root / "skills",
        configs_dir=repo_root / "configs",
        bot=BotIdentityConfig(
            name="Kat",
            self_id="999999",
            admin_ids=["10000"],
            special_private_ids=["88888"],
        ),
        prompts=PromptsConfig(
            base_dir=repo_root / "prompts",
            pack="Basic",
            base_pack="Basic",
            hot_reload=False,
        ),
        transport=TransportConfig(mode="mock", send_interval_min_sec=0.0, send_interval_max_sec=0.0),
        llm=LLMConfig(provider="mock"),
        webui=WebUIConfig(enabled=False),
    )


class _SemanticEmbedMockLLM(MockLLMClient):
    """带确定性语义向量的 Mock LLM：含“火锅/涮锅/搓一顿”映射至 [1, 0]，其余映射至 [0, 1]。"""

    def __init__(self, *, scripted_responses: list[LLMResponse] | None = None, delay_sec: float = 0.0) -> None:
        super().__init__(scripted_responses=scripted_responses)
        self._delay_sec = delay_sec

    async def embed(self, texts: list[str]) -> list[list[float]] | None:
        if self._delay_sec > 0:
            await asyncio.sleep(self._delay_sec)
        vecs: list[list[float]] = []
        for t in texts:
            if any(k in t for k in ("火锅", "涮锅", "搓一顿", "川菜")):
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        return vecs


class V182FeaturesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parents[1]
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="katbot_v182_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    async def test_1_tiered_char_budget_and_hybrid_rag_preload_with_touch_false(self) -> None:
        """验证分档字符预算预览、混合 Embedding RAG 高阈值预注入（过滤低分噪声 + touch=False）与超时降级。"""
        cfg = _make_v182_config(self._tmp_dir / "t1", self._repo_root)
        cfg.horizon.wake_preview_messages = 5
        cfg.horizon.wake_preview_max_chars = 180
        cfg.horizon.wake_preview_active_messages = 8
        cfg.horizon.wake_preview_active_max_chars = 900
        cfg.memory.serendipity_count = 0
        cfg.memory.wake_rag_enabled = True
        cfg.memory.wake_rag_min_vec_sim = 0.50
        cfg.memory.enable_background_consolidation = False

        llm = _SemanticEmbedMockLLM(
            scripted_responses=[
                LLMResponse(tool_calls=[ToolCall("c1", "close_session", {})]),
                LLMResponse(tool_calls=[ToolCall("c2", "close_session", {})]),
            ]
        )
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            now = time.time()
            # 写入 2 条带向量的长期记忆：1 条语义高度相关（火锅 vs 搓一顿），1 条完全无关（修电脑）
            hotpot_id = app.db.add_memory_raw(
                MemoryItem(
                    scope_type="user",
                    scope_id="u2",
                    category="preference",
                    content="小红最爱吃重庆九宫格火锅且不吃香菜",
                    keywords="小红 重庆火锅 香菜",
                    importance=0.8,
                    confidence=0.9,
                    created_at=now - 3 * 86400,
                    last_accessed_at=now - 3 * 86400,
                ),
                embedding_blob=pack_embedding([1.0, 0.0]),
            ).id
            _other_id = app.db.add_memory_raw(
                MemoryItem(
                    scope_type="user",
                    scope_id="u3",
                    category="fact",
                    content="阿强上周刚修好了旧笔记本主板",
                    keywords="阿强 笔记本 主板",
                    importance=0.8,
                    confidence=0.9,
                    created_at=now - 2 * 86400,
                    last_accessed_at=now - 2 * 86400,
                ),
                embedding_blob=pack_embedding([0.0, 1.0]),
            ).id
            app.state.observe_incoming_sender("u2", "小红")
            app.state.people.update_impression(
                "u2",
                impression="特别能吃辣的川渝妹子，平时说话很爽快，经常约大家下班后一起去探店吃宵夜",
                familiarity="熟络",
            )

            # 普通 HEARTBEAT 受 180 字符硬预算裁剪，但语义 RAG 仍命中“搓一顿 -> 火锅”
            for i in range(1, 6):
                app.db.append_message(
                    Message(
                        chat_id="group:1001",
                        chat_type="group",
                        sender_id="u1",
                        sender_name="路人甲",
                        content=f"这是一段很长的闲聊刷屏测试文本用来验证字符预算截断效果第{i}条" * 2,
                        created_at=now - (7 - i) * 30,
                    ),
                    chat_name="饭搭子群",
                )
            app.db.append_message(
                Message(
                    chat_id="group:1001",
                    chat_type="group",
                    sender_id="u2",
                    sender_name="小红",
                    content="@Kat 今晚下班去搓一顿吗",
                    is_at_bot=True,
                    created_at=now - 5,
                ),
                chat_name="饭搭子群",
            )

            # 普通心跳只展示预算内的近期原文，且语义命中重庆火锅。
            await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, chat_id="group:1001")
            wake_hb = llm.call_history[0]["messages"][1]["content"]
            self.assertIn("今晚下班去搓一顿吗", wake_hb)
            self.assertNotIn("效果第1条", wake_hb)
            self.assertIn("重庆九宫格火锅", wake_hb)
            self.assertNotIn("旧笔记本主板", wake_hb)

            # 关键校验：预注入必须 touch=False，绝不能刷新 access_count 导致记忆永生
            row = app.db._conn.execute("SELECT access_count FROM memories WHERE id = ?", (hotpot_id,)).fetchone()
            self.assertEqual(int(row["access_count"]), 0)

            # 2) 高意向 AT_BOT：自动放宽至 8 条 / 900 字，并附带触发人增强印象（刚找你）
            await app.trigger_manual_wake(
                reason=WakeReason.AT_BOT,
                chat_id="group:1001",
                summary="小红 @ 了你",
                meta={"sender_id": "u2"},
            )
            wake_at = llm.call_history[1]["messages"][1]["content"]
            self.assertIn("最新 6 条", wake_at)
            self.assertIn("刚找你", wake_at)
            self.assertIn("经常约大家下班后一起去探店", wake_at)

            # 3) Embedding 超时自动降级为 FTS5，不阻塞唤醒
            cfg.memory.wake_rag_timeout_sec = 0.05
            slow_llm = _SemanticEmbedMockLLM(
                scripted_responses=[LLMResponse(tool_calls=[ToolCall("c3", "close_session", {})])],
                delay_sec=0.35,
            )
            app_slow = KatBotApp(cfg, transport=MockTransport(), llm=slow_llm, capabilities=[])
            try:
                t0 = time.monotonic()
                await app_slow.trigger_manual_wake(reason=WakeReason.HEARTBEAT, chat_id="group:1001")
                self.assertLess(time.monotonic() - t0, 0.30)
            finally:
                await app_slow.stop()
        finally:
            await app.stop()

    async def test_open_observation_requires_a_successful_carrying_request(self) -> None:
        for case, max_steps in (
            ("no-next-step", 1), ("failed-request", 3), ("filtered-request", 3), ("delivered", 3),
        ):
            with self.subTest(case=case):
                cfg = _make_v182_config(self._tmp_dir / case, self._repo_root)
                cfg.horizon.wake_preview_enabled = False
                cfg.horizon.open_chat_latest_count = 1
                cfg.memory.enable_background_consolidation = False
                cid = "group:121"
                app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
                try:
                    def incoming(text: str) -> Message:
                        return app.db.append_message(Message(
                            chat_id=cid, chat_type="group", sender_id="u1",
                            sender_name="甲", content=text,
                        ), chat_name="群一")

                    incoming("older, not displayed")
                    shown = incoming("only delivered excerpt")

                    begin = app.state.begin_session

                    def limited_budget(*args, **kwargs):
                        budget = begin(*args, **kwargs)
                        budget.max_steps = max_steps
                        return budget

                    async def respond(messages, **_kwargs):
                        results = [m["content"] for m in messages if m["role"] == "tool"]
                        if not results:
                            return LLMResponse(tool_calls=[
                                ToolCall("read", "read_chat", {"action": "open", "chat_id": cid})
                            ])
                        self.assertIn(shown.content, results[-1])
                        self.assertEqual(app.db.get_read_cursor(cid), 0)
                        visit.assert_not_called()
                        if case == "failed-request":
                            raise RuntimeError("request failed")
                        if case == "filtered-request":
                            return LLMResponse(finish_reason="content_filter")
                        incoming("not displayed: arrived after the excerpt")
                        return LLMResponse(tool_calls=[
                            ToolCall("send", "send_message", {
                                "chat_id": cid, "text": "confirmed own reply", "and_close": True,
                            })
                        ])

                    with (
                        patch.object(app.state, "begin_session", side_effect=limited_budget),
                        patch.object(app.llm, "chat_safe", side_effect=respond),
                        patch.object(app.bus, "emit_session_closed") as emit,
                        patch.object(app.state, "record_chat_visit", wraps=app.state.record_chat_visit) as visit,
                    ):
                        outcome = await app.session_runner.run(WakeSignal(reason=WakeReason.HEARTBEAT))
                    self.assertEqual(outcome.close_reason, {
                        "no-next-step": "max_steps_reached", "failed-request": "error",
                        "filtered-request": "error", "delivered": "model_closed",
                    }[case])
                    event = emit.call_args.args[0]
                    tail = [row["content"] for row in app.state.short_term.load_handoff().verbatim_tail]
                    if case == "delivered":
                        self.assertEqual(app.db.get_read_cursor(cid), shown.seq)
                        visit.assert_called_once_with(cid)
                        self.assertEqual(tail, [shown.content, "confirmed own reply"])
                        self.assertIn(shown.seq, [span.start_seq for span in event.observed_spans])
                    else:
                        self.assertEqual(app.db.get_read_cursor(cid), 0)
                        visit.assert_not_called()
                        self.assertEqual(event.observed_spans, [])
                        self.assertEqual(tail, [])
                finally:
                    await app.stop()

    async def test_2_per_chat_and_per_person_last_interaction_anchor_and_dedup(self) -> None:
        """验证每群/每人最近一次互动锚点：0 额外 LLM 更新、眼前消息自动去重、跨时段浮现、纯潜水不覆盖旧记录。"""
        cfg = _make_v182_config(self._tmp_dir / "t2", self._repo_root)
        cfg.memory.enable_background_consolidation = False
        cfg.memory.serendipity_count = 0
        cfg.memory.wake_rag_enabled = False

        llm = MockLLMClient(
            scripted_responses=[
                # Session 1: 真实互动回复小红并单步收尾
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "s1",
                            "send_message",
                            {
                                "chat_id": "group:2001",
                                "text": "那家火锅确实香，周末可以冲",
                                "and_close": True,
                                "short_term_memo": "和小红聊了周末去吃火锅",
                                "session_vibe": "good",
                            },
                        )
                    ]
                ),
                # Session 2: 几秒后再次唤醒（互动就在当前预览内 -> 不重复展示）
                LLMResponse(tool_calls=[ToolCall("s2", "close_session", {})]),
                # Session 3: 几小时后有新话题，纯潜水且留空 short_term_memo -> 展示旧锚点且不覆盖旧锚点/旧交接
                LLMResponse(tool_calls=[ToolCall("s3", "close_session", {})]),
            ]
        )
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            now = time.time()
            app.state.observe_incoming_sender("u2", "小红")
            app.db.append_message(
                Message(
                    chat_id="group:2001",
                    chat_type="group",
                    sender_id="u2",
                    sender_name="小红",
                    content="@Kat 周末一起去吃火锅呀",
                    is_at_bot=True,
                    created_at=now - 10,
                ),
                chat_name="老友群",
            )

            # Session 1：回复小红 -> 自动写入群与小红的 last_interaction
            await app.trigger_manual_wake(
                reason=WakeReason.AT_BOT,
                chat_id="group:2001",
                meta={"sender_id": "u2"},
            )
            chat_after = app.db.get_chat("group:2001")
            prof_after = app.db.get_user_profile("u2")
            self.assertIsNotNone(chat_after)
            self.assertIsNotNone(prof_after)
            self.assertIn("和小红聊了周末去吃火锅", chat_after.last_interaction_summary)
            self.assertIn("周末一起去吃火锅", prof_after.last_interaction_summary)

            # Session 2：立刻再醒（刚才互动仍在眼前预览窗口内）-> 自动去重不重复注入
            await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, chat_id="group:2001")
            wake2 = llm.call_history[1]["messages"][1]["content"]
            self.assertNotIn("上次在这聊过", wake2)
            self.assertNotIn("上次互动(", wake2)

            # 把上次互动时间拨回 3 小时前，再灌入新话题，触发 Session 3（纯潜水、留空 memo）
            old_ts = now - 3 * 3600
            app.db.update_chat_last_interaction("group:2001", "和小红聊了周末去吃火锅", old_ts)
            app.db.update_user_last_interaction("u2", "在老友群约好周末吃火锅", old_ts)
            app.db.append_message(
                Message(
                    chat_id="group:2001",
                    chat_type="group",
                    sender_id="u2",
                    sender_name="小红",
                    content="大家今天下班早不早",
                    created_at=now + 60,
                ),
                chat_name="老友群",
            )
            await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, chat_id="group:2001")
            wake3 = llm.call_history[2]["messages"][1]["content"]
            self.assertIn("上次在这聊过", wake3)
            self.assertIn("和小红聊了周末去吃火锅", wake3)
            self.assertIn("上次互动(", wake3)
            self.assertIn("约好周末吃火锅", wake3)

            # 纯潜水留空 short_term_memo：绝不覆盖之前的群/人互动锚点，也保留上一轮有意义的交接备忘
            self.assertEqual(app.db.get_chat("group:2001").last_interaction_summary, "和小红聊了周末去吃火锅")
            self.assertEqual(app.db.get_user_profile("u2").last_interaction_summary, "在老友群约好周末吃火锅")
            self.assertEqual(app.state.short_term.load_handoff().short_term_memo, "和小红聊了周末去吃火锅")
        finally:
            await app.stop()

    async def test_3_close_session_one_step_react_emoji_and_poke_without_replying(self) -> None:
        """验证 close_session(react=...) 1 步只贴表情或回戳不说话，且刷新最近互动锚点。"""
        cfg = _make_v182_config(self._tmp_dir / "t3", self._repo_root)
        cfg.memory.enable_background_consolidation = False
        cfg.memory.wake_rag_enabled = False

        llm = MockLLMClient(
            scripted_responses=[
                # 唤醒 1：只贴“赞”表情不发文字，1 步退场
                LLMResponse(tool_calls=[ToolCall("r1", "close_session", {"react": "赞", "session_vibe": "good"})]),
                # 唤醒 2：只回戳阿强不发文字，1 步退场
                LLMResponse(tool_calls=[ToolCall("r2", "close_session", {"react": "poke:阿强"})]),
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            app.state.observe_incoming_sender("u5", "阿强")
            app.state.observe_incoming_sender("u6", "小白")
            app.db.append_message(
                Message(
                    chat_id="group:3001",
                    chat_type="group",
                    sender_id="u5",
                    sender_name="阿强",
                    platform_msg_id="p_101",
                    content="刚抽到限定角色了！",
                ),
                chat_name="摸鱼群",
            )
            app.db.append_message(
                Message(
                    chat_id="group:3001",
                    chat_type="group",
                    sender_id="u6",
                    sender_name="小白",
                    platform_msg_id="p_102",
                    content="吸一口欧气",
                ),
                chat_name="摸鱼群",
            )

            out1 = await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, chat_id="group:3001")
            self.assertEqual(out1.steps, 1)
            self.assertEqual(out1.messages_sent, 0)
            self.assertEqual(len(transport.reactions), 1)
            self.assertEqual(transport.reactions[0]["platform_msg_id"], "p_102")
            self.assertEqual(transport.reactions[0]["emoji_id"], "128077")
            self.assertIn("贴了个表情", app.db.get_chat("group:3001").last_interaction_summary)
            self.assertIn("贴了个表情", app.db.get_user_profile("u6").last_interaction_summary)

            out2 = await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, chat_id="group:3001")
            self.assertEqual(out2.steps, 1)
            self.assertEqual(out2.messages_sent, 0)
            self.assertEqual(len(transport.pokes), 1)
            self.assertEqual(transport.pokes[0]["target_user_id"], "u5")
            self.assertIn("戳了一下 阿强", app.db.get_user_profile("u5").last_interaction_summary)
        finally:
            await app.stop()

    async def test_4_resting_min_unread_gate_and_age_timeout_fallback(self) -> None:
        """验证休息期 rest_min_unread=2 过滤单条碎句空转，但超时兜底/2条未读/@Bot 均正常放行。"""
        cfg = _make_v182_config(self._tmp_dir / "t4", self._repo_root)
        cfg.rhythm.rest_min_unread = 2
        cfg.rhythm.rest_max_unread_age_sec = 900.0
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            now = time.time()
            # 1 条新鲜普通消息 -> 被 rest_min_unread=2 拦截（0-Token 防碎句空转）
            app.db.append_message(
                Message(chat_id="group:4001", chat_type="group", sender_id="u1", sender_name="路人", content="？", created_at=now - 30),
                chat_name="日常群",
            )
            ok1, reason1, _ = app.state.should_wake_for_heartbeat(app.db.get_unread_summaries(), now=now)
            self.assertFalse(ok1)
            self.assertIn("rest_min_unread", reason1)

            # 同一条消息晾满 16 分钟 (>= 900s) -> 超时兜底放行，绝不漏话
            ok_age, _, _ = app.state.should_wake_for_heartbeat(app.db.get_unread_summaries(), now=now + 960)
            self.assertTrue(ok_age)

            # 再来第 2 条消息（刚发）-> 立刻放行
            app.db.append_message(
                Message(chat_id="group:4001", chat_type="group", sender_id="u2", sender_name="路人2", content="在聊啥呢", created_at=now - 5),
                chat_name="日常群",
            )
            ok2, _, _ = app.state.should_wake_for_heartbeat(app.db.get_unread_summaries(), now=now)
            self.assertTrue(ok2)

            # 单条 @Bot 消息不受 rest_min_unread 限制，立即放行
            app.db.advance_read_cursor("group:4001", app.db.get_latest_seq("group:4001"))
            app.db.append_message(
                Message(chat_id="group:4001", chat_type="group", sender_id="u2", sender_name="路人2", content="@Kat 在吗", is_at_bot=True, created_at=now),
                chat_name="日常群",
            )
            ok_at, reason_at, _ = app.state.should_wake_for_heartbeat(app.db.get_unread_summaries(), now=now)
            self.assertTrue(ok_at)
            self.assertEqual(reason_at, "has_at")
        finally:
            await app.stop()

    async def test_5_v182_schema_prompt_budgets_and_config_pack_roundtrip(self) -> None:
        """验证 v1.8.2 版本号、Schema/Prompt 预算、close_session 可选备忘与配置包字段往返。"""
        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (0, 8, 2))
        cfg = _make_v182_config(self._tmp_dir / "t5", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            schemas = app.broker.get_openai_tools(ToolExecutionContext(session_id="s_v182"))
            self.assertLess(len(json.dumps(schemas, ensure_ascii=False)), 12000)
            self.assertLess(len(app.context_builder.build_system_prompt()), 2200)

            close_spec = next(t["function"] for t in schemas if t["function"]["name"] == "close_session")
            self.assertNotIn("required", close_spec["parameters"])
            self.assertIn("react", close_spec["parameters"]["properties"])

            # 配置包序列化/反序列化往返校验全部 v1.8.2 新字段
            cfg.rhythm.rest_min_unread = 3
            cfg.rhythm.rest_max_unread_age_sec = 1200.0
            cfg.horizon.wake_preview_max_chars = 500
            cfg.horizon.wake_preview_active_messages = 12
            cfg.horizon.wake_preview_active_max_chars = 1000
            cfg.memory.wake_rag_enabled = False
            cfg.memory.wake_rag_min_vec_sim = 0.58
            snap = snapshot_config_dict(cfg)
            cfg2 = _make_v182_config(self._tmp_dir / "t5_copy", self._repo_root)
            apply_sanitized_payload_to_config(cfg2, snap)
            self.assertEqual(cfg2.rhythm.rest_min_unread, 3)
            self.assertEqual(cfg2.rhythm.rest_max_unread_age_sec, 1200.0)
            self.assertEqual(cfg2.horizon.wake_preview_max_chars, 500)
            self.assertEqual(cfg2.horizon.wake_preview_active_messages, 12)
            self.assertEqual(cfg2.horizon.wake_preview_active_max_chars, 1000)
            self.assertIs(cfg2.memory.wake_rag_enabled, False)
            self.assertAlmostEqual(cfg2.memory.wake_rag_min_vec_sim, 0.58, places=3)
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
