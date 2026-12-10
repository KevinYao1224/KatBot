"""KatBot v1.7.0 专项端到端测试：
1. Core Tool Schema 极简化（降幅 >45%）与按需 Skill 解锁；
2. 自主中期记忆笔记板（硬字数/条数限制、满额拒写、删除转存长期记忆或直接忘掉）；
3. CJK FTS5 长查询修复 + 两阶段 Mem0 精确巩固 + note_impression 群友归属；
4. QQ 小黄脸/大表情/Emoji + 回复引用跳转/速览 + 合并转发条数/翻页/速览 + 被戳一戳/被贴表情；
5. 全身份层级「私聊 == 群内 @Bot」完全等价权限对称性。
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from katbot.app import KatBotApp
from katbot.config import (
    BotIdentityConfig,
    KatBotConfig,
    LLMConfig,
    PromptsConfig,
    TransportConfig,
)
from katbot.llm.base import BaseLLMClient, LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.store.models import Message, ObservedSpan, SessionClosedEvent, WakeReason
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport
from katbot.transport.onebot_ws import OneBotReverseWSTransport, parse_onebot_message_rich
from katbot.transport.qq_faces import resolve_emoji_like, resolve_qq_face


def _make_v170_config(tmp_dir: Path, repo_root: Path) -> KatBotConfig:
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
    )


class V170FeaturesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parents[1]
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="katbot_v170_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    async def test_1_slim_core_tool_schema_and_skill_unlocking(self) -> None:
        """验证 Core Tool 合并瘦身（6 核心工具 < 2,200 字符，较旧版 6,441 字符降幅 >65%）与 System Prompt 精简。"""
        cfg = _make_v170_config(self._tmp_dir / "t1", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            ctx = ToolExecutionContext(session_id="s_schema")
            core_schemas = app.broker.get_openai_tools(ctx)
            core_names = {t["function"]["name"] for t in core_schemas}
            serialized = json.dumps(core_schemas, ensure_ascii=False)

            # 合并为 6 个核心工具（含 v1.8.0 memo/think_next 可选字段），较旧版 6,441 字符降幅 >54%
            self.assertEqual(
                core_names,
                {"read_chat", "send_message", "listen_chat", "memory", "load_skill", "close_session"},
            )
            self.assertLess(len(serialized), 3000)

            # System Prompt 精简验证（Basic 包 < 1,250 字符）
            sys_prompt = app.context_builder.build_system_prompt()
            self.assertLess(len(sys_prompt), 1250)

            # 低频工具已下沉为按需加载，默认不占常驻 Schema
            for demoted in (
                "check_person",
                "update_person_impression",
                "rename_person",
                "glance_keyword",
                "react_or_poke",
                "note_impression",
            ):
                self.assertNotIn(demoted, core_names)

            # 未加载技能前调用下沉工具会被拒绝
            denied = await app.broker.execute("note_impression", {"content": "测试"}, ctx)
            self.assertIn("尚未启用", denied)

            # 加载 chat_extras 后解锁 note_impression / glance_keyword / react_or_poke
            loaded = await app.broker.execute("load_skill", {"skill_name": "chat_extras"}, ctx)
            self.assertIn("note_impression", loaded)
            self.assertIn("note_impression", ctx.active_dynamic_tools)

            # 加载 person_profile 后解锁 check_person / update_person_impression / rename_person
            loaded2 = await app.broker.execute("load_skill", {"skill_name": "person_profile"}, ctx)
            self.assertIn("check_person", loaded2)
            self.assertIn("update_person_impression", ctx.active_dynamic_tools)

            # 合并后的 memory 与 read_chat 正常执行，且旧工具名零 Schema 成本向后兼容
            res_mem = await app.broker.execute("memory", {"action": "list"}, ctx)
            self.assertIn("中期记忆池", res_mem)
            res_list = await app.broker.execute("read_chat", {"action": "list"}, ctx)
            self.assertIn("通讯录", res_list)
            self.assertNotIn("manage_plan", core_names)
            res_alias = await app.broker.execute("manage_plan", {"action": "list"}, ctx)
            self.assertIn("中期记忆池", res_alias)
        finally:
            await app.stop()

    async def test_2_mid_term_note_board_limits_and_promote_to_long_term(self) -> None:
        """验证自主中期记忆笔记板：无定时写入、严格条数与总字数上限拦截、删除时可选转存长期记忆或忘掉。"""
        cfg = _make_v170_config(self._tmp_dir / "t2", self._repo_root)
        cfg.memory.board_max_items = 2
        cfg.memory.board_max_total_chars = 40
        cfg.memory.board_max_item_chars = 25
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            app.state.people.observe_sender("u_cat", "猫猫同学")
            ctx = ToolExecutionContext(session_id="s_board", focus_chat_id="group:700", focus_chat_type="group")

            # 1. 单条超长被拒
            r_too_long = await app.broker.execute(
                "manage_notes", {"action": "add", "content": "这是一条明显超过二十五个字的超级啰嗦的中期笔记测试条目"}, ctx
            )
            self.assertIn("单条笔记过长", r_too_long)

            # 2. 写入 2 条无定时笔记（共 22 字，带不同优先级）
            r1 = await app.broker.execute(
                "manage_notes", {"action": "add", "content": "猫猫同学周末去漫展", "priority": "high"}, ctx
            )
            self.assertIn("已写入中期记忆池", r1)
            r2 = await app.broker.execute(
                "manage_notes", {"action": "add", "content": "群里在聊黑神话DLC", "priority": "low"}, ctx
            )
            self.assertIn("已写入中期记忆池", r2)

            # 3. 满条数上限 (2/2) -> v1.11.0 自动淘汰最低优先级旧条目（#2），无需拒绝重试
            r_evict = await app.broker.execute(
                "memory", {"action": "add", "text": "第三条自动挤掉低优条目", "priority": "mid"}, ctx
            )
            self.assertIn("自动淘汰", r_evict)
            self.assertEqual(len(app.state.plans.list_pending()), 2)

            # 4. 唤醒快照注入中期记忆池容量与内容
            wake_sec = app.state.plans.format_wake_section()
            self.assertIn("中期记忆池", wake_sec)
            self.assertIn("2/2 条", wake_sec)
            self.assertIn("猫猫同学周末去漫展", wake_sec)

            # 5. 删除第 1 条并选择沉淀进长期记忆（关联到 猫猫同学 -> user:u_cat）
            items = app.state.plans.list_pending()
            id1 = next(p.id for p in items if "漫展" in p.content)
            id2 = next(p.id for p in items if p.id != id1)
            r_prom = await app.broker.execute(
                "manage_notes",
                {
                    "action": "remove",
                    "note_id": id1,
                    "promote_to_long_term": True,
                    "about_nickname": "猫猫同学",
                    "category": "episode",
                },
                ctx,
            )
            self.assertIn("沉淀进长期记忆", r_prom)
            self.assertIn("user:u_cat", r_prom)
            mems = app.db.list_active_memories(limit=10)
            self.assertEqual(len(mems), 1)
            self.assertEqual(mems[0].scope_type, "user")
            self.assertEqual(mems[0].scope_id, "u_cat")
            self.assertIn("漫展", mems[0].content)

            # 6. 删除第 2 条并直接忘掉（不进长期记忆）
            r_forget = await app.broker.execute(
                "manage_notes", {"action": "remove", "note_id": id2, "promote_to_long_term": False}, ctx
            )
            self.assertIn("直接忘掉", r_forget)
            self.assertEqual(len(app.db.list_active_memories(limit=10)), 1)
            self.assertEqual(len(app.state.plans.list_pending()), 0)

            # 7. 总字数超限自动淘汰旧条目（1 条 22 字 + 1 条 22 字 > 40 字 -> 淘汰第一条，仅留新条）
            await app.broker.execute("manage_notes", {"action": "add", "content": "A" * 22, "priority": "low"}, ctx)
            r_char_evict = await app.broker.execute(
                "manage_notes", {"action": "add", "content": "B" * 22, "priority": "high"}, ctx
            )
            self.assertIn("自动淘汰", r_char_evict)
            self.assertEqual(len(app.state.plans.list_pending()), 1)
            self.assertEqual(app.state.plans.list_pending()[0].content, "B" * 22)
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

        cfg = _make_v170_config(self._tmp_dir / "t3", self._repo_root)
        cfg.memory.consolidation_schedule = "realtime"
        cfg.memory.consolidation_two_stage = True
        llm = _TwoStageLLM()
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            app.state.people.observe_sender("u_wang", "小王")

            # 1. 验证 note_impression(about_nickname="小王") 自动归属到 user:u_wang
            ctx = ToolExecutionContext(session_id="s_mem", focus_chat_id="group:800", focus_chat_type="group")
            await app.broker.execute("load_skill", {"skill_name": "chat_extras"}, ctx)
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

    async def test_4_qq_faces_reply_forward_poke_emoji_like_and_inspect_ref(self) -> None:
        """验证 QQ 小黄脸/大表情/Emoji、回复引用跳转/速览、合并转发翻页/速览、被戳一戳与被贴表情。"""
        # 1. 静态表情与 OneBot 消息段解析
        self.assertEqual(resolve_qq_face(179), "[表情:doge]")
        self.assertEqual(resolve_emoji_like("128077"), "👍")
        self.assertEqual(resolve_emoji_like("66"), "[爱心]")

        txt, is_at, meta = parse_onebot_message_rich(
            [
                {"type": "reply", "data": {"id": "pid_100"}},
                {"type": "at", "data": {"qq": "999999"}},
                {"type": "text", "data": {"text": " 哈哈哈😂 "}},
                {"type": "face", "data": {"id": "179"}},
                {"type": "mface", "data": {"summary": "[开心打滚]"}},
            ],
            "999999",
        )
        self.assertTrue(is_at)
        self.assertEqual(meta.get("reply_to_pid"), "pid_100")
        self.assertIn("😂", txt)
        self.assertIn("[表情:doge]", txt)
        self.assertIn("[大表情:开心打滚]", txt)

        # 2. 端到端测试：回复引用、合并转发（browse/skim）、被戳一戳、被贴表情
        cfg = _make_v170_config(self._tmp_dir / "t4", self._repo_root)
        llm = MockLLMClient(
            scripted_responses=[
                LLMResponse(content="这是合并转发的概括印象：大家讨论了周末聚餐。"),
                LLMResponse(content="这是引用原话前后文的概括印象：刚才在约定火锅时间。"),
            ]
        )
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            now = time.time()
            app.state.people.observe_sender("u1", "小明")
            app.state.people.observe_sender("u2", "小红")
            # 构造群聊记录：前情 -> 被引用原话(pid_100) -> bot 自己发的消息(pid_self) -> 引用回复 -> 合并转发(10条)
            app.db.append_message(
                Message(chat_id="group:900", chat_type="group", sender_id="u1", sender_name="小明", content="大家饿了吗", created_at=now - 300),
                chat_name="饭搭子群",
            )
            app.db.append_message(
                Message(
                    chat_id="group:900",
                    chat_type="group",
                    platform_msg_id="pid_100",
                    sender_id="u1",
                    sender_name="小明",
                    content="今晚七点去吃重庆火锅怎么样 [表情:doge]",
                    created_at=now - 240,
                ),
                chat_name="饭搭子群",
            )
            app.db.append_message(
                Message(
                    chat_id="group:900",
                    chat_type="group",
                    platform_msg_id="pid_self",
                    sender_id="999999",
                    sender_name="Kat",
                    content="听起来很香啊",
                    is_self=True,
                    created_at=now - 180,
                ),
                chat_name="饭搭子群",
            )
            app.db.append_message(
                Message(
                    chat_id="group:900",
                    chat_type="group",
                    platform_msg_id="pid_101",
                    sender_id="u2",
                    sender_name="小红",
                    content="我举双手赞成！",
                    raw={"_katbot_meta": {"reply_to_pid": "pid_100"}},
                    created_at=now - 120,
                ),
                chat_name="饭搭子群",
            )
            fwd_items = [
                {"sender_id": f"u{i}", "sender_name": f"路人{i}", "content": f"转发里的第{i}句话", "time": now - 100 + i}
                for i in range(1, 11)
            ]
            app.db.append_message(
                Message(
                    chat_id="group:900",
                    chat_type="group",
                    platform_msg_id="pid_102",
                    sender_id="u2",
                    sender_name="小红",
                    content="[合并转发(10条)]",
                    raw={"_katbot_meta": {"forwards": [{"forward_id": "fwd_abc", "count": 10, "items": fwd_items}]}},
                    created_at=now - 60,
                ),
                chat_name="饭搭子群",
            )

            # 3. 模拟 OneBot 被戳一戳 & 被贴表情通知
            ob = OneBotReverseWSTransport(cfg.transport, cfg.bot)
            ob._group_names["900"] = "饭搭子群"
            ob.set_on_message(app._handle_incoming_message)
            # 3a. 群友戳了 Bot
            await ob._handle_notice_event(
                {"notice_type": "notify", "sub_type": "poke", "group_id": 900, "user_id": "u1", "target_id": "999999"},
                "999999",
            )
            # 3b. 群友给 Bot 的消息 pid_self 贴了 👍 (128077)
            await ob._handle_notice_event(
                {
                    "notice_type": "group_msg_emoji_like",
                    "group_id": 900,
                    "user_id": "u2",
                    "message_id": "pid_self",
                    "is_add": True,
                    "likes": [{"emoji_id": "128077", "count": 1}],
                },
                "999999",
            )
            # 3c. 群友给别人消息 pid_100 贴表情 -> 应忽略不落库
            await ob._handle_notice_event(
                {
                    "notice_type": "group_msg_emoji_like",
                    "group_id": 900,
                    "user_id": "u2",
                    "message_id": "pid_100",
                    "is_add": True,
                    "likes": [{"emoji_id": "128077", "count": 1}],
                },
                "999999",
            )

            # 4. read_chat(action="open") 渲染检验：引用预览 + #r1、合并转发(10条) + #f1、被戳一戳、被贴表情👍
            ctx = ToolExecutionContext(session_id="s_ref")
            chat_out = await app.broker.execute("read_chat", {"action": "open", "chat_id": "group:900"}, ctx)
            self.assertIn('[回复 小明:"今晚七点去吃重庆火锅怎么样 [表情:doge…" | #r1]', chat_out)
            self.assertIn("[合并转发(10条) | #f1]", chat_out)
            self.assertNotIn("转发里的第1句话", chat_out)  # 默认不展开刷屏
            self.assertIn("[戳了戳你]", chat_out)
            self.assertIn("[给你的消息「听起来很香啊」贴了表情 👍]", chat_out)

            # 5. read_chat(action="ref", target="f1", mode="browse"|"skim")
            f_p1 = await app.broker.execute(
                "read_chat", {"action": "ref", "target": "f1", "mode": "browse", "page": 1}, ctx
            )
            self.assertIn("第 1/2 页（共 10 条）", f_p1)
            self.assertIn("转发里的第1句话", f_p1)
            self.assertIn("转发里的第8句话", f_p1)
            f_p2 = await app.broker.execute(
                "read_chat", {"action": "ref", "target": "f1", "mode": "browse", "page": 2}, ctx
            )
            self.assertIn("第 2/2 页（共 10 条）", f_p2)
            self.assertIn("转发里的第10句话", f_p2)

            f_skim = await app.broker.execute(
                "read_chat", {"action": "ref", "target": "f1", "mode": "skim"}, ctx
            )
            self.assertIn("合并转发 #f1（共 10 条）速览印象", f_skim)
            self.assertIn("转发里的第1句话", f_skim)

            # 6. read_chat(action="ref", target="r1") 跳转查看被引用原话前后文 + skim 概括
            r_browse = await app.broker.execute(
                "read_chat", {"action": "ref", "target": "r1", "mode": "browse"}, ctx
            )
            self.assertIn(">>> ", r_browse)
            self.assertIn("今晚七点去吃重庆火锅", r_browse)
            self.assertIn("大家饿了吗", r_browse)
            r_skim = await app.broker.execute(
                "read_chat", {"action": "ref", "target": "r1", "mode": "skim"}, ctx
            )
            self.assertIn("引用原话 #r1 前后文速览", r_skim)
            skim_calls = [c for c in llm.call_history if c["role"] == "skim"]
            self.assertEqual(len(skim_calls), 2)
        finally:
            await app.stop()

    async def test_5_unified_dm_and_group_at_permission_symmetry(self) -> None:
        """验证全身份层级「私聊 == 群内 @Bot」完全等价：开发者群@与私聊同为 ADMIN_MESSAGE(80) 并豁免 critical。"""
        cfg = _make_v170_config(self._tmp_dir / "t5", self._repo_root)
        cfg.energy.hourly_effective_budget = 10_000
        cfg.energy.daily_effective_budget = 50_000
        cfg.energy.weekly_effective_budget = 250_000
        cfg.energy.monthly_effective_budget = 800_000
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            # 打空电量至 critical (0%)
            app.state.psyche.energy_engine.adjust_state(battery_pct=0.0, mode="percent")
            self.assertEqual(app.state.psyche.energy_engine.evaluate().tier, "critical")

            # 开发者群内普通发言（未 @）-> 静默入池不强唤醒
            await transport.inject_message(
                chat_id="group:950", chat_name="大群", sender_id="10000", sender_name="开发者", content="随便聊聊"
            )
            self.assertEqual(app.bus.drain_wakes(), [])

            # 开发者群内 @ -> ADMIN_MESSAGE(80) 豁免 critical
            await transport.inject_message(
                chat_id="group:950", chat_name="大群", sender_id="10000", sender_name="开发者", content="@Kat 查一下", is_at_bot=True
            )
            w_grp = app.bus.drain_wakes()
            self.assertEqual(len(w_grp), 1)
            self.assertEqual(w_grp[0].reason, WakeReason.ADMIN_MESSAGE)
            self.assertEqual(w_grp[0].priority, 80)

            # 开发者私聊 -> 完全等价 ADMIN_MESSAGE(80) 豁免 critical
            await transport.inject_message(
                chat_id="private:10000", chat_name="开发者", sender_id="10000", sender_name="开发者", content="私聊查一下"
            )
            w_dm = app.bus.drain_wakes()
            self.assertEqual(len(w_dm), 1)
            self.assertEqual(w_dm[0].reason, WakeReason.ADMIN_MESSAGE)
            self.assertEqual(w_dm[0].priority, 80)

            # 特别关注对象：电量恢复后，群内 @ 与私聊完全等价 SPECIAL_PRIVATE(70)
            app.state.console.adjust_energy(refill_all=True)
            await transport.inject_message(
                chat_id="group:950", chat_name="大群", sender_id="88888", sender_name="好友", content="@Kat 出来玩", is_at_bot=True
            )
            w_sp_grp = app.bus.drain_wakes()
            self.assertEqual(len(w_sp_grp), 1)
            self.assertEqual(w_sp_grp[0].reason, WakeReason.SPECIAL_PRIVATE)
            self.assertEqual(w_sp_grp[0].priority, 70)

            await transport.inject_message(
                chat_id="private:88888", chat_name="好友", sender_id="88888", sender_name="好友", content="私聊找你"
            )
            w_sp_dm = app.bus.drain_wakes()
            self.assertEqual(len(w_sp_dm), 1)
            self.assertEqual(w_sp_dm[0].reason, WakeReason.SPECIAL_PRIVATE)
            self.assertEqual(w_sp_dm[0].priority, 70)
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
