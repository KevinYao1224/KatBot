"""KatBot v1.11.0 核心特性端到端异步测试：
1. 优先级衰减中期记忆池（8条上限、三档半衰期衰减、满额自动淘汰最低优先级、定时提醒保护、boost 续火、replace/去重、双条件自动晋升长期记忆）；
2. close_session 与 send_message(..., and_close=True) 0 额外步数内联 notes 参数维护中期记忆池；
3. 人物标签锚定底层 user_id（多人物标签、改名自动同步、0-Embedding 醒来在场人物直查、与中期池去重、check_person 联合展示）；
4. QQ 个人昵称优先 + 撞名初识群简称/私聊标注（含 first_seen_chat 持久化与状态包往返）；
5. 后台巩固增量融合 user_profiles.impression（传入旧画像防止盲目覆写）+ 多人物标签解析；
6. WebUI 手动删除 RAG 条目（POST /api/memories/delete 作废/硬删同步清理 FTS5 与标签）与一键清空全部人物记忆及档案（POST /api/memories/purge_person）；
7. v1.11.0 版本号、Core Schema / Basic System Prompt 预算与配置包往返。
"""

from __future__ import annotations

import json
import shutil
import time
import unittest
from pathlib import Path
from typing import Any

import httpx

from katbot.app import KatBotApp
from katbot.config import KatBotConfig
from katbot.config_packs import ConfigPackManager
from katbot.llm.base import BaseLLMClient, LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.state.cli import export_state_bundle_dict, import_state_bundle_dict
from katbot.store.models import Message, ObservedSpan, SessionClosedEvent, WakeReason, WakeSignal
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport
from katbot.webui.server import WebUIServer


def _make_v1110_config(data_dir: Path, repo_root: Path) -> KatBotConfig:
    cfg = KatBotConfig()
    cfg.data_dir = data_dir
    cfg.prompts.base_dir = repo_root / "prompts"
    cfg.skills_dir = repo_root / "skills"
    cfg.configs_dir = data_dir / "configs"
    cfg.bot.self_id = "99999"
    cfg.bot.name = "Kat"
    cfg.bot.admin_ids = ["10000"]
    cfg.bot.admin_labels = {"10000": "开发者"}
    cfg.transport.send_interval_min_sec = 0.0
    cfg.transport.send_interval_max_sec = 0.0
    cfg.memory.enable_background_consolidation = False
    cfg.memory.serendipity_count = 0
    return cfg


class V1110FeaturesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parent.parent
        self._tmp_dir = self._repo_root / "tests" / "_tmp_v1110"
        if self._tmp_dir.exists():
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
        self._tmp_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self._tmp_dir.exists():
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    async def test_1_priority_decay_pool_auto_evict_boost_and_dual_promotion(self) -> None:
        """验证 8 条优先级衰减池：快速衰减、定时提醒保护、自动淘汰最低有效优先级、boost 续火与双条件自动晋升长期记忆。"""
        cfg = _make_v1110_config(self._tmp_dir / "t1", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            self.assertEqual(cfg.memory.board_max_items, 8)
            self.assertEqual(cfg.memory.wake_rag_top_k, 2)

            now = time.time()
            app.state.people.observe_sender("u1", "阿杰", raw_nickname="阿杰", chat_id="group:1", chat_name="游戏群")

            # 1. 写入 8 条填满中期记忆池：其中 #1 为 30 小时前的 low（有效优先级最低），#2 为未到点提醒（受 +0.35 保护）
            n1 = app.state.plans.add(
                "很早之前的碎念",
                priority="low",
                created_at=now - 30 * 3600,
                last_boosted_at=now - 30 * 3600,
            )
            n2 = app.state.plans.add(
                "明晚提醒群里开黑",
                priority="low",
                due_at=now + 3600,
                created_at=now - 36 * 3600,
                last_boosted_at=now - 36 * 3600,
            )
            for i in range(6):
                app.state.plans.add(
                    f"常规话题条目{i}",
                    priority="mid",
                    created_at=now - 2 * 3600,
                    last_boosted_at=now - 2 * 3600,
                )

            self.assertLess(
                app.state.plans.compute_effective_priority(n1, now),
                0.20,
            )
            self.assertGreater(
                app.state.plans.compute_eviction_score(n2, now),
                app.state.plans.compute_eviction_score(n1, now),
            )

            # 2. 满额写入第 9 条 -> 自动淘汰有效优先级最低的 n1（保留定时提醒 n2）
            ok, msg, added = app.state.plans.add_note(
                "阿杰打算周六通宵打黑神话DLC",
                priority="high",
                people=["阿杰"],
                chat_id="group:1",
                now=now,
            )
            self.assertTrue(ok)
            self.assertIsNotNone(added)
            self.assertIn("自动淘汰", msg)
            pending_ids = {p.id for p in app.state.plans.list_pending()}
            self.assertEqual(len(pending_ids), 8)
            self.assertNotIn(n1.id, pending_ids)
            self.assertIn(n2.id, pending_ids)
            self.assertEqual(app.db.get_plan(n1.id).status, "evicted")

            # 3. 相似度 >= 0.75 自动原地合并续火而非重复占坑
            ok_dup, msg_dup, merged = app.state.plans.add_note(
                "阿杰打算周六通宵打黑神话DLC！",
                priority="high",
                people=["阿杰"],
                now=now + 60,
            )
            self.assertTrue(ok_dup)
            self.assertEqual(merged.id, added.id)
            self.assertEqual(merged.boost_count, 1)
            self.assertIn("合并续火", msg_dup)

            # 4. boost 续火重置衰减计时并温和升档
            boosted = app.state.plans.boost_note(merged.id, now=now + 13 * 3600)
            self.assertEqual(boosted.boost_count, 2)
            # 满足高频续火条件（boost_count >= 2 且驻留 >= 12h）-> 自动晋升长期记忆并保留人物标签
            promoted_cnt = await app.state.promote_due_midterm_items(now=now + 13 * 3600)
            self.assertGreaterEqual(promoted_cnt, 1)
            self.assertTrue(app.db.get_plan(merged.id).promoted_to_ltm)

            ltm_for_u1 = app.db.list_memories_by_person("u1")
            self.assertEqual(len(ltm_for_u1), 1)
            self.assertIn("黑神话", ltm_for_u1[0].content)
            self.assertIn("u1", ltm_for_u1[0].person_ids)

            # 5. 重复晋升检查：已标记 promoted_to_ltm 不重复写入
            promoted_again = await app.state.promote_due_midterm_items(now=now + 40 * 3600)
            self.assertEqual(promoted_again, 0)
        finally:
            await app.stop()

    async def test_2_close_session_and_send_message_inline_notes_zero_extra_steps(self) -> None:
        """验证 close_session(notes=...) 与 send_message(..., and_close=True, notes=...) 0 额外步数更新中期记忆池。"""
        cfg = _make_v1110_config(self._tmp_dir / "t2", self._repo_root)
        llm = MockLLMClient(
            scripted_responses=[
                # Session 1: 1 步 send_message(and_close=True, notes=...) 回复并写入中期记忆池
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "s1",
                            "send_message",
                            {
                                "chat_id": "group:200",
                                "text": "周末我也来围观",
                                "and_close": True,
                                "session_vibe": "good",
                                "notes": {
                                    "add": [
                                        {
                                            "text": "阿杰和小美约周日一起烤肉",
                                            "priority": "high",
                                            "people": ["阿杰", "小美"],
                                        }
                                    ]
                                },
                            },
                        )
                    ]
                ),
                # Session 2: 1 步 close_session(notes={boost:[1]}) 纯潜水顺手续火
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "c2",
                            "close_session",
                            {
                                "notes": {
                                    "boost": [1],
                                    "add": [{"text": "群里新出的奶茶梗", "priority": "low"}],
                                }
                            },
                        )
                    ]
                ),
            ]
        )
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            await transport.inject_message(
                chat_id="group:200",
                chat_name="日常群",
                sender_id="u_ajie",
                sender_name="阿杰",
                content="周日和小美去烤肉",
                raw={"sender": {"card": "工位A-杰", "nickname": "阿杰"}},
            )
            await transport.inject_message(
                chat_id="group:200",
                chat_name="日常群",
                sender_id="u_xiaomei",
                sender_name="小美",
                content="记得带冰可乐",
                raw={"sender": {"card": "小美", "nickname": "小美"}},
            )

            out1 = await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.AT_BOT, priority=50, chat_id="group:200")
            )
            self.assertEqual(out1.steps, 1)
            self.assertEqual(out1.messages_sent, 1)

            pend = app.state.plans.list_pending()
            self.assertEqual(len(pend), 1)
            self.assertEqual(pend[0].person_ids, ["u_ajie", "u_xiaomei"])

            # Session 2 醒来快照应自动展示中期记忆池（含 @阿杰 @小美 标签与热度）
            out2 = await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.HEARTBEAT, priority=10, chat_id="group:200")
            )
            self.assertEqual(out2.steps, 1)
            s2_wake = llm.call_history[-1]["messages"][1]["content"]
            self.assertIn("中期记忆池", s2_wake)
            self.assertIn("@阿杰", s2_wake)
            self.assertIn("@小美", s2_wake)

            # Session 2 close_session(notes=...) 完成了 boost + add
            p1 = app.db.get_plan(pend[0].id)
            self.assertEqual(p1.boost_count, 1)
            self.assertEqual(len(app.state.plans.list_pending()), 2)
        finally:
            await app.stop()

    async def test_3_nickname_first_group_disambiguation_and_rename_safe_person_tags(self) -> None:
        """验证 QQ 昵称优先、重名附初识群简称/私聊标注、多人物标签改名零滞后同步、以及 0-Embedding 醒来人物直查。"""
        cfg = _make_v1110_config(self._tmp_dir / "t3", self._repo_root)
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            # 1. 第一个阿杰：群名片是 "技术部-杰"，QQ 昵称是 "阿杰" -> 取 QQ 昵称 "阿杰"
            await transport.inject_message(
                chat_id="group:301",
                chat_name="游戏俱乐部群",
                sender_id="5001",
                sender_name="技术部-杰",
                content="晚上打本吗",
                raw={"sender": {"card": "技术部-杰", "nickname": "阿杰"}},
            )
            # 2. 第二个阿杰：来自另一群 "开源技术交流群" -> 重名标初识群简称 "阿杰(开源技术)"
            await transport.inject_message(
                chat_id="group:302",
                chat_name="开源技术交流群",
                sender_id="5002",
                sender_name="摸鱼王",
                content="Python 3.14 发布了",
                raw={"sender": {"card": "摸鱼王", "nickname": "阿杰"}},
            )
            # 3. 第三个阿杰：首次出现在私聊 -> "阿杰(私聊)"
            await transport.inject_message(
                chat_id="private:5003",
                chat_name="阿杰",
                sender_id="5003",
                sender_name="阿杰",
                content="私聊问个事",
                raw={"sender": {"card": "", "nickname": "阿杰"}},
            )

            p1 = app.db.get_user_profile("5001")
            p2 = app.db.get_user_profile("5002")
            p3 = app.db.get_user_profile("5003")
            self.assertEqual(p1.canonical_name, "阿杰")
            self.assertEqual(p1.first_seen_chat_name, "游戏俱乐部群")
            self.assertEqual(p2.canonical_name, "阿杰(开源技术)")
            self.assertEqual(p2.first_seen_chat_name, "开源技术交流群")
            self.assertEqual(p3.canonical_name, "阿杰(私聊)")
            self.assertEqual(p3.first_seen_chat_name, "私聊")

            # 4. 写入一条绑定双人物标签的长期记忆 & 中期记忆
            mem = app.state.long_term.note_impression(
                content="两人约好一起重构 Rust CLI 工具",
                scope_type="group",
                scope_id="302",
                category="episode",
                person_ids=["5001", "5002"],
            )
            app.state.plans.add_note(
                "阿杰推荐了一款机械键盘",
                priority="high",
                people=["5001"],
                chat_id="group:301",
            )

            # 5. 通过 rename_person 给 5001 改名为 "熬夜杰" -> 长期记忆与中期记忆展示自动同步为 @熬夜杰
            ok, _msg, _prof = app.state.people.rename_person("阿杰", "熬夜杰")
            self.assertTrue(ok)

            # 0-Embedding 醒来快照应直接查出 5001 绑定的长期记忆，且自动显示最新称呼 @熬夜杰
            obs = await app.context_builder.build_wake_observation_async(
                WakeSignal(reason=WakeReason.AT_BOT, priority=50, chat_id="group:301", meta={"sender_id": "5001"})
            )
            self.assertIn("@熬夜杰", obs)
            self.assertIn("Rust CLI 工具", obs)
            self.assertIn("机械键盘", obs)

            # check_person 已并入 Core Tools，同时展示初识来源、关联中期池条目与锚定长期记忆
            ctx = ToolExecutionContext(session_id="s_chk", focus_chat_id="group:301")
            card = await app.broker.execute("check_person", {"name_or_id": "熬夜杰"}, ctx)
            self.assertIn("初识来源：游戏俱乐部群", card)
            self.assertIn("机械键盘", card)
            self.assertIn("Rust CLI 工具", card)
            self.assertEqual(app.db.get_memory(mem.id).person_ids, ["5001", "5002"])

            # 状态包完整往返 person_ids、first_seen_chat_name 与中期池优先级
            bundle = export_state_bundle_dict(cfg, include_inactive=True, db=app.db)
            cfg2 = _make_v1110_config(self._tmp_dir / "t3_import", self._repo_root)
            await import_state_bundle_dict(cfg2, bundle, replace=True)
            app2 = KatBotApp(cfg2, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
            try:
                p1_imp = app2.db.get_user_profile("5001")
                self.assertEqual(p1_imp.first_seen_chat_name, "游戏俱乐部群")
                mems_imp = app2.db.list_memories_by_person("5001")
                self.assertEqual(len(mems_imp), 1)
                self.assertEqual(set(mems_imp[0].person_ids), {"5001", "5002"})
                plans_imp = app2.state.plans.list_pending()
                self.assertEqual(plans_imp[0].person_ids, ["5001"])
                self.assertEqual(plans_imp[0].priority_tier, "high")
            finally:
                await app2.stop()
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

        cfg = _make_v1110_config(self._tmp_dir / "t4", self._repo_root)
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

    async def test_5_webui_manual_rag_delete_and_purge_person_endpoints(self) -> None:
        """验证 WebUI 手动删除/作废 RAG 条目（同步清理 FTS5 与标签）以及一键清空全部人物记忆与档案。"""
        cfg = _make_v1110_config(self._tmp_dir / "t5", self._repo_root)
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

            async with httpx.AsyncClient(base_url=base, timeout=5.0) as client:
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
        cfg = _make_v1110_config(self._tmp_dir / "t5b", self._repo_root)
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

            async with httpx.AsyncClient(base_url=base, timeout=5.0) as client:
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

    async def test_6_v1110_budgets_and_config_pack_roundtrip(self) -> None:
        """验证 Core Schema / Basic Prompt 预算与记忆配置包往返。"""
        cfg = _make_v1110_config(self._tmp_dir / "t6", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            schemas = app.broker.get_openai_tools(ToolExecutionContext(session_id="s_t6"))
            schema_len = len(json.dumps(schemas, ensure_ascii=False))
            prompt_len = len(app.context_builder.build_system_prompt())
            self.assertLess(schema_len, 12000)
            self.assertLess(prompt_len, 2200)

            close_spec = next(t["function"] for t in schemas if t["function"]["name"] == "close_session")
            send_spec = next(t["function"] for t in schemas if t["function"]["name"] == "send_message")
            self.assertIn("notes", close_spec["parameters"]["properties"])
            self.assertIn("notes", send_spec["parameters"]["properties"])

            cfg.memory.board_max_items = 9
            cfg.memory.board_half_life_mid_hours = 48.0
            cfg.memory.wake_person_tag_max_items = 4
            mgr = ConfigPackManager(cfg, db=app.db)
            exported, _fname = mgr.export_pack_text(fmt="toml", name="v1110_pack")
            self.assertIn("board_max_items = 9", exported)
            self.assertIn("board_half_life_mid_hours = 48.0", exported)
            self.assertIn("wake_person_tag_max_items = 4", exported)
        finally:
            await app.stop()

    async def test_7_unified_resting_preview_list_snippets_batch_read_and_concurrent_reads(self) -> None:
        """验证非活跃/活跃视野一致化（含群@与私聊唤醒）、空池提示、红点与 list 末尾消息预览、read_chat(chat_ids) 批量并发及同一步只读并发。"""
        import asyncio
        from katbot import __version__

        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (1, 11, 2))
        cfg = _make_v1110_config(self._tmp_dir / "t7", self._repo_root)
        self.assertEqual(cfg.horizon.wake_preview_messages, cfg.horizon.wake_preview_active_messages)
        self.assertEqual(cfg.horizon.wake_preview_max_chars, cfg.horizon.wake_preview_active_max_chars)

        skim_active = 0
        skim_max_concurrency = 0

        class _ConcurrentSkimLLM(BaseLLMClient):
            def __init__(self) -> None:
                super().__init__()
                self.main_step = 0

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
                nonlocal skim_active, skim_max_concurrency
                if role == "skim":
                    skim_active += 1
                    skim_max_concurrency = max(skim_max_concurrency, skim_active)
                    try:
                        await asyncio.sleep(0.08)
                        return LLMResponse(content="大家在聊周末安排和游戏梗。")
                    finally:
                        skim_active -= 1
                self.main_step += 1
                if self.main_step == 1:
                    # 同一步并行发出两个不同群的 read_chat(skim)，应真并发执行
                    return LLMResponse(
                        tool_calls=[
                            ToolCall("sk1", "read_chat", {"action": "skim", "chat_id": "group:701"}),
                            ToolCall("sk2", "read_chat", {"action": "skim", "chat_id": "group:702"}),
                        ]
                    )
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "cl1",
                            "close_session",
                            {"notes": {"add": [{"text": "四个群都在聊周末活动", "priority": "mid"}]}},
                        )
                    ]
                )

        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=_ConcurrentSkimLLM(), capabilities=[])
        try:
            # 按 704 -> 703 -> 702 -> 701 顺序注入，使 701/702/703 位于前 3 优先预览，704 位于红点栏第 4 位
            for idx, gid in ((4, "704"), (3, "703"), (2, "702"), (1, "701")):
                cnt = 14 if idx <= 2 else 2
                for j in range(1, cnt + 1):
                    await transport.inject_message(
                        chat_id=f"group:{gid}",
                        chat_name=f"测试群{idx}",
                        sender_id=f"u_{idx}",
                        sender_name=f"群友{idx}",
                        content=f"群{idx}消息第{j}条内容",
                        raw={"sender": {"nickname": f"群友{idx}"}},
                    )

            # 1. 验证空池不再隐身 + 红点栏第 4 群附带末尾消息摘要且不推进游标
            obs = await app.context_builder.build_wake_observation_async(
                WakeSignal(reason=WakeReason.HEARTBEAT, priority=10)
            )
            self.assertIn("中期记忆池 · 空（0/8 条）", obs)
            self.assertIn("最新:", obs)
            self.assertIn("群4消息第2条内容", obs)
            self.assertEqual(app.db.get_read_cursor("group:704"), 0)

            # 1b. 验证群 @ 与私聊唤醒同样同步了多群展开、跨群批处理与退场 notes 引导
            await transport.inject_message(
                chat_id="private:8888",
                chat_name="老朋友",
                sender_id="8888",
                sender_name="老朋友",
                content="在吗，周末有空吗",
                raw={"sender": {"nickname": "老朋友"}},
            )
            obs_at = await app.context_builder.build_wake_observation_async(
                WakeSignal(reason=WakeReason.AT_BOT, priority=50, chat_id="group:701", meta={"sender_id": "u_1"})
            )
            self.assertIn("有人在群里直接 @ 了你", obs_at)
            self.assertIn("优先回应主触发会话", obs_at)
            self.assertIn("当前节律 · 休息期", obs_at)
            self.assertIn("测试群1", obs_at)
            self.assertIn("测试群2", obs_at)

            obs_dm = await app.context_builder.build_wake_observation_async(
                WakeSignal(
                    reason=WakeReason.AT_BOT,
                    priority=50,
                    chat_id="private:8888",
                    meta={"sender_id": "8888", "is_private_dm": True},
                )
            )
            self.assertIn("有人发来私聊找你", obs_dm)
            self.assertIn("优先回应主触发会话", obs_dm)
            self.assertIn("当前节律 · 休息期", obs_dm)
            self.assertIn("老朋友", obs_dm)
            self.assertIn("测试群1", obs_dm)

            # 2. 验证 read_chat(action="list") 附带各群最新消息预览，且不推进第 4 群游标
            ctx = ToolExecutionContext(session_id="s_batch")
            list_out = await app.broker.execute("read_chat", {"action": "list"}, ctx)
            self.assertIn("最新:", list_out)
            self.assertIn("群4消息第2条内容", list_out)
            self.assertEqual(app.db.get_read_cursor("group:704"), 0)

            # 3. 验证 read_chat(action="open", chat_ids=[...]) 一次打开多个群
            open_out = await app.broker.execute(
                "read_chat", {"action": "open", "chat_ids": ["group:703", "group:704"]}, ctx
            )
            self.assertIn("测试群3", open_out)
            self.assertIn("测试群4", open_out)
            self.assertIn("group:703", ctx.viewports)
            self.assertIn("group:704", ctx.viewports)

            # 4. 验证 read_chat(action="skim", chat_ids=[...]) 并发执行
            skim_max_concurrency = 0
            await app.broker.execute(
                "read_chat", {"action": "open", "chat_ids": ["group:701", "group:702"]}, ctx
            )
            # 重置游标让 701/702 保留 earlier_unread
            app.db.advance_read_cursor("group:701", 0)
            app.db.advance_read_cursor("group:702", 0)
            ctx_skim = ToolExecutionContext(session_id="s_skim")
            # 直接在 ctx_skim 中模拟已有 earlier_unread 视口
            m701 = app.db.get_latest_messages("group:701", 14)
            m702 = app.db.get_latest_messages("group:702", 14)
            from katbot.tools.registry import ChatViewport
            ctx_skim.viewports["group:701"] = ChatViewport(
                chat_id="group:701", chat_type="group",
                top_seq=m701[-5].seq, bottom_seq=m701[-1].seq,
                earlier_unread_start_seq=m701[0].seq, earlier_unread_end_seq=m701[-6].seq,
            )
            ctx_skim.viewports["group:702"] = ChatViewport(
                chat_id="group:702", chat_type="group",
                top_seq=m702[-5].seq, bottom_seq=m702[-1].seq,
                earlier_unread_start_seq=m702[0].seq, earlier_unread_end_seq=m702[-6].seq,
            )
            skim_batch_out = await app.broker.execute(
                "read_chat", {"action": "skim", "chat_ids": ["group:701", "group:702"]}, ctx_skim
            )
            self.assertIn("测试群1", skim_batch_out)
            self.assertIn("测试群2", skim_batch_out)
            self.assertEqual(skim_max_concurrency, 2)

            # 5. 验证 SessionRunner 同一步多只读 Tool Call 真并发（清 skim_cache 后重测）
            app.db._conn.execute("DELETE FROM skim_cache")
            app.db._conn.commit()
            app.db._conn.execute("UPDATE chat_cursors SET last_read_seq = 0")
            app.db._conn.commit()
            skim_max_concurrency = 0
            out = await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.HEARTBEAT, priority=10)
            )
            self.assertEqual(out.close_reason, "model_closed")
            self.assertEqual(skim_max_concurrency, 2)
            # 并且非活跃期退场通过 notes.add 0 额外步数记入了中期记忆池
            self.assertEqual(len(app.state.plans.list_pending()), 1)
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
