"""基于场景的思考档位策略（Thinking Tiers）离线单测。

覆盖：
1. 主对话场景裁决（全量 low 基准、按唤醒类型覆盖、active / multi_chat / multi_step 提档与组合标签）；
2. 后台子任务独立档位（sleep_consolidate=medium、memory_consolidate=off、skim=off 及自定义覆写）；
3. 多厂商底层 payload 翻译（Qwen thinking_budget / OpenAI-Claude-DS-v4 reasoning_effort）与路由硬总闸优先级；
4. 端到端 Session / 多群并发 / ACTIVE / 夜晚睡眠巩固 / skim 与核心工具 Schema（已移除 think_next）；
5. DB 账本按档位与场景聚合、校准指纹变化与配置包 [thinking] 往返校验。
"""

from __future__ import annotations

import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from katbot.app import KatBotApp
from katbot.config import KatBotConfig, LLMConfig, LLMRouteConfig, ThinkingConfig, load_config
from katbot.config_packs import apply_sanitized_payload_to_config, snapshot_config_dict
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.llm.openai_client import OpenAICompatibleLLMClient
from katbot.llm.thinking import (
    normalize_thinking_level,
    resolve_main_thinking,
    resolve_subtask_thinking,
    summarize_thinking_fingerprint,
    thinking_budget_for_level,
)
from katbot.state.energy import compute_calibration_fingerprint
from katbot.store.models import Message, ObservedSpan, WakeReason
from katbot.transport.mock import MockTransport


def _make_cfg(tmp_dir: Path, repo_root: Path) -> KatBotConfig:
    cfg = KatBotConfig()
    cfg.data_dir = tmp_dir / "data"
    cfg.skills_dir = repo_root / "skills"
    cfg.prompts.base_dir = repo_root / "prompts"
    cfg.prompts.pack = "Basic"
    cfg.transport.mode = "mock"
    cfg.llm.provider = "mock"
    cfg.webui.enabled = False
    cfg.bot.self_id = "99999"
    cfg.bot.name = "Kat"
    cfg.bot.admin_ids = ["10001"]
    cfg.memory.wake_rag_enabled = False
    cfg.memory.serendipity_count = 0
    return cfg


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeHTTPClient:
    def __init__(self) -> None:
        self.sent_payloads: list[dict[str, Any]] = []

    async def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: float = 60.0):
        self.sent_payloads.append(dict(json))
        return _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {"content": "ok", "reasoning_content": ""},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 120,
                    "prompt_tokens_details": {"cached_tokens": 600},
                    "completion_tokens_details": {"reasoning_tokens": 60},
                },
            }
        )

    async def aclose(self) -> None:
        return None


class ThinkingTiersTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parent.parent
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="katbot_thinking_"))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def test_1_scene_resolver_and_fingerprint(self) -> None:
        t = ThinkingConfig()

        # 默认全量 low 基准
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.HEARTBEAT, is_active=False, chat_count=1, step_index=1),
            ("low", "default"),
        )
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.AT_BOT, is_active=False, chat_count=1, step_index=1),
            ("low", "default"),
        )
        # ACTIVE 自动提档 medium
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.HEARTBEAT, is_active=True, chat_count=1, step_index=1),
            ("medium", "active"),
        )
        # 多群并发自动提档 medium
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.HEARTBEAT, is_active=False, chat_count=2, step_index=1),
            ("medium", "multi_chat"),
        )
        # ACTIVE + 多群并发同时命中
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.ACTIVE_CYCLE, is_active=True, chat_count=3, step_index=1),
            ("medium", "active+multi_chat"),
        )

        # 自定义降档：休息期普通心跳关闭，但遇多群并发仍提档到 medium
        t.resting_heartbeat = "off"
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.HEARTBEAT, is_active=False, chat_count=1, step_index=1),
            ("off", "resting_heartbeat"),
        )
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.HEARTBEAT, is_active=False, chat_count=2, step_index=1),
            ("medium", "multi_chat"),
        )

        # 自定义 multi_step 升 high
        t.multi_step = "high"
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.AT_BOT, is_active=True, chat_count=2, step_index=2),
            ("high", "multi_step"),
        )

        # 后台子任务默认档位与自定义
        self.assertEqual(resolve_subtask_thinking(t, "sleep_consolidate"), ("medium", "sleep_consolidate"))
        self.assertEqual(resolve_subtask_thinking(t, "memory_consolidate"), ("off", "memory_consolidate"))
        self.assertEqual(resolve_subtask_thinking(t, "skim"), ("off", "skim"))
        t.skim = "minimal"
        self.assertEqual(resolve_subtask_thinking(t, "skim"), ("minimal", "skim"))

        # 档位归一化与 budget 映射
        self.assertEqual(normalize_thinking_level("none"), "off")
        self.assertEqual(normalize_thinking_level("med"), "medium")
        self.assertEqual(thinking_budget_for_level(t, "minimal"), 256)
        self.assertEqual(thinking_budget_for_level(t, "low"), 512)
        self.assertEqual(thinking_budget_for_level(t, "medium"), 1536)
        self.assertEqual(thinking_budget_for_level(t, "high"), 4096)
        self.assertEqual(thinking_budget_for_level(t, "off"), 0)

        # 指纹随策略变化
        cfg = KatBotConfig()
        fp_default = compute_calibration_fingerprint(cfg)[2]
        self.assertEqual(fp_default, "low|active:medium,multi_chat:medium")
        cfg.thinking.active = ""
        cfg.thinking.multi_chat = ""
        self.assertEqual(summarize_thinking_fingerprint(cfg), "low")
        cfg.llm.main.enable_thinking = False
        self.assertEqual(summarize_thinking_fingerprint(cfg), "off")

    async def test_2_openai_client_tier_mapping_and_route_hard_off(self) -> None:
        t_cfg = ThinkingConfig(budget_minimal=200, budget_low=500, budget_medium=1400, budget_high=3200)

        # 1) Qwen3 协议族：按档位映射 enable_thinking + thinking_budget
        qwen_llm = LLMConfig(
            main=LLMRouteConfig(model="qwen3.8-flash", api_base="https://example.invalid/v1")
        )
        client_q = OpenAICompatibleLLMClient(qwen_llm, thinking_cfg=t_cfg)
        fake_q = _FakeHTTPClient()
        client_q._client = fake_q
        emitted: list[dict[str, Any]] = []
        client_q.set_on_usage(lambda *a, meta=None: emitted.append(dict(meta or {})))

        await client_q.chat([{"role": "user", "content": "hi"}], role="main", thinking_level="off")
        await client_q.chat([{"role": "user", "content": "hi"}], role="main", thinking_level="low")
        await client_q.chat([{"role": "user", "content": "hi"}], role="main", thinking_level="medium")
        await client_q.chat([{"role": "user", "content": "hi"}], role="main", thinking_level="high")

        self.assertEqual(fake_q.sent_payloads[0]["enable_thinking"], False)
        self.assertNotIn("thinking_budget", fake_q.sent_payloads[0])
        self.assertEqual(fake_q.sent_payloads[1]["enable_thinking"], True)
        self.assertEqual(fake_q.sent_payloads[1]["thinking_budget"], 500)
        self.assertEqual(fake_q.sent_payloads[2]["thinking_budget"], 1400)
        self.assertEqual(fake_q.sent_payloads[3]["thinking_budget"], 3200)
        self.assertEqual(
            [(m["thinking_level"], m["thinking_enabled"]) for m in emitted],
            [("off", False), ("low", True), ("medium", True), ("high", True)],
        )

        # 2) OpenAI / Claude / DeepSeek-v4 协议族：映射 reasoning_effort
        for model_name in ("gpt-6-luna", "claude-haiku-5-5", "deepseek-v4.1-flash"):
            llm_cfg = LLMConfig(main=LLMRouteConfig(model=model_name, api_base="https://example.invalid/v1"))
            client_o = OpenAICompatibleLLMClient(llm_cfg, thinking_cfg=t_cfg)
            fake_o = _FakeHTTPClient()
            client_o._client = fake_o
            await client_o.chat([{"role": "user", "content": "hi"}], role="main", thinking_level="off")
            await client_o.chat([{"role": "user", "content": "hi"}], role="main", thinking_level="low")
            await client_o.chat([{"role": "user", "content": "hi"}], role="main", thinking_level="medium")
            self.assertEqual(fake_o.sent_payloads[0]["reasoning_effort"], "none")
            self.assertEqual(fake_o.sent_payloads[1]["reasoning_effort"], "low")
            self.assertEqual(fake_o.sent_payloads[2]["reasoning_effort"], "medium")

        # 3) 路由硬总闸 enable_thinking=False 必须覆盖调用侧的 thinking_level="medium"
        hard_off_cfg = LLMConfig(
            main=LLMRouteConfig(
                model="qwen3.8-flash",
                api_base="https://example.invalid/v1",
                enable_thinking=False,
            )
        )
        client_off = OpenAICompatibleLLMClient(hard_off_cfg, thinking_cfg=t_cfg)
        fake_off = _FakeHTTPClient()
        client_off._client = fake_off
        emitted_off: list[dict[str, Any]] = []
        client_off.set_on_usage(lambda *a, meta=None: emitted_off.append(dict(meta or {})))
        await client_off.chat(
            [{"role": "user", "content": "hi"}],
            role="main",
            thinking_level="medium",
            usage_meta={"thinking_level": "medium", "thinking_enabled": True},
        )
        self.assertEqual(fake_off.sent_payloads[0]["enable_thinking"], False)
        self.assertEqual(emitted_off[0]["thinking_level"], "off")
        self.assertEqual(emitted_off[0]["thinking_enabled"], False)

    async def test_3_end_to_end_session_multichat_active_sleep_and_schema(self) -> None:
        cfg = _make_cfg(self._tmp_dir / "t3", self._repo_root)
        llm = MockLLMClient(
            scripted_responses=[
                # 唤醒 1：单群普通唤醒 -> low
                LLMResponse(
                    tool_calls=[ToolCall("c1", "close_session", {"next_mode": "rest"})],
                    usage={"prompt_tokens": 1800, "cached_tokens": 1000, "completion_tokens": 180, "reasoning_tokens": 100},
                ),
                # 唤醒 2：双群并发唤醒 -> multi_chat -> medium
                LLMResponse(
                    tool_calls=[ToolCall("c2", "close_session", {"next_mode": "active"})],
                    usage={"prompt_tokens": 2200, "cached_tokens": 1000, "completion_tokens": 420, "reasoning_tokens": 300},
                ),
                # 唤醒 3：进入 ACTIVE 后单群唤醒 -> active -> medium
                LLMResponse(
                    tool_calls=[ToolCall("c3", "close_session", {"next_mode": "rest"})],
                    usage={"prompt_tokens": 1900, "cached_tokens": 1200, "completion_tokens": 380, "reasoning_tokens": 260},
                ),
            ]
        )
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            # 确认 6 个核心工具 Schema 中已彻底移除 think_next
            from katbot.tools.registry import ToolExecutionContext

            dummy_ctx = ToolExecutionContext(session_id="s_schema", started_at=time.time())
            schemas = app.broker.get_openai_tools(dummy_ctx)
            for sc in schemas:
                props = (sc.get("function") or {}).get("parameters", {}).get("properties", {})
                self.assertNotIn("think_next", props, f"工具 {sc['function']['name']} 不应保留 think_next")

            # 1) 单群普通心跳 -> low
            app.db.append_message(
                Message(chat_id="group:1", chat_type="group", sender_id="u1", sender_name="小明", content="今天中午吃啥"),
                chat_name="群A",
            )
            await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, summary="巡检", chat_id="group:1")

            # 2) 双群并发未读 -> multi_chat -> medium
            app.db.append_message(
                Message(chat_id="group:1", chat_type="group", sender_id="u1", sender_name="小明", content="群A继续聊"),
                chat_name="群A",
            )
            app.db.append_message(
                Message(chat_id="group:2", chat_type="group", sender_id="u2", sender_name="小红", content="群B也在聊"),
                chat_name="群B",
            )
            await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, summary="双群并发巡检")

            # 3) 上一轮已置 ACTIVE，单群新消息 -> active -> medium
            app.db.append_message(
                Message(chat_id="group:1", chat_type="group", sender_id="u1", sender_name="小明", content="还在吗"),
                chat_name="群A",
            )
            await app.trigger_manual_wake(reason=WakeReason.HEARTBEAT, summary="活跃巡检", chat_id="group:1")

            main_calls = [c for c in llm.call_history if c["role"] == "main"]
            self.assertEqual(len(main_calls), 3)
            self.assertEqual([c["thinking_level"] for c in main_calls], ["low", "medium", "medium"])
            self.assertEqual(
                [c["usage_meta"]["thinking_scene"] for c in main_calls],
                ["default", "multi_chat", "active"],
            )

            # 4) 夜晚睡眠记忆整理 -> 默认 medium
            app.state.long_term.enqueue_sleep_observations(
                spans=[ObservedSpan(chat_id="group:1", chat_type="group", start_seq=1, end_seq=3, mode="verbatim")],
                memo="聊了中午吃啥",
            )
            await app.state.long_term.run_sleep_consolidation(force=True)
            mem_calls = [c for c in llm.call_history if c["role"] == "memory"]
            self.assertEqual(len(mem_calls), 1)
            self.assertEqual(mem_calls[0]["thinking_level"], "medium")
            self.assertEqual(mem_calls[0]["usage_meta"]["thinking_scene"], "sleep_consolidate")

            # 5) DB 账本按档位与场景归因统计
            analytics = app.db.get_token_analytics(since_ts=time.time() - 86400)
            by_lv = {item["level"]: item for item in analytics["thinking"]["by_level"]}
            self.assertEqual(by_lv["low"]["calls"], 1)
            self.assertEqual(by_lv["medium"]["calls"], 2)
            by_sc = {item["scene"]: item for item in analytics["thinking"]["by_scene"]}
            self.assertEqual(by_sc["default"]["calls"], 1)
            self.assertEqual(by_sc["multi_chat"]["calls"], 1)
            self.assertEqual(by_sc["active"]["calls"], 1)
        finally:
            await app.stop()

    def test_4_config_toml_and_pack_roundtrip(self) -> None:
        cfg_file = self._tmp_dir / "config.toml"
        cfg_file.write_text(
            """
[thinking]
default = "low"
resting_heartbeat = "off"
active = "medium"
multi_chat = "high"
sleep_consolidate = "medium"
skim = "minimal"
budget_medium = 1280
""",
            encoding="utf-8",
        )
        cfg = load_config(cfg_file)
        self.assertEqual(cfg.thinking.default, "low")
        self.assertEqual(cfg.thinking.resting_heartbeat, "off")
        self.assertEqual(cfg.thinking.multi_chat, "high")
        self.assertEqual(cfg.thinking.skim, "minimal")
        self.assertEqual(cfg.thinking.budget_medium, 1280)

        snap = snapshot_config_dict(cfg)
        self.assertIn("thinking", snap)
        self.assertEqual(snap["thinking"]["multi_chat"], "high")
        self.assertEqual(snap["thinking"]["budget_medium"], 1280)

        # 应用脏值时能安全归一化与钳制
        cfg2 = KatBotConfig()
        apply_sanitized_payload_to_config(
            cfg2,
            {
                "thinking": {
                    "default": "bogus",
                    "resting_heartbeat": "none",
                    "active": "med",
                    "multi_chat": "high",
                    "sleep_consolidate": "invalid",
                    "budget_high": 999999,
                }
            },
        )
        self.assertEqual(cfg2.thinking.default, "low")
        self.assertEqual(cfg2.thinking.resting_heartbeat, "off")
        self.assertEqual(cfg2.thinking.active, "medium")
        self.assertEqual(cfg2.thinking.multi_chat, "high")
        self.assertEqual(cfg2.thinking.sleep_consolidate, "medium")
        self.assertEqual(cfg2.thinking.budget_high, 16384)

    async def test_5_webui_thinking_config_analytics_and_subagents(self) -> None:
        """验证 WebUI /api/config、/api/analytics 与 Prompt Studio Subagents 对思考档位的完整联动。"""
        cfg = _make_cfg(self._tmp_dir / "t5", self._repo_root)
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            # 1) /api/config 状态快照包含 thinking 字段
            cfg_state = app.webui._build_config_state()
            self.assertEqual(cfg_state["config"]["thinking"]["default"], "low")
            self.assertEqual(cfg_state["config"]["thinking"]["active"], "medium")
            self.assertEqual(cfg_state["config"]["thinking"]["multi_chat"], "medium")
            self.assertEqual(cfg_state["config"]["thinking"]["sleep_consolidate"], "medium")

            # 2) 热修改 thinking 配置生效
            apply_sanitized_payload_to_config(
                app.cfg,
                {"thinking": {"resting_heartbeat": "off", "skim": "low", "budget_medium": 1200}},
            )
            self.assertEqual(app.cfg.thinking.resting_heartbeat, "off")
            self.assertEqual(app.cfg.thinking.skim, "low")
            self.assertEqual(app.cfg.thinking.budget_medium, 1200)

            # 3) /api/analytics 返回 thinking_policy 与 by_level/by_scene 结构
            ana = app.webui._build_analytics(hours=24, limit=10)
            self.assertEqual(ana["thinking_policy"]["default"], "low")
            self.assertEqual(ana["thinking_policy"]["skim"], "low")
            self.assertIn("by_level", ana["thinking"])
            self.assertIn("by_scene", ana["thinking"])

            # 4) SubagentRegistry 序列化包含每个 Subagent 的当前 thinking_level
            subs = {
                item["id"]: item
                for item in app.subagents.serialize_all(cfg=app.cfg, prompts=app.prompts)
            }
            self.assertEqual(subs["skim_chat"]["thinking_level"], "low")
            self.assertEqual(subs["sleep_consolidate"]["thinking_level"], "medium")
            self.assertEqual(subs["memory_extract"]["thinking_level"], "off")
            self.assertEqual(subs["memory_dedup"]["thinking_level"], "off")

            # 5) 确认 prompts/Basic/harness/runtime_model.md 已清理旧 think_next 文案
            rt_text = (self._repo_root / "prompts" / "Basic" / "harness" / "runtime_model.md").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("think_next", rt_text)
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
