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
from katbot.config import EnergyConfig, KatBotConfig, LLMConfig, LLMRouteConfig, ThinkingConfig, load_config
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
        self.response_payload: dict[str, Any] = {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 600},
                "completion_tokens_details": {"reasoning_tokens": 60},
            },
        }
        self.sent_payloads: list[dict[str, Any]] = []

    async def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: float = 60.0):
        self.sent_payloads.append(dict(json))
        return _FakeHTTPResponse(self.response_payload)

    async def aclose(self) -> None:
        return None


from tests.helpers import AsyncTestCase


class ThinkingTiersTests(AsyncTestCase):

    def test_1_scene_resolver_and_fingerprint(self) -> None:
        t = ThinkingConfig()

        # 休息期普通心跳巡检不因多群未读自动升档，但直接 @ 或活跃期多群正常升档
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.HEARTBEAT, is_active=False, chat_count=3, step_index=1),
            ("low", "default"),
        )
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.AT_BOT, is_active=False, chat_count=3, step_index=1),
            ("medium", "multi_chat"),
        )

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
        # 休息期普通心跳遇多群未读不自动提档（省钱控耗）
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.HEARTBEAT, is_active=False, chat_count=2, step_index=1),
            ("low", "default"),
        )
        # 非休息巡检（如被 @ / 计划到点）多群并发自动提档 medium
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.AT_BOT, is_active=False, chat_count=2, step_index=1),
            ("medium", "multi_chat"),
        )
        # ACTIVE + 多群并发同时命中
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.ACTIVE_CYCLE, is_active=True, chat_count=3, step_index=1),
            ("medium", "active+multi_chat"),
        )

        # 自定义降档：休息期普通心跳关闭后，多群未读也不强行提档；但强触发多群仍提档到 medium
        t.resting_heartbeat = "off"
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.HEARTBEAT, is_active=False, chat_count=1, step_index=1),
            ("off", "resting_heartbeat"),
        )
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.HEARTBEAT, is_active=False, chat_count=2, step_index=1),
            ("off", "resting_heartbeat"),
        )
        self.assertEqual(
            resolve_main_thinking(t, wake_reason=WakeReason.AT_BOT, is_active=False, chat_count=2, step_index=1),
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

    async def test_official_flash_thinking_uses_native_switch_and_effort(self) -> None:
        route = LLMRouteConfig(model="deepseek-flash", api_base="https://api.deepseek.com/v1")
        client = OpenAICompatibleLLMClient(LLMConfig(main=route))
        fake = _FakeHTTPClient()
        client._client = fake
        emitted: list[dict[str, Any]] = []
        client.set_on_usage(lambda *a, meta=None: emitted.append(dict(meta or {})))
        messages = [{"role": "user", "content": "hello"}]
        for tier, effort in (
            (None, "high"), ("minimal", "low"), ("low", "low"), ("medium", "high"), ("high", "high"),
        ):
            with self.subTest(tier=tier):
                await client.chat(messages, thinking_level=tier)
                sent = fake.sent_payloads[-1]
                self.assertEqual(sent["thinking"], {"type": "enabled"})
                self.assertEqual(sent["reasoning_effort"], effort)
                self.assertNotIn("enable_thinking", sent)
                self.assertNotIn("thinking_budget", sent)
                self.assertNotIn("temperature", sent)
        self.assertEqual(emitted[0]["thinking_level"], "high")
        self.assertTrue(emitted[0]["thinking_enabled"])

        await client.chat(messages, thinking_level="off")
        route.enable_thinking = False
        route.thinking_param_mode = "openai"  # Older configs may have forced the generic wire format.
        await client.chat(messages, thinking_level="high", enable_thinking=True, temperature=0.5)
        for sent in fake.sent_payloads[-2:]:
            self.assertEqual(sent["thinking"], {"type": "disabled"})
            self.assertNotIn("reasoning_effort", sent)
        self.assertEqual(fake.sent_payloads[-1]["temperature"], 0.5)
        self.assertEqual(emitted[-1]["thinking_level"], "off")
        self.assertFalse(emitted[-1]["thinking_enabled"])

    async def test_official_flash_replays_all_assistant_reasoning_only_to_official_tools(self) -> None:
        route = LLMRouteConfig(model="deepseek-flash", api_base="https://api.deepseek.com")
        client = OpenAICompatibleLLMClient(LLMConfig(main=route))
        fake = _FakeHTTPClient()
        client._client = fake
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        tool_call = {"id": "call1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        completed = {"role": "assistant", "content": "answer", "reasoning_content": " first\n"}
        with_tool = {
            "role": "assistant", "content": None, "reasoning_content": "second ", "tool_calls": [tool_call],
        }
        earlier_off = {"role": "assistant", "content": "older answer"}
        messages = [
            {"role": "user", "content": "hello"}, completed, earlier_off, with_tool,
            {"role": "tool", "tool_call_id": "call1", "content": "result"},
        ]
        fake.response_payload["choices"] = [
            {"message": {"content": "final", "reasoning_content": "third"}},
        ]
        response = await client.chat(messages, tools=tools, thinking_level="low")
        self.assertEqual(response.reasoning_content, "third")
        self.assertTrue(response.replay_reasoning_content)
        self.assertEqual(
            fake.sent_payloads[-1]["messages"],
            [messages[0], completed, {**earlier_off, "reasoning_content": ""}, with_tool, messages[-1]],
        )
        self.assertNotIn("reasoning_content", earlier_off)

        await client.chat(messages, thinking_level="low")
        response_off = await client.chat(messages, tools=tools, thinking_level="off")
        self.assertFalse(response_off.replay_reasoning_content)

        route.api_base = "https://opencode.ai/inference/openai/v1"
        route.model = "deepseek-v4.1-flash"
        route.enable_thinking = False
        response_zen = await client.chat(messages, tools=tools, thinking_level="high")
        self.assertFalse(response_zen.replay_reasoning_content)
        zen_payload = fake.sent_payloads[-1]
        self.assertEqual(zen_payload["reasoning_effort"], "none")
        self.assertNotIn("thinking", zen_payload)

        route.api_base = "https://api.deepseek.com.example.invalid"
        route.model = "deepseek-flash"
        await client.chat(messages, tools=tools, thinking_level="low")
        for payload in fake.sent_payloads[1:]:
            self.assertTrue(all("reasoning_content" not in m for m in payload["messages"]))
            self.assertEqual(payload["messages"][3]["tool_calls"], [tool_call])
        self.assertNotIn("thinking", fake.sent_payloads[-1])
        self.assertEqual(completed["reasoning_content"], " first\n")
        self.assertEqual(with_tool["reasoning_content"], "second ")

    async def test_deepseek_cached_usage_comes_from_provider_fields(self) -> None:
        route = LLMRouteConfig(model="deepseek-flash", api_base="https://api.deepseek.com")
        client = OpenAICompatibleLLMClient(LLMConfig(main=route))
        fake = _FakeHTTPClient()
        client._client = fake
        emitted: list[tuple[int, int]] = []
        client.set_on_usage(lambda r, m, p, c, o, t, **kw: emitted.append((p, c)))
        cases = [
            ("deepseek-flash", {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 800}, (1000, 800)),
            ("deepseek-flash", {"prompt_cache_hit_tokens": 800}, (800, 800)),
            ("deepseek-flash", {"prompt_cache_hit_tokens": 800, "prompt_cache_miss_tokens": 200}, (1000, 800)),
            ("deepseek-flash", {
                "prompt_tokens": 1000, "prompt_cache_hit_tokens": 0, "prompt_tokens_details": {"cached_tokens": 700},
            }, (1000, 0)),
            ("deepseek-v4.1-flash", {
                "prompt_tokens": 1000, "prompt_cache_hit_tokens": 800, "prompt_tokens_details": {"cached_tokens": 0},
            }, (1000, 0)),
            ("deepseek-v4.1-flash", {
                "prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 600},
            }, (1000, 600)),
            ("deepseek-v4.1-flash-ultra-fast", {
                "prompt_tokens": 1000, "prompt_tokens_details": {}, "prompt_cache_hit_tokens": 800,
            }, (1000, 800)),
        ]
        for model, usage, expected in cases:
            with self.subTest(model=model, usage=usage):
                route.model = model
                route.api_base = (
                    "https://api.deepseek.com" if model == "deepseek-flash"
                    else "https://opencode.ai/inference/openai/v1"
                )
                fake.response_payload["usage"] = usage
                response = await client.chat([{"role": "user", "content": "hello"}])
                self.assertEqual((response.usage["prompt_tokens"], response.usage["cached_tokens"]), expected)
                self.assertEqual(emitted.pop(), expected)

    async def test_zen_billing_cache_breakdown_requires_a_trusted_endpoint(self) -> None:
        route = LLMRouteConfig(model="deepseek-v4.1-flash")
        client = OpenAICompatibleLLMClient(LLMConfig(main=route))
        fake = _FakeHTTPClient()
        client._client = fake
        fake.response_payload["usage"] = {
            "prompt_tokens": 1200,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens": 300,
            "opencode": {"tokens": {
                "input": 1200, "cache_read": 8000, "cache_write_5m": 100, "cache_write_1h": 50,
                "output": 300, "reasoning": 120,
            }},
        }
        emitted: list[tuple[int, int, int, int]] = []
        client.set_on_usage(lambda r, m, p, c, o, t, **kw: emitted.append((p, c, o, t)))
        for base, expected in (
            ("https://opencode.ai/inference/openai/v1", (9350, 8000, 300, 120)),
            ("https://opencode.ai/inference/go/openai/v1/", (9350, 8000, 300, 120)),
            ("https://opencode.ai/inference/custom/conn_test", (1200, 0, 300, 0)),
            ("https://opencode.ai.example.invalid/inference/openai/v1", (1200, 0, 300, 0)),
            ("https://other.example@opencode.ai/inference/openai/v1", (1200, 0, 300, 0)),
        ):
            with self.subTest(base=base):
                route.api_base = base
                await client.chat([{"role": "user", "content": "hello"}])
                self.assertEqual(emitted.pop(), expected)

    async def test_invalid_tool_arguments_are_not_logged(self) -> None:
        route = LLMRouteConfig(model="deepseek-flash", api_base="https://api.deepseek.com")
        client = OpenAICompatibleLLMClient(LLMConfig(main=route))
        fake = _FakeHTTPClient()
        client._client = fake
        private_value = "sensitive-tool-input"
        fake.response_payload["choices"] = [{"message": {"tool_calls": [{
            "id": "call1", "function": {"name": "lookup", "arguments": f'{{"raw":"{private_value}"'},
        }]}}]
        with self.assertLogs("katbot.llm.openai_client", level="WARNING") as logs:
            response = await client.chat([{"role": "user", "content": "hello"}])
        self.assertEqual(response.tool_calls, [ToolCall(id="call1", name="lookup", arguments={})])
        self.assertNotIn(private_value, "\n".join(logs.output))

    def test_deepseek_flash_without_price_uses_current_cache_discount(self) -> None:
        llm = LLMConfig(main=LLMRouteConfig(model="deepseek-flash"))
        self.assertEqual(llm.resolve_token_weights(EnergyConfig())[:3], (1.0, 0.02, 4.0))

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

            # 2) 双群并发未读且强触发(@Bot) -> multi_chat -> medium
            app.db.append_message(
                Message(chat_id="group:1", chat_type="group", sender_id="u1", sender_name="小明", content="群A继续聊"),
                chat_name="群A",
            )
            app.db.append_message(
                Message(chat_id="group:2", chat_type="group", sender_id="u2", sender_name="小红", content="群B也在聊"),
                chat_name="群B",
            )
            await app.trigger_manual_wake(reason=WakeReason.AT_BOT, summary="双群并发响应", chat_id="group:1")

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
        data_dir = (self._tmp_dir / "data_rt").as_posix()
        cfg_file.write_text(
            f"""
data_dir = "{data_dir}"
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


    async def test_openai_client_embed_success_error_and_budget_guard(self) -> None:
        """验证 OpenAICompatibleLLMClient.embed() 的向量排序、维度传递、长度不匹配降级与异常静默降级。"""
        from katbot.config import EmbeddingRouteConfig
        from katbot.llm.base import LLMBudgetExhausted

        llm_cfg = LLMConfig(
            provider="openai",
            embedding=EmbeddingRouteConfig(
                enabled=True,
                model="BAAI/bge-m3",
                api_base="https://api.example/v1",
                api_key="sk-emb",
                dimensions=3,
            ),
        )
        client = OpenAICompatibleLLMClient(llm_cfg)
        fake_http = _FakeHTTPClient()
        # Deliberately out-of-order indices to verify index sorting
        fake_http.response_payload = {
            "data": [
                {"index": 1, "embedding": [0.0, 1.0, 0.0]},
                {"index": 0, "embedding": [1.0, 0.0, 0.0]},
            ],
            "usage": {"prompt_tokens": 42},
        }
        client._client = fake_http  # type: ignore[assignment]
        emitted: list[tuple[Any, ...]] = []
        client.set_on_usage(lambda role, model, p, c, comp, r, meta=None: emitted.append((role, model, p)))

        vecs = await client.embed(["hello", "world"])
        self.assertEqual(vecs, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.assertEqual(fake_http.sent_payloads[-1]["dimensions"], 3)
        self.assertEqual(emitted, [("embedding", "BAAI/bge-m3", 42)])

        # Length mismatch degrades cleanly to None
        fake_http.response_payload = {"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]}
        self.assertIsNone(await client.embed(["a", "b"]))

        # Budget guard exhaustion degrades embed() to None without sending HTTP
        def _exhausted() -> None:
            raise LLMBudgetExhausted("monthly cap")

        client.set_request_guard(_exhausted)
        before_cnt = len(fake_http.sent_payloads)
        self.assertIsNone(await client.embed(["a"]))
        self.assertEqual(len(fake_http.sent_payloads), before_cnt)

        # HTTP error in embed() degrades cleanly to None
        client.set_request_guard(None)

        async def _boom(*args, **kwargs):
            raise RuntimeError("503 service unavailable")

        fake_http.post = _boom  # type: ignore[method-assign]
        self.assertIsNone(await client.embed(["a"]))

    async def test_openai_client_malformed_tool_args_and_http_error(self) -> None:
        """验证工具调用非 dict JSON 参数安全降级为空字典，以及 HTTP 错误正常向上抛出。"""
        llm_cfg = LLMConfig(
            provider="openai",
            main=LLMRouteConfig(model="gpt-4o-mini", api_base="https://api.example/v1"),
        )
        client = OpenAICompatibleLLMClient(llm_cfg)
        fake_http = _FakeHTTPClient()
        fake_http.response_payload = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"id": "t1", "function": {"name": "read_chat", "arguments": "[1, 2, 3]"}},
                            {"id": "t2", "function": {"name": "close_session", "arguments": {"next_mode": "rest"}}},
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }
        client._client = fake_http  # type: ignore[assignment]
        resp = await client.chat([{"role": "user", "content": "hi"}], role="main")
        self.assertEqual(resp.tool_calls[0].arguments, {})
        self.assertEqual(resp.tool_calls[1].arguments, {"next_mode": "rest"})

        class _FailResp:
            def raise_for_status(self) -> None:
                raise RuntimeError("HTTP 429 Too Many Requests")

        async def _rate_limited(*args, **kwargs):
            return _FailResp()

        fake_http.post = _rate_limited  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            await client.chat([{"role": "user", "content": "hi"}], role="main")


if __name__ == "__main__":
    unittest.main()
