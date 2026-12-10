"""基于 httpx 的轻量 OpenAI-Compatible 异步客户端，支持多角色模型路由。"""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.parse import urlsplit

from ..config import LLMConfig, LLMRouteConfig, ThinkingConfig
from .base import BaseLLMClient, LLMBudgetExhausted, LLMResponse, ToolCall
from .thinking import normalize_thinking_level, thinking_budget_for_level

logger = logging.getLogger(__name__)

_OFFICIAL_DEEPSEEK_MODELS = frozenset(
    {"deepseek-flash", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp", "deepseek-v4-pro"}
)


def _messages_for_request(
    messages: list[dict[str, Any]], *, replay_reasoning: bool
) -> list[dict[str, Any]]:
    # Don't mutate the session history: a later turn can re-enable thinking.
    wire_messages: list[dict[str, Any]] | None = None
    for index, message in enumerate(messages):
        if replay_reasoning and message.get("role") == "assistant":
            if message.get("reasoning_content") is None:
                # Earlier non-thinking turns have no reasoning, but the field is required.
                wire_message = {**message, "reasoning_content": ""}
            else:
                wire_message = message
        elif "reasoning_content" in message:
            wire_message = message.copy()
            del wire_message["reasoning_content"]
        else:
            wire_message = message
        if wire_messages is None and wire_message is not message:
            wire_messages = messages[:index]
        if wire_messages is not None:
            wire_messages.append(wire_message)
    return messages if wire_messages is None else wire_messages


class OpenAICompatibleLLMClient(BaseLLMClient):
    """支持 OpenAI / DeepSeek / Qwen / OpenCode-Zen 等兼容接口的异步客户端。"""

    def __init__(
        self,
        cfg: LLMConfig,
        thinking_cfg: ThinkingConfig | None = None,
    ) -> None:
        self._cfg = cfg
        self._thinking_cfg = thinking_cfg
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is None:
            import httpx  # type: ignore[import-not-found]

            self._client = httpx.AsyncClient(timeout=self._cfg.main.timeout_sec)
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @staticmethod
    def _resolve_thinking_mode(model: str, configured_mode: str) -> str:
        mode = str(configured_mode or "auto").strip().lower()
        if mode in ("qwen", "openai", "none"):
            return mode
        low = str(model or "").strip().lower()
        if any(k in low for k in ("qwen3", "qwq", "glm-4.5", "deepseek-v3.1")):
            return "qwen"
        if any(k in low for k in ("o1", "o3", "o4", "gpt-5", "gpt-6", "claude", "deepseek-v4")):
            return "openai"
        return "none"

    @staticmethod
    def _resolve_thinking_flag(
        role: str,
        call_override: bool | None,
        route_default: bool | None,
    ) -> bool | None:
        if route_default is False:
            return False
        if call_override is not None:
            return bool(call_override)
        if route_default is not None:
            return bool(route_default)
        # 后台子模型（memory / skim）未显式传档位时默认关闭思考
        if role in ("memory", "skim"):
            return False
        return None

    def _resolve_thinking_spec(
        self,
        role: str,
        route: LLMRouteConfig,
        thinking_level: str | None,
        enable_thinking: bool | None,
    ) -> tuple[str | None, int | None]:
        """解析最终生效的 `(level, qwen_budget)`。

        优先级：
        1. 路由硬总闸 `route.enable_thinking is False` -> 强制 `("off", 0)`；
        2. 调用方显式传入的 `thinking_level`（由 `[thinking]` 场景策略算出）；
        3. 兼容旧调用的 `enable_thinking` / `route.enable_thinking` / 角色默认。
        """
        if route.enable_thinking is False:
            return "off", 0
        if thinking_level is not None and str(thinking_level).strip():
            lv = normalize_thinking_level(thinking_level, default="low")
            budget = thinking_budget_for_level(
                self._thinking_cfg,
                lv,
                route_budget=route.thinking_budget,
            )
            return lv, budget
        flag = self._resolve_thinking_flag(role, enable_thinking, route.enable_thinking)
        if flag is None:
            return None, None
        if not flag:
            return "off", 0
        lv = normalize_thinking_level(route.thinking_effort, default="low")
        if lv == "off":
            lv = "low"
        budget = max(0, int(route.thinking_budget or 0))
        return lv, budget

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        role: str = "main",
        temperature: float | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
        thinking_level: str | None = None,
        usage_meta: dict[str, Any] | None = None,
    ) -> LLMResponse:
        route = self._cfg.route(role)
        endpoint = urlsplit(route.api_base)
        official_deepseek = (
            endpoint.scheme == "https"
            and endpoint.netloc.lower() in ("api.deepseek.com", "api.deepseek.com:443")
            and route.model.lower() in _OFFICIAL_DEEPSEEK_MODELS
        )
        trusted_zen = (
            endpoint.scheme == "https"
            and endpoint.netloc.lower() in ("opencode.ai", "opencode.ai:443")
            and endpoint.path.rstrip("/") in ("/inference/openai/v1", "/inference/go/openai/v1")
        )
        url = route.api_base.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json", **route.extra_headers}
        if route.api_key:
            headers["Authorization"] = f"Bearer {route.api_key}"

        payload: dict[str, Any] = {
            "model": route.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else route.temperature,
            "max_tokens": max_tokens if max_tokens is not None else route.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        resolved_level, resolved_budget = self._resolve_thinking_spec(
            role, route, thinking_level, enable_thinking
        )
        replay_reasoning = False
        if official_deepseek:
            # Official DeepSeek defaults to thinking at high effort; "none" is not its off switch.
            resolved_level = resolved_level or "high"
            think_on = resolved_level != "off"
            payload["thinking"] = {"type": "enabled" if think_on else "disabled"}
            if think_on:
                payload["reasoning_effort"] = (
                    "low" if resolved_level in ("minimal", "low") else "high"
                )
                del payload["temperature"]  # Ignored in thinking mode.
                replay_reasoning = True
        elif resolved_level is not None:
            think_mode = self._resolve_thinking_mode(route.model, route.thinking_param_mode)
            if think_mode == "qwen":
                think_on = resolved_level != "off"
                payload["enable_thinking"] = think_on
                if think_on and resolved_budget and int(resolved_budget) > 0:
                    payload["thinking_budget"] = int(resolved_budget)
            elif think_mode == "openai":
                payload["reasoning_effort"] = "none" if resolved_level == "off" else resolved_level

        payload["messages"] = _messages_for_request(
            messages, replay_reasoning=replay_reasoning and bool(tools)
        )

        self._check_request_guard()
        client = self._ensure_client()
        resp = await client.post(
            url, headers=headers, json=payload, timeout=route.timeout_sec or 60.0
        )
        resp.raise_for_status()
        data = resp.json()

        usage_raw = data.get("usage") or {}
        prompt_details = usage_raw.get("prompt_tokens_details") or {}
        completion_details = usage_raw.get("completion_tokens_details") or {}
        zen_tokens = ((usage_raw.get("opencode") or {}).get("tokens") or {}) if trusted_zen else {}
        top_level_hit = usage_raw.get("prompt_cache_hit_tokens")
        cached_hit = top_level_hit if official_deepseek else zen_tokens.get("cache_read")
        if cached_hit is None:
            cached_hit = prompt_details.get("cached_tokens")
        if cached_hit is None:
            cached_hit = top_level_hit
        cached_tokens = int(cached_hit or 0)
        zen_input = zen_tokens.get("input")
        prompt_total = usage_raw.get("prompt_tokens")
        if zen_input is not None:
            # Console's billed input excludes cache reads and writes.
            prompt_tokens = (
                int(zen_input)
                + cached_tokens
                + int(zen_tokens.get("cache_write_5m") or 0)
                + int(zen_tokens.get("cache_write_1h") or 0)
            )
        elif prompt_total is not None:
            prompt_tokens = int(prompt_total)
        else:
            prompt_tokens = cached_tokens + int(usage_raw.get("prompt_cache_miss_tokens") or 0)
        completion_total = usage_raw.get("completion_tokens")
        if completion_total is None:
            completion_total = zen_tokens.get("output")
        completion_tokens = int(completion_total or 0)
        reasoning_total = completion_details.get("reasoning_tokens")
        if reasoning_total is None:
            reasoning_total = zen_tokens.get("reasoning")
        reasoning_tokens = int(reasoning_total or 0)

        meta_out = dict(usage_meta or {})
        if resolved_level is not None:
            meta_out["thinking_level"] = resolved_level
            meta_out["thinking_enabled"] = resolved_level != "off"
        elif "thinking_enabled" not in meta_out:
            meta_out["thinking_enabled"] = reasoning_tokens > 0

        self._emit_usage(
            role=role,
            model=route.model,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            meta=meta_out,
        )

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}

        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    logger.warning("模型工具参数 JSON 解析失败，降级为空字典")
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            if not isinstance(args, dict):
                args = {}
            parsed_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=str(fn.get("name") or ""),
                    arguments=args,
                )
            )

        return LLMResponse(
            content=str(msg.get("content") or ""),
            reasoning_content=str(msg.get("reasoning_content") or ""),
            replay_reasoning_content=replay_reasoning,
            tool_calls=parsed_calls,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            usage={
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
            },
        )

    async def embed(self, texts: list[str]) -> list[list[float]] | None:
        """调用 OpenAI-Compatible `/embeddings` 接口；未配置或出错时返回 None 静默降级。"""
        if not texts:
            return None
        route = self._cfg.resolve_embedding()
        if route is None:
            return None

        url = route.api_base.rstrip("/") + "/embeddings"
        headers = {"Content-Type": "application/json", **route.extra_headers}
        if route.api_key:
            headers["Authorization"] = f"Bearer {route.api_key}"

        payload: dict[str, Any] = {
            "model": route.model,
            "input": texts,
        }
        if route.dimensions:
            payload["dimensions"] = route.dimensions

        try:
            self._check_request_guard()
            client = self._ensure_client()
            resp = await client.post(
                url, headers=headers, json=payload, timeout=route.timeout_sec or 30.0
            )
            resp.raise_for_status()
            data = resp.json()
            emb_usage = data.get("usage") or {}
            emb_prompt = int(emb_usage.get("prompt_tokens") or emb_usage.get("total_tokens") or 0)
            if emb_prompt > 0:
                self._emit_usage(
                    role="embedding",
                    model=route.model,
                    prompt_tokens=emb_prompt,
                )
            items = sorted(data.get("data") or [], key=lambda x: int(x.get("index", 0)))
            vectors = [list(map(float, item["embedding"])) for item in items if "embedding" in item]
            return vectors if len(vectors) == len(texts) else None
        except LLMBudgetExhausted:
            return None
        except Exception as exc:
            logger.warning("Embedding 接口调用失败，自动降级为纯 FTS5 检索: %s", exc)
            return None
