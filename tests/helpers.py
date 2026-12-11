"""Shared test helpers, factories, and fast in-process WebUI client for KatBot tests."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

from katbot.app import KatBotApp
from katbot.config import (
    BotIdentityConfig,
    KatBotConfig,
    LLMConfig,
    PromptsConfig,
    TransportConfig,
    WebUIConfig,
)
from katbot.llm.base import BaseLLMClient, LLMResponse
from katbot.llm.mock_llm import MockLLMClient
from katbot.transport.mock import MockTransport
from katbot.webui.server import WebUIServer

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = REPO_ROOT / "skills"
PROMPTS_DIR = REPO_ROOT / "prompts"
CONFIGS_DIR = REPO_ROOT / "configs"


def make_test_config(
    data_dir: Path,
    *,
    bot_name: str = "Kat",
    self_id: str = "999999",
    admin_ids: list[str] | None = None,
    special_private_ids: list[str] | None = None,
    pack: str = "Basic",
    base_pack: str = "Basic",
    prompts_dir: Path | None = None,
    skills_dir: Path | None = None,
    configs_dir: Path | None = None,
    hot_reload: bool = False,
    webui_enabled: bool = False,
    background_consolidation: bool = False,
    no_sleep: bool = False,
    zero_debounce: bool = True,
) -> KatBotConfig:
    """Create a fast, deterministic KatBotConfig for offline tests."""
    cfg = KatBotConfig(
        data_dir=data_dir,
        skills_dir=skills_dir or SKILLS_DIR,
        configs_dir=configs_dir or CONFIGS_DIR,
        bot=BotIdentityConfig(
            name=bot_name,
            self_id=self_id,
            admin_ids=list(admin_ids) if admin_ids is not None else ["10000"],
            special_private_ids=(
                list(special_private_ids) if special_private_ids is not None else ["88888"]
            ),
        ),
        prompts=PromptsConfig(
            base_dir=prompts_dir or PROMPTS_DIR,
            pack=pack,
            base_pack=base_pack,
            hot_reload=hot_reload,
        ),
        transport=TransportConfig(
            mode="mock",
            send_interval_min_sec=0.0,
            send_interval_max_sec=0.0,
            outbox_cross_chat_min_sec=0.0,
            outbox_cross_chat_max_sec=0.0,
        ),
        llm=LLMConfig(provider="mock"),
        webui=WebUIConfig(enabled=webui_enabled, host="127.0.0.1", port=0),
    )
    cfg.memory.enable_background_consolidation = background_consolidation
    if zero_debounce:
        cfg.rhythm.message_debounce_sec = 0.0
    if no_sleep:
        cfg.rhythm.sleep_start_hour = 0
        cfg.rhythm.sleep_end_hour = 0
    return cfg


def make_test_app(
    cfg: KatBotConfig,
    *,
    llm: BaseLLMClient | None = None,
    transport: MockTransport | None = None,
    capabilities: list[Any] | None = None,
) -> tuple[KatBotApp, MockTransport, BaseLLMClient]:
    """Construct a KatBotApp wired with MockTransport and MockLLMClient by default."""
    tr = transport if transport is not None else MockTransport()
    client = llm if llm is not None else MockLLMClient()
    app = KatBotApp(
        cfg,
        transport=tr,
        llm=client,
        capabilities=[] if capabilities is None else capabilities,
    )
    return app, tr, client


def collect_tool_outputs(calls: list[dict[str, Any]]) -> list[str]:
    """Extract only newly delivered tool outputs at the tail of each main LLM call."""
    out: list[str] = []
    for call in calls:
        if call.get("role") != "main":
            continue
        messages = call["messages"]
        start = len(messages)
        while start and messages[start - 1]["role"] == "tool":
            start -= 1
        out.extend(msg["content"] for msg in messages[start:])
    return out


def make_local_http_client(base_url: str, *, timeout: float = 10.0) -> httpx.AsyncClient:
    """Create a loopback httpx.AsyncClient without Windows SSL CA store overhead (~0.3ms vs ~900ms)."""
    return httpx.AsyncClient(
        base_url=base_url,
        verify=False,
        trust_env=False,
        timeout=timeout,
    )


class ScriptedLLM(BaseLLMClient):
    """Minimal deterministic LLM stub for tests that script exact responses and inspect calls."""

    def __init__(
        self,
        responses: list[LLMResponse] | None = None,
        *,
        embed_fn: Any = None,
        on_call: Any = None,
    ) -> None:
        super().__init__()
        self._queue = list(responses or [])
        self._embed_fn = embed_fn
        self._on_call = on_call
        self.calls: list[dict[str, Any]] = []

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
        thinking_budget: int | None = None,
        usage_meta: dict[str, Any] | None = None,
    ) -> LLMResponse:
        call = {
            "role": role,
            "messages": messages,
            "tools": tools,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "enable_thinking": enable_thinking,
            "thinking_level": thinking_level,
            "thinking_budget": thinking_budget,
            "usage_meta": dict(usage_meta or {}),
        }
        self.calls.append(call)
        if self._on_call is not None:
            res = self._on_call(call)
            if isinstance(res, LLMResponse):
                return res
        if self._queue:
            return self._queue.pop(0)
        return LLMResponse()

    async def embed(self, texts: list[str]) -> list[list[float]] | None:
        if self._embed_fn is not None:
            return self._embed_fn(texts)
        return None


class _MemoryStreamWriter:
    """In-memory stand-in for asyncio.StreamWriter used by InProcessWebUIClient."""

    def __init__(self) -> None:
        self._chunks: list[bytes] = []

    def write(self, data: bytes) -> None:
        self._chunks.append(data)

    async def drain(self) -> None:
        return None

    def raw_bytes(self) -> bytes:
        return b"".join(self._chunks)


@dataclass
class InProcessResponse:
    """Minimal httpx.Response-compatible response object produced in-process."""

    status_code: int
    headers: dict[str, str]
    content: bytes

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.text[:200]}")


def _parse_http_response(raw: bytes) -> InProcessResponse:
    head, sep, body = raw.partition(b"\r\n\r\n")
    if not sep:
        return InProcessResponse(status_code=500, headers={}, content=raw)
    lines = head.decode("latin-1", errors="replace").split("\r\n")
    status_code = 500
    if lines:
        parts = lines[0].split(" ", 2)
        if len(parts) >= 2 and parts[1].isdigit():
            status_code = int(parts[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return InProcessResponse(status_code=status_code, headers=headers, content=body)


class InProcessWebUIClient:
    """Drive WebUIServer._dispatch directly in-process without opening TCP sockets."""

    def __init__(self, target: KatBotApp | WebUIServer) -> None:
        if isinstance(target, WebUIServer):
            self.server = target
        else:
            self.server = target.webui if target.webui is not None else WebUIServer(target)

    async def __aenter__(self) -> InProcessWebUIClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        content: bytes | str | None = None,
        headers: dict[str, str] | None = None,
        check_csrf: bool = False,
    ) -> InProcessResponse:
        parsed = urlsplit(path)
        clean_path = parsed.path or "/"
        query = parse_qs(parsed.query, keep_blank_values=True)
        if params:
            extra_qs = parse_qs(urlencode(params, doseq=True), keep_blank_values=True)
            for k, v in extra_qs.items():
                query[k] = v

        body_bytes = b""
        if content is not None:
            body_bytes = content.encode("utf-8") if isinstance(content, str) else content
        elif json_body is not None:
            body_bytes = json.dumps(json_body, ensure_ascii=False).encode("utf-8")

        method_u = method.upper()
        if check_csrf and method_u == "POST":
            norm_hdrs = {k.lower(): v for k, v in (headers or {}).items()}
            err = self.server._check_post_csrf(norm_hdrs)
            if err is not None:
                return InProcessResponse(
                    status_code=403,
                    headers={"content-type": "application/json; charset=utf-8"},
                    content=json.dumps({"error": err}, ensure_ascii=False).encode("utf-8"),
                )

        writer = _MemoryStreamWriter()
        await self.server._dispatch(writer, method_u, clean_path, query, body_bytes)  # type: ignore[arg-type]
        return _parse_http_response(writer.raw_bytes())

    async def get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> InProcessResponse:
        return await self.request("GET", path, params=params, headers=headers)

    async def head(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> InProcessResponse:
        return await self.request("HEAD", path, params=params, headers=headers)

    async def post(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any = None,
        content: bytes | str | None = None,
        headers: dict[str, str] | None = None,
        check_csrf: bool = False,
    ) -> InProcessResponse:
        return await self.request(
            "POST",
            path,
            params=params,
            json_body=json,
            content=content,
            headers=headers,
            check_csrf=check_csrf,
        )


class AsyncTestCase(unittest.IsolatedAsyncioTestCase):
    """Base async test case with auto-cleaned tmp_dir and quiet event loop."""

    def setUp(self) -> None:
        self._tmp_dir = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="katbot_test_")))
        self._repo_root = REPO_ROOT
        self._skills_dir = SKILLS_DIR
        self._prompts_dir = PROMPTS_DIR

    async def asyncSetUp(self) -> None:
        # IsolatedAsyncioTestCase enables asyncio debug mode by default, which floods logs
        # with slow-callback warnings for harmless SQLite/file setup in tests.
        asyncio.get_running_loop().set_debug(False)
