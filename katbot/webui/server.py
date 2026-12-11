"""KatBot 独立只读状态观测 WebUI HTTP 服务（纯标准库 asyncio，默认监听 127.0.0.1:3090）。

设计原则：
1. 零重型依赖（不引入 FastAPI/Flask/aiohttp），复用主事件循环，常驻额外内存 < 1 MB；
2. 严格只读 + 脱敏：不修改业务状态（RAG 手动搜索传 touch=False 不污染访问计数），绝不输出 API Key / Token；
3. 与模型搜索行为 100% 同源：RAG 检索直接调用 `app.state.long_term.recall_detailed(..., touch=False)`；
4. 默认仅绑定回环地址 `127.0.0.1:3090`，适合通过 SSH 端口转发拉回本地浏览器检查。
"""

from __future__ import annotations

import asyncio
import copy
import datetime as dt
import json
import logging
import re
import secrets
import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, quote, unquote, urlsplit

from .. import __version__
from ..config import format_money
from ..config_packs import (
    ConfigPackManager,
    apply_sanitized_payload_to_config,
    snapshot_config_dict,
    validate_pack_name,
)
from ..state.cli import (
    export_state_bundle_dict,
    export_state_markdown,
    import_state_bundle_dict,
)
from ..state.planner import ActiveBoutEnvelope, VariantCostEstimator, solve_rhythm_plan_stateless
from ..state.psyche import local_day_key, resolve_validated_budgets
from ..store.models import MemoryItem, UserProfile
from .console_routes import build_console_events_payload, handle_console_action
from .prompt_routes import handle_prompt_studio_get, handle_prompt_studio_post

if TYPE_CHECKING:
    from ..app import KatBotApp

logger = logging.getLogger(__name__)

_DASHBOARD_PATH = Path(__file__).resolve().parent / "dashboard.html"
# 导出的 JSON 需能放进 WebUI 导入请求，预留开关及 JSON 包装所需字节。
_STATE_IMPORT_MAX_BYTES = 20 * 1024 * 1024
_STATE_IMPORT_ENVELOPE_BYTES = 1024

_STATUS_TEXT = {
    200: "OK",
    400: "Bad Request",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    413: "Content Too Large",
    500: "Internal Server Error",
}


def _content_disposition_attachment(filename: str) -> str:
    """RFC 5987 UTF-8 安全文件名编码，同时提供纯 ASCII 回退文件名。"""
    ascii_fallback = re.sub(r"[^A-Za-z0-9_.\-]", "_", filename or "").strip("_") or "download"
    encoded = quote(filename or ascii_fallback, safe="")
    return f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded}'


class WebUITraceBuffer:
    """轻量内存环形日志缓冲区（保存最近 N 条 Session CoT / Tool 轨迹，零磁盘开销）。"""

    def __init__(self, maxlen: int = 250) -> None:
        self._items: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._seq: int = 0

    def append(self, kind: str, text: str) -> None:
        self._seq += 1
        self._items.append(
            {
                "id": self._seq,
                "ts": time.time(),
                "kind": str(kind or "info"),
                "text": str(text or ""),
            }
        )

    def list_recent(self, limit: int = 120) -> list[dict[str, Any]]:
        n = max(1, min(250, limit))
        items = list(self._items)
        return items[-n:]


def _serialize_memory_item(
    item: MemoryItem,
    *,
    retention: float,
    has_embedding: bool,
    people: Any | None = None,
) -> dict[str, Any]:
    pnames = (
        people.resolve_ids_to_canonical_names(item.person_ids)
        if people is not None and item.person_ids
        else []
    )
    return {
        "id": item.id,
        "scope_type": item.scope_type,
        "scope_id": item.scope_id,
        "category": item.category,
        "content": item.content,
        "keywords": item.keywords,
        "importance": round(item.importance, 3),
        "confidence": round(item.confidence, 3),
        "retention": round(retention, 4),
        "access_count": item.access_count,
        "created_at": item.created_at,
        "last_accessed_at": item.last_accessed_at,
        "expires_at": item.expires_at,
        "status": item.status,
        "has_embedding": has_embedding,
        "person_ids": list(item.person_ids),
        "person_names": pnames,
    }


def _serialize_at_gate(ev: Any) -> dict[str, Any]:
    return {
        "user_id": ev.user_id,
        "exempt": ev.exempt,
        "accept_prob": ev.accept_prob,
        "ignore_prob": ev.ignore_prob,
        "base_prob": ev.base_prob,
        "familiarity": getattr(ev, "familiarity", "陌生"),
        "familiarity_mult": getattr(ev, "familiarity_mult", 1.0),
        "rate_factor": ev.rate_factor,
        "spam_factor": ev.spam_factor,
        "affinity_mult": ev.affinity_mult,
        "energy_factor": ev.energy_factor,
        "roi_factor": ev.roi_factor,
        "prob_mult": getattr(ev, "prob_mult", 1.0),
        "p_joy": ev.p_joy,
        "expected_cost_tokens": ev.expected_cost_tokens,
        "roi": ev.roi,
        "success_60m": ev.success_60m,
        "attempts_15m": ev.attempts_15m,
        "normal_msgs_60m": ev.normal_msgs_60m,
        "target_per_hour": ev.target_per_hour,
        "affinity": ev.affinity,
    }


def _serialize_user_summary(
    prof: UserProfile,
    ev: Any,
    *,
    is_admin: bool,
    is_special: bool,
) -> dict[str, Any]:
    return {
        "user_id": prof.user_id,
        "canonical_name": prof.canonical_name or prof.last_nickname or prof.user_id,
        "last_nickname": prof.last_nickname,
        "aliases": list(prof.aliases),
        "impression": prof.impression,
        "familiarity": prof.familiarity,
        "affinity": round(prof.affinity, 3),
        "is_admin": is_admin,
        "is_special": is_special,
        "updated_at": prof.updated_at,
        "at_gate": _serialize_at_gate(ev),
    }


class WebUIServer:
    """纯 asyncio 异步只读观测 WebUI 服务器。"""

    def __init__(
        self,
        app: KatBotApp,
        *,
        host: str = "127.0.0.1",
        port: int = 3090,
        trace_buffer: WebUITraceBuffer | None = None,
    ) -> None:
        self._app = app
        self._host = host
        self._port = int(port)
        self._trace_buffer = trace_buffer or WebUITraceBuffer()
        self._server: asyncio.AbstractServer | None = None
        self._started_at: float = time.time()
        self._bound_port: int = self._port
        self._csrf_token: str = secrets.token_urlsafe(24)

    @property
    def csrf_token(self) -> str:
        return self._csrf_token

    @property
    def bound_port(self) -> int:
        return self._bound_port

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._bound_port}"

    async def start(self) -> None:
        if self._server is not None:
            return
        self._started_at = time.time()
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self._host,
            port=self._port,
        )
        sockets = self._server.sockets or []
        if sockets:
            self._bound_port = int(sockets[0].getsockname()[1])
        logger.info("状态观测 WebUI 已启动: http://%s:%d", self._host, self._bound_port)

    async def stop(self) -> None:
        if self._server is None:
            return
        self._server.close()
        await self._server.wait_closed()
        self._server = None
        logger.info("状态观测 WebUI 已停止")

    # ------------------------------------------------------------------
    # HTTP/1.1 轻量解析与响应发送
    # ------------------------------------------------------------------

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not raw_line:
                return
            req_line = raw_line.decode("latin-1", errors="replace").strip()
            parts = req_line.split(" ", 2)
            if len(parts) < 2:
                await self._write_json(writer, 400, {"error": "Malformed HTTP request"})
                return
            method, target = parts[0].upper(), parts[1]

            # 解析请求头并记录 Content-Length、Origin、Referer、Content-Type、X-KatBot-CSRF
            headers: dict[str, str] = {}
            content_length = 0
            for _ in range(64):
                hdr = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
                hdr_str = hdr.decode("latin-1", errors="replace").strip()
                if ":" in hdr_str:
                    k, v = hdr_str.split(":", 1)
                    lk = k.strip().lower()
                    val = v.strip()
                    headers[lk] = val
                    if lk == "content-length":
                        try:
                            content_length = max(0, int(val))
                        except ValueError:
                            content_length = 0

            parsed = urlsplit(target)
            path = parsed.path or "/"
            query = parse_qs(parsed.query, keep_blank_values=True)

            body_bytes = b""
            if method == "POST":
                csrf_err = self._check_post_csrf(headers)
                if csrf_err is not None:
                    await self._write_json(writer, 403, {"error": csrf_err})
                    return
                max_body = _STATE_IMPORT_MAX_BYTES if path == "/api/state/import" else 512 * 1024
                if content_length > max_body:
                    if path == "/api/state/import":
                        await self._write_json(writer, 413, {"error": "状态包过大，请使用 CLI katbot state import 导入。"})
                        return
                    await self._write_json(
                        writer, 400, {"error": f"Request body too large (max {max_body} bytes)"}
                    )
                    return
                if content_length > 0:
                    read_timeout = 30.0 if path == "/api/state/import" else 10.0
                    body_bytes = await asyncio.wait_for(
                        reader.readexactly(content_length), timeout=read_timeout
                    )
            elif method not in ("GET", "HEAD"):
                await self._write_json(writer, 405, {"error": "Only GET, HEAD and POST are allowed"})
                return

            await self._dispatch(writer, method, path, query, body_bytes)
        except asyncio.TimeoutError:
            pass
        except Exception as exc:
            logger.exception("WebUI 处理请求异常: %s", exc)
            try:
                await self._write_json(writer, 500, {"error": f"Internal error: {exc}"})
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    def _check_post_csrf(self, headers: dict[str, str]) -> str | None:
        """校验 POST 请求的同源策略与 CSRF Token，拦截跨站浏览器写操作，保留本地 JSON 程序直调。"""
        allowed_hosts = {"127.0.0.1", "localhost"}
        if self._host and self._host not in ("0.0.0.0", "::"):
            allowed_hosts.add(self._host.lower())

        def _is_same_origin(raw_url: str) -> bool:
            u = urlsplit(raw_url.strip())
            if u.scheme.lower() != "http":
                return False
            if (u.hostname or "").lower() not in allowed_hosts:
                return False
            port = u.port if u.port is not None else 80
            return port == self._bound_port

        origin = headers.get("origin", "").strip()
        if origin:
            if not _is_same_origin(origin):
                return "Forbidden: cross-origin request rejected (Origin mismatch)"
            token = headers.get("x-katbot-csrf", "").strip()
            if not token or not secrets.compare_digest(token, self._csrf_token):
                return "Forbidden: missing or invalid X-KatBot-CSRF token"

        referer = headers.get("referer", "").strip()
        if referer and not _is_same_origin(referer):
            return "Forbidden: cross-origin request rejected (Referer mismatch)"

        ctype = headers.get("content-type", "").strip().lower()
        if not ctype.startswith("application/json"):
            return "Forbidden: Content-Type must be application/json"

        return None

    async def _write_response(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        content_type: str,
        body: bytes,
        *,
        head_only: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        reason = _STATUS_TEXT.get(status, "OK")
        hdr_lines = [
            f"HTTP/1.1 {status} {reason}",
            f"Content-Type: {content_type}",
            f"Content-Length: {len(body)}",
            "Cache-Control: no-store",
            "Connection: close",
        ]
        if extra_headers:
            for k, v in extra_headers.items():
                hdr_lines.append(f"{k}: {v}")
        headers = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("latin-1", errors="replace")
        writer.write(headers)
        if not head_only and body:
            writer.write(body)
        await writer.drain()

    async def _write_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: Any,
        *,
        head_only: bool = False,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        await self._write_response(
            writer, status, "application/json; charset=utf-8", body, head_only=head_only
        )

    # ------------------------------------------------------------------
    # 路由分发
    # ------------------------------------------------------------------

    async def _dispatch(
        self,
        writer: asyncio.StreamWriter,
        method: str,
        path: str,
        query: dict[str, list[str]],
        body_bytes: bytes = b"",
    ) -> None:
        head_only = method == "HEAD"

        if method == "POST":
            try:
                payload = json.loads(body_bytes.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                await self._write_json(writer, 400, {"error": "Invalid JSON body"})
                return
            if not isinstance(payload, dict):
                await self._write_json(writer, 400, {"error": "JSON body must be an object"})
                return

            if path == "/api/feed":
                try:
                    amount = int(payload.get("amount") or 0)
                except (TypeError, ValueError):
                    await self._write_json(writer, 400, {"error": "amount must be an integer"})
                    return
                if amount <= 0 or amount > 10_000_000:
                    await self._write_json(
                        writer, 400, {"error": "amount must be between 1 and 10,000,000"}
                    )
                    return
                note = str(payload.get("note") or "").strip()[:120]
                res = self._app.state.feed_tokens(amount, note=note, source="webui")
                res["cost"] = self._app.cfg.llm.estimate_effective_tokens_cost(
                    amount, self._app.cfg.energy
                )
                self._app.scheduler.reschedule()
                await self._write_json(writer, 200, {"ok": True, **res})
                return

            if path == "/api/config":
                try:
                    mgr = ConfigPackManager(self._app.cfg, db=self._app.db)
                    res = mgr.apply_patch(
                        payload,
                        persist=True,
                        prompt_manager=self._app.prompts,
                        psyche=self._app.state.psyche,
                    )
                except ValueError as exc:
                    await self._write_json(writer, 400, {"error": str(exc)})
                    return
                self._app.scheduler.reschedule()
                await self._write_json(
                    writer, 200, {"ok": True, **res, "state": self._build_config_state()}
                )
                return

            if path == "/api/config/preview-plan":
                try:
                    preview = self._build_plan_preview_payload(payload)
                except ValueError as exc:
                    await self._write_json(writer, 400, {"error": str(exc)})
                    return
                await self._write_json(writer, 200, {"ok": True, **preview})
                return

            if path == "/api/config/packs/apply":
                pack_name = str(payload.get("pack") or "").strip()
                if not pack_name:
                    await self._write_json(writer, 400, {"error": "pack is required"})
                    return
                try:
                    mgr = ConfigPackManager(self._app.cfg, db=self._app.db)
                    res = mgr.apply_pack(
                        pack_name,
                        persist=True,
                        prompt_manager=self._app.prompts,
                        psyche=self._app.state.psyche,
                    )
                except (FileNotFoundError, ValueError) as exc:
                    await self._write_json(writer, 400, {"error": str(exc)})
                    return
                self._app.scheduler.reschedule()
                await self._write_json(
                    writer, 200, {"ok": True, **res, "state": self._build_config_state()}
                )
                return

            if path == "/api/config/packs/save":
                pack_name = str(payload.get("name") or "").strip()
                try:
                    mgr = ConfigPackManager(self._app.cfg, db=self._app.db)
                    saved_path = mgr.save_pack(
                        pack_name,
                        description=str(payload.get("description") or "").strip(),
                        author=str(payload.get("author") or "").strip(),
                        extends=str(payload.get("extends") or "").strip(),
                        tags=[
                            str(t).strip()
                            for t in (payload.get("tags") or [])
                            if str(t).strip()
                        ],
                        include_calibration=bool(payload.get("include_calibration", True)),
                    )
                    if payload.get("set_active", True):
                        self._app.cfg.config_pack = validate_pack_name(pack_name)
                        mgr.persist_runtime_overrides()
                except ValueError as exc:
                    await self._write_json(writer, 400, {"error": str(exc)})
                    return
                await self._write_json(
                    writer,
                    200,
                    {
                        "ok": True,
                        "pack": validate_pack_name(pack_name),
                        "path": str(saved_path),
                        "state": self._build_config_state(),
                    },
                )
                return

            if path == "/api/config/import":
                content = str(payload.get("content") or "")
                fmt = str(payload.get("format") or "").strip().lower()
                save_as = str(payload.get("save_as") or "").strip()
                apply_now = bool(payload.get("apply_now", True))
                try:
                    mgr = ConfigPackManager(self._app.cfg, db=self._app.db)
                    res = mgr.import_pack_text(
                        content,
                        fmt=fmt,
                        save_as=save_as,
                        apply_now=apply_now,
                        prompt_manager=self._app.prompts,
                        psyche=self._app.state.psyche,
                    )
                except Exception as exc:
                    await self._write_json(writer, 400, {"error": f"配置包导入失败: {exc}"})
                    return
                if apply_now:
                    self._app.scheduler.reschedule()
                await self._write_json(
                    writer, 200, {"ok": True, **res, "state": self._build_config_state()}
                )
                return

            ps_post = handle_prompt_studio_post(self._app, path, payload)
            if ps_post is not None:
                code, res_body = ps_post
                await self._write_json(writer, code, res_body)
                return

            if path == "/api/prompts/file":
                try:
                    res = self._save_prompt_file(
                        pack=str(payload.get("pack") or ""),
                        rel_path=str(payload.get("path") or ""),
                        content=str(payload.get("content") or ""),
                    )
                except ValueError as exc:
                    await self._write_json(writer, 400, {"error": str(exc)})
                    return
                await self._write_json(writer, 200, {"ok": True, **res})
                return

            if path == "/api/prompts/pack":
                try:
                    res = self._create_prompt_pack(
                        name=str(payload.get("name") or ""),
                        extends=str(payload.get("extends") or "Basic"),
                        description=str(payload.get("description") or ""),
                        persona_content=str(payload.get("persona_content") or ""),
                        activate=bool(payload.get("activate", False)),
                    )
                except ValueError as exc:
                    await self._write_json(writer, 400, {"error": str(exc)})
                    return
                await self._write_json(writer, 200, {"ok": True, **res})
                return

            if path == "/api/console/action":
                try:
                    res = await handle_console_action(self._app, payload)
                except (ValueError, KeyError) as exc:
                    await self._write_json(writer, 400, {"error": str(exc)})
                    return
                await self._write_json(writer, 200, res)
                return

            if path == "/api/console/events/dismiss":
                try:
                    ev_id = int(payload.get("id") or 0)
                except (TypeError, ValueError):
                    await self._write_json(writer, 400, {"error": "id must be an integer"})
                    return
                if ev_id <= 0:
                    await self._write_json(writer, 400, {"error": "id must be positive"})
                    return
                dismissed = self._app.state.console.dismiss_pending_event(ev_id)
                await self._write_json(writer, 200, {"ok": True, "dismissed": dismissed})
                return

            if path == "/api/memories/delete":
                raw_ids = payload.get("ids")
                if raw_ids is None and payload.get("id") is not None:
                    raw_ids = [payload.get("id")]
                if not isinstance(raw_ids, list) or not raw_ids:
                    await self._write_json(writer, 400, {"error": "id or ids is required"})
                    return
                ids: list[int] = []
                for x in raw_ids:
                    try:
                        v = int(x)
                    except (TypeError, ValueError):
                        await self._write_json(writer, 400, {"error": f"invalid memory id: {x!r}"})
                        return
                    if v > 0:
                        ids.append(v)
                if not ids:
                    await self._write_json(writer, 400, {"error": "no valid positive memory ids"})
                    return
                hard_delete = bool(payload.get("hard_delete", True))
                deleted = self._app.db.delete_memories(ids, hard_delete=hard_delete)
                await self._write_json(
                    writer,
                    200,
                    {"ok": True, "deleted": deleted, "ids": ids, "hard_delete": hard_delete},
                )
                return

            if path == "/api/memories/purge_person":
                include_profiles = payload.get("include_profiles", True)
                clear_midterm_tags = payload.get("clear_midterm_person_tags", True)
                for key, value in (("include_profiles", include_profiles), ("clear_midterm_person_tags", clear_midterm_tags)):
                    if type(value) is not bool:
                        await self._write_json(writer, 400, {"error": f"{key} 必须是布尔开关"})
                        return
                counts = self._app.db.purge_person_memories_and_profiles(
                    include_profiles=include_profiles,
                    clear_midterm_person_tags=clear_midterm_tags,
                )
                await self._write_json(writer, 200, {"ok": True, **counts})
                return

            if path == "/api/memories/purge_all":
                include_memories = payload.get("include_memories", True)
                include_profiles = payload.get("include_profiles", True)
                clear_midterm_tags = payload.get("clear_midterm_person_tags", include_profiles)
                clear_sleep_queue = payload.get("clear_sleep_queue", True)
                for key, value in (
                    ("include_memories", include_memories), ("include_profiles", include_profiles),
                    ("clear_midterm_person_tags", clear_midterm_tags), ("clear_sleep_queue", clear_sleep_queue),
                ):
                    if type(value) is not bool:
                        await self._write_json(writer, 400, {"error": f"{key} 必须是布尔开关"})
                        return
                if not (include_memories or include_profiles or clear_sleep_queue):
                    await self._write_json(
                        writer,
                        400,
                        {"error": "至少选择一项需要清空的内容（长期记忆 / 人物印象档案 / 待整理睡眠队列）"},
                    )
                    return
                counts = self._app.db.purge_all_memories_and_profiles(
                    include_memories=include_memories,
                    include_profiles=include_profiles,
                    clear_midterm_person_tags=clear_midterm_tags,
                    clear_sleep_queue=clear_sleep_queue,
                )
                self._app.state.console.record_event(
                    action="memory_purge_all",
                    changes={
                        "include_memories": include_memories,
                        "include_profiles": include_profiles,
                        "clear_midterm_person_tags": clear_midterm_tags,
                        "clear_sleep_queue": clear_sleep_queue,
                        **counts,
                    },
                    notify_ai=False,
                    source="webui",
                )
                await self._write_json(writer, 200, {"ok": True, **counts})
                return

            if path == "/api/state/reset_adaptive":
                res = self._app.state.reset_adaptive_controllers()
                await self._write_json(writer, 200, {"ok": True, **res})
                return

            if path == "/api/state/import":
                bundle = payload.get("bundle", payload)
                options: dict[str, bool | None] = {}
                for key in ("replace", "include_plans", "include_handoff", "include_psyche",
                            "include_roi", "include_feeds", "include_usage"):
                    if key not in payload:
                        continue
                    val = payload[key]
                    if type(val) is not bool and not (key == "include_usage" and val is None):
                        await self._write_json(writer, 400, {"error": f"{key} 必须是布尔开关"})
                        return
                    options[key] = val
                try:
                    counts = await import_state_bundle_dict(
                        self._app.cfg,
                        bundle,
                        **options,
                        db=self._app.db,
                        app_state=self._app.state,
                    )
                except (TypeError, ValueError, KeyError, OverflowError) as exc:
                    await self._write_json(writer, 400, {"error": f"状态包导入失败: {exc}"})
                    return
                await self._write_json(writer, 200, {"ok": True, "imported": counts})
                return

            await self._write_json(writer, 405, {"error": f"POST not allowed on {path}"})
            return

        if path in ("/", "/index.html"):
            html_text = _DASHBOARD_PATH.read_text(encoding="utf-8")
            csrf_meta = f'  <meta name="katbot-csrf" content="{self._csrf_token}" />\n</head>'
            if "</head>" in html_text:
                html_text = html_text.replace("</head>", csrf_meta, 1)
            html_bytes = html_text.encode("utf-8")
            await self._write_response(
                writer, 200, "text/html; charset=utf-8", html_bytes, head_only=head_only
            )
            return

        if path == "/api/overview":
            await self._write_json(writer, 200, self._build_overview(), head_only=head_only)
            return

        if path == "/api/chats":
            await self._write_json(writer, 200, self._build_chats(), head_only=head_only)
            return

        if path.startswith("/api/chats/") and path.endswith("/messages"):
            raw_cid = path[len("/api/chats/") : -len("/messages")]
            chat_id = unquote(raw_cid)
            limit = self._parse_int(query, "limit", default=40, lo=1, hi=200)
            data = self._build_chat_messages(chat_id, limit=limit)
            if data is None:
                await self._write_json(writer, 404, {"error": f"Chat not found: {chat_id}"})
                return
            await self._write_json(writer, 200, data, head_only=head_only)
            return

        if path == "/api/memories":
            status = (query.get("status") or ["active"])[0].strip().lower() or "active"
            if status not in ("active", "archived", "invalidated", "all"):
                status = "active"
            scope = (query.get("scope") or [""])[0].strip().lower()
            category = (query.get("category") or [""])[0].strip().lower()
            limit = self._parse_int(query, "limit", default=120, lo=1, hi=500)
            await self._write_json(
                writer,
                200,
                self._build_memories(status=status, scope=scope, category=category, limit=limit),
                head_only=head_only,
            )
            return

        if path == "/api/memories/search":
            q = (query.get("q") or [""])[0].strip()
            top_k = self._parse_int(
                query, "top_k", default=self._app.cfg.memory.recall_default_top_k, lo=1, hi=30
            )
            data = await self._build_memory_search(q, top_k=top_k)
            await self._write_json(writer, 200, data, head_only=head_only)
            return

        if path == "/api/users":
            await self._write_json(writer, 200, self._build_users(), head_only=head_only)
            return

        if path.startswith("/api/users/"):
            user_id = unquote(path[len("/api/users/") :]).strip("/")
            data = await self._build_user_detail(user_id)
            if data is None:
                await self._write_json(writer, 404, {"error": f"User profile not found: {user_id}"})
                return
            await self._write_json(writer, 200, data, head_only=head_only)
            return

        if path == "/api/console/events":
            limit = self._parse_int(query, "limit", default=50, lo=1, hi=200)
            await self._write_json(
                writer,
                200,
                build_console_events_payload(self._app, limit=limit),
                head_only=head_only,
            )
            return

        if path == "/api/traces":
            limit = self._parse_int(query, "limit", default=120, lo=1, hi=250)
            await self._write_json(
                writer,
                200,
                {"now": time.time(), "traces": self._trace_buffer.list_recent(limit=limit)},
                head_only=head_only,
            )
            return

        if path == "/api/analytics":
            hours = self._parse_int(query, "hours", default=24, lo=1, hi=720)
            limit = self._parse_int(query, "limit", default=15, lo=1, hi=50)
            await self._write_json(
                writer,
                200,
                self._build_analytics(hours=hours, limit=limit),
                head_only=head_only,
            )
            return

        if path == "/api/config":
            await self._write_json(writer, 200, self._build_config_state(), head_only=head_only)
            return

        if path == "/api/config/packs":
            mgr = ConfigPackManager(self._app.cfg)
            await self._write_json(
                writer,
                200,
                {
                    "now": time.time(),
                    "active_pack": self._app.cfg.config_pack,
                    "packs": mgr.list_packs(),
                },
                head_only=head_only,
            )
            return

        if path == "/api/config/export":
            fmt = (query.get("fmt") or ["toml"])[0].strip().lower()
            pack = (query.get("pack") or [""])[0].strip() or None
            name = (query.get("name") or [""])[0].strip()
            desc = (query.get("desc") or [""])[0].strip()
            inc_cal = (query.get("include_calibration") or ["1"])[0].strip().lower() not in ("0", "false", "no")
            try:
                mgr = ConfigPackManager(self._app.cfg, db=self._app.db)
                text, filename = mgr.export_pack_text(
                    fmt=fmt,
                    pack_name=pack,
                    name=name,
                    description=desc,
                    include_calibration=inc_cal,
                )
            except (FileNotFoundError, ValueError) as exc:
                await self._write_json(writer, 400, {"error": str(exc)})
                return
            ctype = "application/json; charset=utf-8" if fmt == "json" else "text/plain; charset=utf-8"
            await self._write_response(
                writer,
                200,
                ctype,
                text.encode("utf-8"),
                head_only=head_only,
                extra_headers={"Content-Disposition": _content_disposition_attachment(filename)},
            )
            return

        ps_get = handle_prompt_studio_get(self._app, path, query)
        if ps_get is not None:
            code, res_body = ps_get
            await self._write_json(writer, code, res_body, head_only=head_only)
            return

        if path == "/api/prompts":
            await self._write_json(writer, 200, self._build_prompts_overview(), head_only=head_only)
            return

        if path == "/api/prompts/file":
            pack = (query.get("pack") or [self._app.cfg.prompts.pack])[0].strip()
            rel = (query.get("path") or [""])[0].strip()
            try:
                data = self._read_prompt_file(pack=pack, rel_path=rel)
            except (FileNotFoundError, ValueError) as exc:
                await self._write_json(writer, 400, {"error": str(exc)})
                return
            await self._write_json(writer, 200, data, head_only=head_only)
            return

        if path == "/api/state/export":
            fmt = (query.get("fmt") or ["json"])[0].strip().lower()
            if fmt not in ("json", "md"):
                await self._write_json(writer, 400, {"error": "导出格式必须是 json 或 md"}, head_only=head_only)
                return
            include_inactive = (query.get("include_inactive") or ["1"])[0] not in ("0", "false", "no")
            include_usage = (query.get("include_usage") or ["1"])[0] not in ("0", "false", "no")
            ts_tag = time.strftime("%Y%m%d_%H%M%S")
            if fmt == "md":
                md_text = export_state_markdown(
                    self._app.cfg, include_inactive=include_inactive, db=self._app.db
                )
                await self._write_response(
                    writer,
                    200,
                    "text/markdown; charset=utf-8",
                    md_text.encode("utf-8"),
                    head_only=head_only,
                    extra_headers={
                        "Content-Disposition": _content_disposition_attachment(
                            f"katbot_state_{ts_tag}.md"
                        )
                    },
                )
                return
            bundle = export_state_bundle_dict(
                self._app.cfg,
                include_inactive=include_inactive,
                include_usage=include_usage,
                db=self._app.db,
            )
            body = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
            if len(body) > _STATE_IMPORT_MAX_BYTES - _STATE_IMPORT_ENVELOPE_BYTES:
                await self._write_json(
                    writer, 413,
                    {"error": "完整状态包超过 WebUI 导入上限，未生成截断包。请使用 CLI katbot state export 与 import。"},
                    head_only=head_only,
                )
                return
            await self._write_response(
                writer,
                200,
                "application/json; charset=utf-8",
                body,
                head_only=head_only,
                extra_headers={
                    "Content-Disposition": _content_disposition_attachment(
                        f"katbot_state_{ts_tag}.json"
                    )
                },
            )
            return

        await self._write_json(writer, 404, {"error": f"Not found: {path}"})

    @staticmethod
    def _parse_int(
        query: dict[str, list[str]], key: str, *, default: int, lo: int, hi: int
    ) -> int:
        raw = (query.get(key) or [""])[0].strip()
        try:
            val = int(raw)
        except (TypeError, ValueError):
            return default
        return max(lo, min(hi, val))

    # ------------------------------------------------------------------
    # 各接口数据聚合（全部经由 app.state 与 app.db 只读读取，绝不泄露密钥）
    # ------------------------------------------------------------------

    def _build_pricing_and_cost(
        self,
        day_key: str,
        raw_hourly_buckets: list[dict[str, Any]],
        e_cur: Any,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """按当前配置单价估算用量金额；等效 Token 硬限独立于供应商账单。"""
        app = self._app
        llm_cfg = app.cfg.llm
        energy_cfg = app.cfg.energy

        # 1. 当前启用的各角色模型及其定价配置状态
        active_roles: list[tuple[str, str]] = [
            ("main", llm_cfg.route("main").model),
            ("skim", llm_cfg.route("skim").model),
            ("memory", llm_cfg.route("memory").model),
        ]
        emb_cfg = llm_cfg.resolve_embedding()
        if emb_cfg is not None:
            active_roles.append(("embedding", emb_cfg.model))

        active_models: list[dict[str, Any]] = []
        for role_name, model_name in active_roles:
            p = llm_cfg.resolve_pricing(model_name, role=role_name)
            active_models.append(
                {
                    "role": role_name,
                    "model": model_name,
                    "has_pricing": p is not None,
                    "currency": p.currency if p else None,
                    "symbol": p.currency_symbol if p else None,
                    "input_per_1m": p.effective_input_rate() if p else None,
                    "cached_input_per_1m": p.effective_cached_rate() if p else None,
                    "output_per_1m": p.effective_output_rate() if p else None,
                }
            )

        # 2. 今日按 (role, model) 精确核算真实开销
        model_rows = app.db.get_day_token_breakdown_by_model(day_key)
        totals_by_currency: dict[str, float] = {}
        priced_calls = 0
        unpriced_calls = 0
        by_model_out: list[dict[str, Any]] = []
        for r in model_rows:
            p = llm_cfg.resolve_pricing(r["model"], role=r["role"])
            if p is not None:
                c = p.compute_cost(
                    prompt_tokens=r["prompt_tokens"],
                    cached_tokens=r["cached_tokens"],
                    completion_tokens=r["completion_tokens"],
                )
                totals_by_currency[p.currency] = totals_by_currency.get(p.currency, 0.0) + c
                priced_calls += r["calls"]
                by_model_out.append(
                    {
                        **r,
                        "has_pricing": True,
                        "currency": p.currency,
                        "cost": round(c, 6),
                        "cost_formatted": format_money(c, p.currency),
                    }
                )
            else:
                unpriced_calls += r["calls"]
                by_model_out.append(
                    {
                        **r,
                        "has_pricing": False,
                        "currency": None,
                        "cost": None,
                        "cost_formatted": None,
                    }
                )

        has_active_pricing = any(m["has_pricing"] for m in active_models)
        has_any_pricing = has_active_pricing or bool(totals_by_currency)

        if totals_by_currency:
            total_formatted = " + ".join(
                format_money(val, cur) for cur, val in sorted(totals_by_currency.items())
            )
        elif has_active_pricing:
            primary_cur = next(
                (m["currency"] for m in active_models if m["has_pricing"] and m["currency"]),
                "USD",
            )
            total_formatted = format_money(0.0, primary_cur)
        else:
            total_formatted = None

        # 3. 逐小时 24h 柱图附带该小时成本（并移除原始 parts 保持负载紧凑）
        hourly_out: list[dict[str, Any]] = []
        for b in raw_hourly_buckets:
            h_totals: dict[str, float] = {}
            for part in b.get("parts") or []:
                p = llm_cfg.resolve_pricing(part["model"], role=part["role"])
                if p is not None:
                    c = p.compute_cost(
                        prompt_tokens=part["prompt_tokens"],
                        cached_tokens=part["cached_tokens"],
                        completion_tokens=part["completion_tokens"],
                    )
                    h_totals[p.currency] = h_totals.get(p.currency, 0.0) + c
            h_cost_fmt = (
                " + ".join(format_money(v, cur) for cur, v in sorted(h_totals.items()))
                if h_totals
                else None
            )
            hourly_out.append(
                {
                    "bucket_ts": b["bucket_ts"],
                    "effective_tokens": b["effective_tokens"],
                    "calls": b["calls"],
                    "cost_formatted": h_cost_fmt,
                }
            )

        # 4. 预算控制与投喂折算金额（基于主模型定价与等效 Token 权重）
        unit_ref = llm_cfg.estimate_effective_tokens_cost(1_000_000, energy_cfg, role="main")
        budget_cost: dict[str, Any] | None = None
        if unit_ref is not None:
            budget_cost = {
                "model": unit_ref["model"],
                "currency": unit_ref["currency"],
                "symbol": unit_ref["symbol"],
                "est_per_1m_eff": unit_ref["est_per_1m_eff"],
                "max_per_1m_eff": unit_ref["max_per_1m_eff"],
                "window_5h_budget": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.window_5h_budget, energy_cfg, role="main"
                ),
                "remaining_5h": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.remaining_5h, energy_cfg, role="main"
                ),
                "daily_target_budget": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.daily_target_budget, energy_cfg, role="main"
                ),
                "hourly_budget": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.hourly_budget, energy_cfg, role="main"
                ),
                "remaining_hour": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.remaining_hour, energy_cfg, role="main"
                ),
                "daily_base_budget": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.daily_base_budget, energy_cfg, role="main"
                ),
                "fed_today": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.fed_today, energy_cfg, role="main"
                ),
                "daily_effective_budget": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.daily_effective_budget, energy_cfg, role="main"
                ),
                "remaining_today": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.remaining_today, energy_cfg, role="main"
                ),
                "weekly_budget": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.weekly_budget, energy_cfg, role="main"
                ),
                "remaining_week": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.remaining_week, energy_cfg, role="main"
                ),
                "monthly_base_budget": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.monthly_base_budget, energy_cfg, role="main"
                ),
                "monthly_effective_budget": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.monthly_effective_budget, energy_cfg, role="main"
                ),
                "remaining_month": llm_cfg.estimate_effective_tokens_cost(
                    e_cur.remaining_month, energy_cfg, role="main"
                ),
            }

        pricing_block = {
            "has_any_pricing": has_any_pricing,
            "active_models": active_models,
            "today_cost": {
                "has_pricing": has_any_pricing,
                "totals_by_currency": {
                    cur: round(val, 6) for cur, val in sorted(totals_by_currency.items())
                },
                "total_formatted": total_formatted,
                "priced_calls": priced_calls,
                "unpriced_calls": unpriced_calls,
                "by_model": by_model_out,
            },
            "budget_cost": budget_cost,
        }
        return pricing_block, hourly_out

    def _build_overview(self) -> dict[str, Any]:
        app = self._app
        now = time.time()
        state = app.state
        rhythm = state.psyche.rhythm
        state.maybe_decay_rhythm(now)

        # 同时计算非活跃态与活跃态两套 Token 双池精力配额
        e_rest = state.psyche.energy_engine.evaluate(now, is_active=False)
        e_active = state.psyche.energy_engine.evaluate(now, is_active=True)
        e_cur = e_active if rhythm.state.value == "active" else e_rest
        mood_snap = state.psyche.mood.evaluate(now)
        ea_snap = state.psyche.energy_pace.evaluate(now)
        pro_ev = state.proactive.evaluate(
            energy_snap=e_cur,
            mood_snap=mood_snap,
            energy_adaptive=ea_snap,
            roi_mgr=state.roi,
            now=now,
        )

        day_key = local_day_key(now)
        day_usage = app.db.get_day_token_summary(day_key)
        raw_hourly_buckets = app.db.list_hourly_token_buckets(hours=24, now=now)
        pricing_block, hourly_buckets = self._build_pricing_and_cost(
            day_key, raw_hourly_buckets, e_cur
        )

        def _enrich_feed(f: dict[str, Any]) -> dict[str, Any]:
            c = app.cfg.llm.estimate_effective_tokens_cost(
                int(f["amount"]), app.cfg.energy, role="main"
            )
            return {**f, "cost": c}

        pending_feeds = [_enrich_feed(f) for f in state.psyche.list_pending_feeds()]
        recent_feeds = [_enrich_feed(f) for f in app.db.list_recent_feeds(limit=15)]

        handoff = state.short_term.load_handoff()
        last_wake = state.short_term.load_last_wake()
        all_plans = state.plans.list_all(limit=100)
        pending_plans = state.plans.list_pending_sorted(limit=max(20, state.plans.max_items + 5), now=now)
        other_plans = [p for p in reversed(all_plans) if p.status != "pending"][:15]

        emb_cfg = app.cfg.llm.resolve_embedding()
        models_info = {
            "provider": app.cfg.llm.provider,
            "main": app.cfg.llm.route("main").model,
            "skim": app.cfg.llm.route("skim").model,
            "memory": app.cfg.llm.route("memory").model,
            "embedding": emb_cfg.model if emb_cfg else "(未启用 / 纯 FTS5)",
        }

        return {
            "now": now,
            "meta": {
                "version": __version__,
                "bot_name": app.cfg.bot.name,
                "self_id": app.cfg.bot.self_id,
                "uptime_sec": round(max(0.0, now - self._started_at), 1),
                "prompt_pack": app.cfg.prompts.pack,
                "prompt_chain": app.prompts.get_pack_chain(),
                "skills": [
                    {"name": s.name, "description": s.description, "tools": list(s.tools)}
                    for s in app.skills.list_skills()
                ],
                "models": models_info,
                "rhythm_cfg": {
                    "active_tick_min_sec": app.cfg.rhythm.active_tick_min_sec,
                    "active_tick_max_sec": app.cfg.rhythm.active_tick_max_sec,
                    "active_brief_rest_min_sec": app.cfg.rhythm.active_brief_rest_min_sec,
                    "active_brief_rest_max_sec": app.cfg.rhythm.active_brief_rest_max_sec,
                    "rest_tick_min_sec": app.cfg.rhythm.rest_tick_min_sec,
                    "rest_tick_max_sec": app.cfg.rhythm.rest_tick_max_sec,
                    "active_idle_decay_sec": app.cfg.rhythm.active_idle_decay_sec,
                    "active_max_duration_sec": app.cfg.rhythm.active_max_duration_sec,
                    "sleep_start_hour": app.cfg.rhythm.sleep_start_hour,
                    "sleep_end_hour": app.cfg.rhythm.sleep_end_hour,
                    "at_wake_cooldown_sec": app.cfg.rhythm.at_wake_cooldown_sec,
                },
                "session_cfg": {
                    "max_messages_sent": app.cfg.session.max_messages_sent,
                    "rest_batch_max_messages": app.cfg.session.rest_batch_max_messages,
                    "max_steps": app.cfg.session.max_steps,
                    "max_duration_sec": app.cfg.session.max_duration_sec,
                    "active_max_messages_sent": app.cfg.session.active_max_messages_sent,
                    "active_max_steps": app.cfg.session.active_max_steps,
                    "active_max_duration_sec": app.cfg.session.active_max_duration_sec,
                    "default_listen_wait_sec": app.cfg.session.default_listen_wait_sec,
                    "max_listen_wait_sec": app.cfg.session.max_listen_wait_sec,
                    "max_listen_calls_group": app.cfg.session.max_listen_calls_group,
                    "max_listen_calls_private": app.cfg.session.max_listen_calls_private,
                },
                "horizon_cfg": {
                    "open_chat_latest_count": app.cfg.horizon.open_chat_latest_count,
                    "wake_preview_enabled": app.cfg.horizon.wake_preview_enabled,
                    "wake_preview_messages": app.cfg.horizon.wake_preview_messages,
                    "wake_preview_max_chars": app.cfg.horizon.wake_preview_max_chars,
                    "wake_preview_active_messages": app.cfg.horizon.wake_preview_active_messages,
                    "wake_preview_active_max_chars": app.cfg.horizon.wake_preview_active_max_chars,
                    "wake_preview_max_chats": app.cfg.horizon.wake_preview_max_chats,
                    "wake_preview_total_max_chars": app.cfg.horizon.wake_preview_total_max_chars,
                    "scroll_page_size": app.cfg.horizon.scroll_page_size,
                    "near_max_messages": app.cfg.horizon.near_max_messages,
                    "near_max_age_sec": app.cfg.horizon.near_max_age_sec,
                    "mid_max_messages": app.cfg.horizon.mid_max_messages,
                    "mid_max_age_sec": app.cfg.horizon.mid_max_age_sec,
                    "dynamic_near_max_mult": app.cfg.horizon.dynamic_near_max_mult,
                    "dynamic_near_age_max_mult": app.cfg.horizon.dynamic_near_age_max_mult,
                    "dynamic_mid_max_mult": app.cfg.horizon.dynamic_mid_max_mult,
                },
                "energy_cfg": {
                    "planner_enabled": app.cfg.energy.planner_enabled,
                    "monthly_effective_budget": app.cfg.energy.monthly_effective_budget,
                    "weekend_budget_mult": app.cfg.energy.weekend_budget_mult,
                    "rhythm_style": app.cfg.energy.rhythm_style,
                    "target_active_bouts_per_day": app.cfg.energy.target_active_bouts_per_day,
                    "target_active_bout_minutes": app.cfg.energy.target_active_bout_minutes,
                    "evening_activity_weight": app.cfg.energy.evening_activity_weight,
                    "morning_activity_weight": app.cfg.energy.morning_activity_weight,
                    "auto_activity_weights": app.cfg.energy.auto_activity_weights,
                    "activity_learn_days": app.cfg.energy.activity_learn_days,
                    "auto_weights_from_pricing": app.cfg.energy.auto_weights_from_pricing,
                    "prompt_weight": app.cfg.energy.prompt_weight,
                    "cached_weight": app.cfg.energy.cached_weight,
                    "completion_weight": app.cfg.energy.completion_weight,
                },
            },
            "counts": app.db.get_table_counts(),
            "runtime": {
                "session_active": app.scheduler.is_session_active,
                "scheduler": app.scheduler.health_snapshot(),
                "last_at_wake_at": app.scheduler._last_at_wake_at,
                "current_at_cooldown_sec": round(state.compute_at_cooldown(now), 1),
                "catchup_bonus": state.compute_catchup_bonus(now),
            },
            "outbox": (
                app.outbox.snapshot() if getattr(app, "outbox", None) is not None else {}
            ),
            "psyche": {
                "rhythm": {
                    "state": rhythm.state.value,
                    "state_label": rhythm.state_label(),
                    "is_sleep_hour": rhythm.is_sleep_hour(now),
                    "active_since": rhythm.active_since,
                    "active_elapsed_sec": (
                        round(max(0.0, now - rhythm.active_since), 1)
                        if rhythm.active_since > 0 and rhythm.state.value == "active"
                        else 0.0
                    ),
                    "last_interaction_at": rhythm.last_interaction_at,
                    "idle_sec": (
                        round(max(0.0, now - rhythm.last_interaction_at), 1)
                        if rhythm.last_interaction_at > 0
                        else None
                    ),
                    "has_brief_rest_override": rhythm.has_one_shot_override,
                },
                "mood": {
                    "score": mood_snap.score,
                    "label": mood_snap.label,
                    "last_vibe": mood_snap.last_vibe,
                    "updated_at": mood_snap.updated_at,
                    "long_ema": mood_snap.long_ema,
                    "deadband_zone": mood_snap.deadband_zone,
                    "pos_gain": mood_snap.pos_gain,
                    "neg_gain": mood_snap.neg_gain,
                    "delta_bias": mood_snap.delta_bias,
                },
                "energy_adaptive": {
                    "energy_ema": ea_snap.energy_ema,
                    "deadband_zone": ea_snap.deadband_zone,
                    "tick_pace_mult": ea_snap.tick_pace_mult,
                    "at_willingness_mult": ea_snap.at_willingness_mult,
                    "proactive_pace_mult": ea_snap.proactive_pace_mult,
                    "updated_at": ea_snap.updated_at,
                },
                "energy": {
                    "enabled": app.cfg.energy.enabled,
                    "tier": e_cur.tier,
                    "energy_pct": e_cur.energy_pct,
                    "battery_pct": e_cur.battery_pct,
                    "sleep_rate_per_hour": e_cur.sleep_rate_per_hour,
                    "rest_rate_per_hour": e_cur.rest_rate_per_hour,
                    "sustainable_waves_per_day": e_cur.sustainable_waves_per_day,
                    "operating_regime": e_cur.operating_regime,
                    "idle_tick_mult": e_cur.idle_tick_mult,
                    "used_5h": e_cur.used_5h,
                    "window_5h_budget": e_cur.window_5h_budget,
                    "remaining_5h": e_cur.remaining_5h,
                    "window_5h_pct": e_cur.window_5h_pct,
                    "window_5h_cooldown": e_cur.window_5h_cooldown,
                    "window_5h_enter_pct": e_cur.window_5h_enter_pct,
                    "window_5h_exit_pct": e_cur.window_5h_exit_pct,
                    "month_health": e_cur.month_health,
                    "daily_target_budget": e_cur.daily_target_budget,
                    "month_exhausted": e_cur.month_exhausted,
                    "calibration": e_cur.calibration.to_dict(),
                    "hour_energy_pct": e_cur.hour_energy_pct,
                    "day_energy_pct": e_cur.day_energy_pct,
                    "week_energy_pct": e_cur.week_energy_pct,
                    "month_energy_pct": e_cur.month_energy_pct,
                    "fatigue": e_cur.fatigue,
                    "used_60m": e_cur.used_60m,
                    "hourly_budget": e_cur.hourly_budget,
                    "remaining_hour": e_cur.remaining_hour,
                    "used_today": e_cur.used_today,
                    "daily_base_budget": e_cur.daily_base_budget,
                    "fed_today": e_cur.fed_today,
                    "daily_effective_budget": e_cur.daily_effective_budget,
                    "remaining_today": e_cur.remaining_today,
                    "weekly_budget": e_cur.weekly_budget,
                    "remaining_week": e_cur.remaining_week,
                    "used_month": e_cur.used_month,
                    "monthly_base_budget": e_cur.monthly_base_budget,
                    "fed_month": e_cur.fed_month,
                    "monthly_effective_budget": e_cur.monthly_effective_budget,
                    "remaining_month": e_cur.remaining_month,
                    "rate_m_to_w_per_day": e_cur.rate_m_to_w_per_day,
                    "rate_w_to_d_per_day": e_cur.rate_w_to_d_per_day,
                    "rate_d_to_h_per_hour": e_cur.rate_d_to_h_per_hour,
                    "awake_hours": e_cur.awake_hours,
                    "month_remaining_days": e_cur.month_remaining_days,
                    "budget_warnings": e_cur.budget_warnings,
                    "msgs_15m": e_cur.msgs_15m,
                    "chatter_throttled": e_cur.chatter_throttled,
                    "state_label": e_cur.state_label,
                    "min_unread_to_wake_rest": e_rest.min_unread_to_wake,
                    "min_unread_to_wake_active": e_active.min_unread_to_wake,
                    "tick_multiplier": e_cur.tick_multiplier,
                    "at_cooldown_multiplier": e_cur.at_cooldown_multiplier,
                    "at_energy_multiplier": e_cur.at_energy_multiplier,
                    "allow_active": e_cur.allow_active,
                    "allow_skim_llm": e_cur.allow_skim_llm,
                    "consolidation_mode": e_cur.consolidation_mode,
                    "effective_max_messages_rest": e_rest.effective_max_messages,
                    "effective_max_messages_active": e_active.effective_max_messages,
                    "effective_max_steps_rest": e_rest.effective_max_steps,
                    "effective_max_steps_active": e_active.effective_max_steps,
                    "recharging": e_cur.recharging,
                    "recharge_reason": e_cur.recharge_reason,
                    "recharge_enter_pct": e_cur.recharge_enter_pct,
                    "recharge_exit_pct": e_cur.recharge_exit_pct,
                    "recharge_effective_exit_pct": e_cur.recharge_effective_exit_pct,
                    "plan": e_cur.plan.to_dict(now),
                },
                # 兼容字段别名，指向同源 energy 数据
                "homeostasis": {
                    "enabled": app.cfg.energy.enabled,
                    "energy_pct": e_cur.energy_pct,
                    "fatigue": e_cur.fatigue,
                    "state_label": e_cur.state_label,
                    "msgs_15m": e_cur.msgs_15m,
                },
            },
            "rhythm_plan": e_cur.plan.to_dict(now),
            "proactive": {
                "enabled": pro_ev.enabled,
                "eligible": pro_ev.eligible,
                "reason": pro_ev.reason,
                "target_per_day": pro_ev.target_per_day,
                "effective_per_day": pro_ev.effective_per_day,
                "energy_factor": pro_ev.energy_factor,
                "mood_factor": pro_ev.mood_factor,
                "dry_factor": pro_ev.dry_factor,
                "activity_factor": pro_ev.activity_factor,
                "pace_mult": pro_ev.pace_mult,
                "today_count": pro_ev.today_count,
                "last_trigger_at": pro_ev.last_trigger_at,
                "hours_since_last": pro_ev.hours_since_last,
                "cooldown_remaining_sec": pro_ev.cooldown_remaining_sec,
                "candidates": [
                    {
                        "chat_id": c.chat_id,
                        "chat_name": c.chat_name,
                        "weight": c.weight,
                        "opens_7d": c.opens_7d,
                        "ats_7d": c.ats_7d,
                        "roi": c.roi,
                        "idle_minutes": c.idle_minutes,
                    }
                    for c in pro_ev.candidates[:8]
                ],
            },
            "token_usage": {
                "today": day_usage,
                "hourly_24h": hourly_buckets,
            },
            "pricing": pricing_block,
            "feeds": {
                "pending": pending_feeds,
                "recent": recent_feeds,
            },
            "sleep_consolidation": app.state.long_term.get_sleep_consolidation_status(now),
            "short_term": {
                "handoff": {
                    "short_term_memo": handoff.short_term_memo,
                    "mood": handoff.mood,
                    "last_focus_chat_id": handoff.last_focus_chat_id,
                    "last_focus_chat_name": handoff.last_focus_chat_name,
                    "verbatim_tail": handoff.verbatim_tail,
                    "updated_at": handoff.updated_at,
                },
                "last_wake": (
                    {
                        "session_id": last_wake.session_id,
                        "wake_reason": last_wake.wake_reason,
                        "wake_summary": last_wake.wake_summary,
                        "close_reason": last_wake.close_reason,
                        "steps": last_wake.steps,
                        "messages_sent": last_wake.messages_sent,
                        "focus_chat_id": last_wake.focus_chat_id,
                        "focus_chat_name": last_wake.focus_chat_name,
                        "next_wake_hint": last_wake.next_wake_hint,
                        "started_at": last_wake.started_at,
                        "ended_at": last_wake.ended_at,
                        "duration_sec": round(max(0.0, last_wake.ended_at - last_wake.started_at), 2),
                    }
                    if last_wake is not None
                    else None
                ),
            },
            "plans": {
                "board_usage": state.plans.get_usage(pending_plans),
                "pending": [state.plans.serialize_item(p, now) for p in pending_plans],
                "history": [state.plans.serialize_item(p, now) for p in other_plans],
            },
        }

    def _build_chats(self) -> dict[str, Any]:
        now = time.time()
        chats = self._app.db.list_chat_cursor_stats(limit=100)
        for ch in chats:
            roi_ev = self._app.state.evaluate_group_roi(ch["chat_id"], now)
            ch["roi"] = {
                "samples": roi_ev.samples,
                "p_joy": roi_ev.p_joy,
                "expected_cost_tokens": roi_ev.expected_cost_tokens,
                "relative_cost": roi_ev.relative_cost,
                "roi": roi_ev.roi,
                "exploration_bonus": roi_ev.exploration_bonus,
                "priority_score": roi_ev.priority_score,
                "ema_mood_delta": roi_ev.ema_mood_delta,
                "vibe_tag": roi_ev.vibe_tag,
            }
        return {
            "now": now,
            "chats": chats,
        }

    def _build_chat_messages(self, chat_id: str, *, limit: int = 40) -> dict[str, Any] | None:
        chat = self._app.db.get_chat(chat_id)
        if chat is None:
            return None
        cursor_seq = self._app.db.get_read_cursor(chat_id)
        latest_seq = self._app.db.get_latest_seq(chat_id)
        msgs = self._app.db.get_latest_messages(chat_id, limit=limit)
        formatted = []
        for m in msgs:
            speaker = (
                f"我 ({self._app.cfg.bot.name})"
                if m.is_self
                else self._app.state.format_speaker_label(m.sender_id, m.sender_name)
            )
            formatted.append(
                {
                    "seq": m.seq,
                    "sender_id": m.sender_id,
                    "sender_name": m.sender_name,
                    "speaker_label": speaker,
                    "is_self": m.is_self,
                    "is_at_bot": m.is_at_bot,
                    "content": m.content,
                    "created_at": m.created_at,
                    "is_unread": (not m.is_self) and (m.seq > cursor_seq),
                }
            )
        return {
            "now": time.time(),
            "chat": {
                "chat_id": chat.chat_id,
                "chat_type": chat.chat_type,
                "name": chat.name,
                "status": chat.status,
                "last_active_at": chat.last_active_at,
                "last_read_seq": cursor_seq,
                "latest_seq": latest_seq,
            },
            "messages": formatted,
            "skim_cache": self._app.db.list_skim_cache(chat_id, limit=20),
        }

    def _build_memories(
        self, *, status: str, scope: str, category: str, limit: int
    ) -> dict[str, Any]:
        now = time.time()
        rows = self._app.db.list_memories_with_embeddings(status=status, limit=2000)
        # 按最近访问/创建倒序呈现，更贴合运维查看习惯
        rows.sort(key=lambda pair: (pair[0].last_accessed_at, pair[0].id), reverse=True)
        items: list[dict[str, Any]] = []
        for item, emb in rows:
            if scope and item.scope_type.lower() != scope:
                continue
            if category and item.category.lower() != category:
                continue
            ret = self._app.state.long_term.compute_retention(item, now)
            items.append(
                _serialize_memory_item(
                    item,
                    retention=ret,
                    has_embedding=(emb is not None),
                    people=self._app.state.people,
                )
            )
            if len(items) >= limit:
                break
        return {
            "now": now,
            "total_returned": len(items),
            "status": status,
            "items": items,
        }

    async def _build_memory_search(self, query: str, *, top_k: int) -> dict[str, Any]:
        """完全复用模型的 recall_detailed 混合检索通道（touch=False 只读，不污染计数）。"""
        res = await self._app.state.long_term.recall_detailed(query, top_k=top_k, touch=False)
        hits_payload = []
        for hit in res.hits:
            hits_payload.append(
                {
                    "item": _serialize_memory_item(
                        hit.item,
                        retention=hit.retention_score,
                        has_embedding=hit.has_embedding,
                        people=self._app.state.people,
                    ),
                    "final_score": hit.final_score,
                    "relevance_score": hit.relevance_score,
                    "retention_score": hit.retention_score,
                    "fts_rank": hit.fts_rank,
                    "fts_rel": hit.fts_rel,
                    "vec_rank": hit.vec_rank,
                    "vec_sim": hit.vec_sim,
                }
            )
        return {
            "now": time.time(),
            "query": res.query,
            "mode": res.mode,
            "embedding_used": res.embedding_used,
            "top_k": top_k,
            "hits": hits_payload,
        }

    def _build_analytics(self, *, hours: int = 24, limit: int = 15) -> dict[str, Any]:
        """构建 WebUI 监控台「开销归因与思考统计」面板数据。"""
        now = time.time()
        since_ts = now - max(1, int(hours)) * 3600.0
        raw = self._app.db.get_token_analytics(since_ts=since_ts, limit_sessions=limit)
        llm_cfg = self._app.cfg.llm

        def _fmt_cost(model: str, role: str, p_tok: int, c_tok: int, o_tok: int) -> str | None:
            pricing = llm_cfg.resolve_pricing(model, role=role)
            if pricing is None:
                return None
            cost = pricing.compute_cost(
                prompt_tokens=p_tok, cached_tokens=c_tok, completion_tokens=o_tok
            )
            return format_money(cost, pricing.currency)

        for rb in raw.get("by_role", []):
            rb["cost_formatted"] = _fmt_cost(
                str(rb.get("model") or ""),
                str(rb.get("role") or "main"),
                int(rb.get("prompt_tokens") or 0),
                int(rb.get("cached_tokens") or 0),
                int(rb.get("completion_tokens") or 0),
            )
        for sb in raw.get("recent_sessions", []):
            sb["cost_formatted"] = _fmt_cost(
                str(sb.get("model") or ""),
                "main",
                int(sb.get("prompt_tokens") or 0),
                int(sb.get("cached_tokens") or 0),
                int(sb.get("completion_tokens") or 0),
            )
        t_cfg = self._app.cfg.thinking
        return {
            "now": now,
            "hours": int(hours),
            "rolling_compact_enabled": bool(self._app.cfg.session.rolling_compact_enabled),
            "compact_context_max_chars": self._app.cfg.session.compact_context_max_chars,
            "compact_max_chars": int(self._app.cfg.session.compact_max_chars),
            "dynamic_thinking_enabled": False,
            "thinking_policy": {
                "default": t_cfg.default,
                "active": t_cfg.active,
                "multi_chat": t_cfg.multi_chat,
                "sleep_consolidate": t_cfg.sleep_consolidate,
                "memory_consolidate": t_cfg.memory_consolidate,
                "skim": t_cfg.skim,
            },
            **raw,
        }

    def _build_users(self) -> dict[str, Any]:
        now = time.time()
        profs = self._app.state.people.list_all(limit=300)
        gate_map = self._app.state.evaluate_at_gate_batch(profs, now)
        users = []
        for pr in profs:
            ev = gate_map[pr.user_id]
            users.append(
                _serialize_user_summary(
                    pr,
                    ev,
                    is_admin=self._app.cfg.bot.is_admin(pr.user_id),
                    is_special=(pr.user_id in self._app.cfg.bot.special_private_ids),
                )
            )
        return {
            "now": now,
            "profiles_enabled": self._app.cfg.profiles.enabled,
            "gate_config": {
                "base_at_accept_prob": self._app.cfg.profiles.base_at_accept_prob,
                "min_at_accept_prob": self._app.cfg.profiles.min_at_accept_prob,
                "max_at_accept_prob": self._app.cfg.profiles.max_at_accept_prob,
                "familiarity_stranger_mult": self._app.cfg.profiles.familiarity_stranger_mult,
                "familiarity_acquaintance_mult": self._app.cfg.profiles.familiarity_acquaintance_mult,
                "familiarity_close_mult": self._app.cfg.profiles.familiarity_close_mult,
                "target_at_success_per_hour": self._app.cfg.profiles.target_at_success_per_hour,
                "active_talker_bonus_cap": self._app.cfg.profiles.active_talker_bonus_cap,
                "active_talker_log_weight": self._app.cfg.profiles.active_talker_log_weight,
                "affinity_weight": self._app.cfg.profiles.affinity_weight,
            },
            "users": users,
        }

    async def _build_user_detail(self, user_id: str) -> dict[str, Any] | None:
        now = time.time()
        prof = self._app.state.people.get(user_id) or self._app.state.people.find(user_id)
        if prof is None:
            return None
        ev = self._app.state.evaluate_at_gate(prof.user_id, now)

        # 该用户专属/人物标签锚定记忆（合并 scope_type='user' 与多人物标签 memory_person_tags）
        scoped_rows = self._app.db.list_memories_by_scope("user", prof.user_id, limit=50)
        scoped_ids: set[int] = set()
        scoped_memories = []
        for item, has_emb in scoped_rows:
            scoped_ids.add(item.id)
            ret = self._app.state.long_term.compute_retention(item, now)
            scoped_memories.append(
                _serialize_memory_item(
                    item,
                    retention=ret,
                    has_embedding=has_emb,
                    people=self._app.state.people,
                )
            )
        for tagged_item in self._app.db.list_memories_by_person(prof.user_id, status="all", limit=50):
            if tagged_item.id in scoped_ids:
                continue
            scoped_ids.add(tagged_item.id)
            ret = self._app.state.long_term.compute_retention(tagged_item, now)
            scoped_memories.append(
                _serialize_memory_item(
                    tagged_item,
                    retention=ret,
                    has_embedding=False,
                    people=self._app.state.people,
                )
            )

        # 顺带执行一次纯 FTS5 关联召回（不调用远程 Embedding，避免 5s 自动刷新重复刷向量接口）
        query_terms = " ".join(
            dict.fromkeys(
                t for t in (prof.canonical_name, prof.last_nickname, prof.user_id) if t
            )
        )
        recall_res = await self._app.state.long_term.recall_detailed(
            query_terms, top_k=6, touch=False, use_embedding=False
        )
        related_memories = []
        for hit in recall_res.hits:
            if hit.item.id in scoped_ids:
                continue
            related_memories.append(
                {
                    "item": _serialize_memory_item(
                        hit.item,
                        retention=hit.retention_score,
                        has_embedding=hit.has_embedding,
                        people=self._app.state.people,
                    ),
                    "final_score": hit.final_score,
                }
            )

        summary = _serialize_user_summary(
            prof,
            ev,
            is_admin=self._app.cfg.bot.is_admin(prof.user_id),
            is_special=(prof.user_id in self._app.cfg.bot.special_private_ids),
        )
        summary["at_attempt_ts"] = list(reversed(prof.at_attempt_ts[-20:]))
        summary["at_success_ts"] = list(reversed(prof.at_success_ts[-20:]))
        summary["person_card_text"] = self._app.state.people.format_person_card(prof, now)

        return {
            "now": now,
            "user": summary,
            "scoped_memories": scoped_memories,
            "related_memories": related_memories,
        }

    # ------------------------------------------------------------------
    # 配置台数据聚合与提示词包编辑（严格零密钥暴露 + 路径穿越防护）
    # ------------------------------------------------------------------

    def _build_config_state(self) -> dict[str, Any]:
        app = self._app
        cfg = app.cfg
        mgr = ConfigPackManager(cfg, db=app.db)
        snap = snapshot_config_dict(cfg, db=app.db)

        # 脱敏展示 models.toml 中配置的供应商源（绝不返回 api_key 明文）
        sources_sanitized = []
        for name, src in sorted(cfg.llm.sources.items()):
            has_key = bool(src.api_key or (src.api_key_env and bool(__import__("os").environ.get(src.api_key_env))))
            sources_sanitized.append(
                {
                    "name": name,
                    "api_base": src.api_base,
                    "timeout_sec": src.timeout_sec,
                    "api_key_env": src.api_key_env,
                    "has_key": has_key,
                }
            )

        # 已知定价目录（合并 models.toml [pricing]、内置常用候选模型与当前各角色在用模型）
        catalog_map: dict[str, dict[str, Any]] = {}
        for mname, mp in sorted(cfg.llm.pricing.items()):
            catalog_map[mname] = {
                "model": mname,
                "has_pricing": mp.is_configured,
                "currency": mp.currency,
                "symbol": mp.currency_symbol,
                "input_per_1m": mp.effective_input_rate(),
                "cached_input_per_1m": mp.effective_cached_rate(),
                "output_per_1m": mp.effective_output_rate(),
            }
        # 内置推荐模型下拉可选项（不覆盖 models.toml 中用户自定义定价）
        builtin_catalog = (
            ("qwen3.8-flash", "USD", "$", 0.15, 0.016, 0.47),
            ("qwen3.8-omni-flash", "USD", "$", 0.15, 0.016, 0.47),
            ("deepseek-v4.1-flash", "USD", "$", 0.30, 0.006, 1.20),
            ("gpt-6-luna", "USD", "$", 0.10, 0.010, 0.50),
            ("claude-haiku-5-5", "USD", "$", 0.10, 0.010, 0.50),
            ("BAAI/bge-m3", "USD", "$", 0.0, 0.0, 0.0),
        )
        for mname, cur, sym, inp, cached, outp in builtin_catalog:
            if mname not in catalog_map:
                catalog_map[mname] = {
                    "model": mname,
                    "has_pricing": True,
                    "currency": cur,
                    "symbol": sym,
                    "input_per_1m": inp,
                    "cached_input_per_1m": cached,
                    "output_per_1m": outp,
                }
        for role_name, mname in (
            ("main", cfg.llm.route("main").model),
            ("skim", cfg.llm.route("skim").model),
            ("memory", cfg.llm.route("memory").model),
            ("embedding", cfg.llm.embedding.model if cfg.llm.embedding else ""),
        ):
            if mname and mname not in catalog_map:
                p = cfg.llm.resolve_pricing(mname, role=role_name)
                catalog_map[mname] = {
                    "model": mname,
                    "has_pricing": p is not None,
                    "currency": p.currency if p else None,
                    "symbol": p.currency_symbol if p else None,
                    "input_per_1m": p.effective_input_rate() if p else None,
                    "cached_input_per_1m": p.effective_cached_rate() if p else None,
                    "output_per_1m": p.effective_output_rate() if p else None,
                }

        b_5h, b_d, b_w, b_m, awake_h, b_warnings = resolve_validated_budgets(cfg.energy, cfg.rhythm)
        unit_ref = cfg.llm.estimate_effective_tokens_cost(1_000_000, cfg.energy, role="main")
        cal_snap = app.state.psyche.energy_engine.calibrator.snapshot()

        return {
            "now": time.time(),
            "active_pack": cfg.config_pack or "",
            "configs_dir": str(mgr.configs_dir),
            "runtime_override_path": str(mgr.runtime_override_path),
            "runtime_override_exists": mgr.runtime_override_path.is_file(),
            "models_file": cfg.llm.models_file,
            "config": snap,
            "calibration": cal_snap.to_dict(),
            "plan_preview": self._build_plan_preview_payload({}),
            "sources": sources_sanitized,
            "pricing_catalog": list(catalog_map.values()),
            "packs": mgr.list_packs(),
            "prompt_packs": sorted(app.prompts._list_pack_names()),
            "budget_validation": {
                "awake_hours": awake_h,
                "effective_window_5h": b_5h,
                "effective_hourly": b_5h,
                "effective_daily": b_d,
                "effective_weekly": b_w,
                "effective_monthly": b_m,
                "warnings": b_warnings,
                "unit_ref": unit_ref,
            },
        }

    def _build_plan_preview_payload(self, draft_patch: dict[str, Any]) -> dict[str, Any]:
        """在不污染运行配置与数据库的前提下，用草稿参数实时推演今日剩余排期与全日基准分配。"""
        app = self._app
        now = time.time()
        sim_cfg = copy.copy(app.cfg)
        sim_cfg.energy = copy.deepcopy(app.cfg.energy)
        sim_cfg.rhythm = copy.deepcopy(app.cfg.rhythm)
        if draft_patch:
            only_safe = {
                k: draft_patch[k]
                for k in ("energy", "rhythm")
                if isinstance(draft_patch.get(k), dict)
            }
            if only_safe:
                apply_sanitized_payload_to_config(sim_cfg, only_safe)

        eng = app.state.psyche.energy_engine
        planner = eng.planner
        off = eng.get_console_month_offset()
        used_m, fed_m, used_d, fed_d = planner._query_ledger(now)
        sim_est = VariantCostEstimator(
            app.db,
            full_cfg=sim_cfg,
            prompts=app.prompts,
            broker=app.broker,
        )
        static_tok, variants, rates = sim_est.snapshot_entries()
        w_in, w_cache, w_out, w_src = sim_est.resolve_role_weights("main")
        eff_weights = {
            "prompt": round(w_in, 4),
            "cached": round(w_cache, 4),
            "completion": round(w_out, 4),
            "source": w_src,
        }
        st = planner._load_runtime_state(now)
        cur_bout = planner._parse_bout(st["bout"])
        from ..state.planner import (
            diurnal_hour_weight,
            learn_diurnal_hourly_weights,
            learn_weekday_weights,
        )

        sim_learn_days = max(3, min(60, int(getattr(sim_cfg.energy, "activity_learn_days", 14) or 14)))
        sim_morn_w = float(getattr(sim_cfg.energy, "morning_activity_weight", 0.65) or 0.65)
        sim_even_w = float(getattr(sim_cfg.energy, "evening_activity_weight", 1.60) or 1.60)
        if bool(getattr(sim_cfg.energy, "auto_activity_weights", True)):
            raw_act = app.db.get_message_activity_profile(now - sim_learn_days * 86400.0, until_ts=now)
            sim_hourly_w, sim_hr_blend, sim_awake_msgs = learn_diurnal_hourly_weights(
                hourly_counts=raw_act.get("hourly_counts"),
                rhythm_cfg=sim_cfg.rhythm,
                morning_weight=sim_morn_w,
                evening_weight=sim_even_w,
            )
            sim_wd_w, sim_wd_blend = learn_weekday_weights(
                energy_cfg=sim_cfg.energy,
                weekday_totals=raw_act.get("weekday_totals"),
                weekday_days=raw_act.get("weekday_days"),
            )
            sim_act_profile = {
                "auto_enabled": True,
                "source": "learned" if (sim_hr_blend > 0.0 or sim_wd_blend > 0.0) else "prior",
                "learn_days": sim_learn_days,
                "total_messages": int(raw_act.get("total_messages") or 0),
                "awake_messages": sim_awake_msgs,
                "distinct_days": int(raw_act.get("distinct_days") or 0),
                "hourly_blend": sim_hr_blend,
                "weekday_blend": sim_wd_blend,
                "hourly_weights": sim_hourly_w,
                "weekday_weights": sim_wd_w,
            }
            eff_sim_hourly = sim_hourly_w if sim_hr_blend > 0.0 else None
            eff_sim_wd = sim_wd_w if sim_wd_blend > 0.0 else None
        else:
            sim_act_profile = {
                "auto_enabled": False,
                "source": "prior",
                "learn_days": sim_learn_days,
                "total_messages": 0,
                "distinct_days": 0,
                "hourly_blend": 0.0,
                "weekday_blend": 0.0,
                "hourly_weights": [
                    round(diurnal_hour_weight(h, morning_weight=sim_morn_w, evening_weight=sim_even_w), 3)
                    for h in range(24)
                ],
            }
            eff_sim_hourly = None
            eff_sim_wd = None

        live_plan = solve_rhythm_plan_stateless(
            now=now,
            energy_cfg=sim_cfg.energy,
            rhythm_cfg=sim_cfg.rhythm,
            monthly_base_budget=sim_cfg.energy.monthly_effective_budget,
            used_month=used_m,
            fed_month=fed_m,
            month_offset=off,
            used_awake_day=used_d,
            fed_awake_day=fed_d,
            completed_bouts_today=st["completed_bouts"],
            current_bout=cur_bout,
            sleep_consolidation_needed=planner._sleep_consolidation_needed(now),
            static_prefix_tokens=static_tok,
            variants=variants,
            rates=rates,
            stored_next_active_at=0.0,
            recompute_next_window=True,
            effective_weights=eff_weights,
            hourly_weights=eff_sim_hourly,
            learned_weekday_weights=eff_sim_wd,
            activity_profile=sim_act_profile,
        )

        # 同时推演一个「标准完整白昼（月初工作日 / 周末清晨起点）」基准，方便用户在深夜调参时直观看到全日效果
        base_dt = dt.datetime(2026, 6, 3, int(sim_cfg.rhythm.sleep_end_hour) % 24, 5, 0)  # 周三起床时刻
        wknd_dt = dt.datetime(2026, 6, 6, int(sim_cfg.rhythm.sleep_end_hour) % 24, 5, 0)  # 周六起床时刻
        weekday_full = solve_rhythm_plan_stateless(
            now=base_dt.timestamp(),
            energy_cfg=sim_cfg.energy,
            rhythm_cfg=sim_cfg.rhythm,
            monthly_base_budget=sim_cfg.energy.monthly_effective_budget,
            used_month=0.0,
            fed_month=0,
            month_offset=0.0,
            used_awake_day=0.0,
            fed_awake_day=0,
            completed_bouts_today=0,
            current_bout=ActiveBoutEnvelope(),
            sleep_consolidation_needed=(app.cfg.memory.consolidation_schedule == "sleep_nightly"),
            static_prefix_tokens=static_tok,
            variants=variants,
            rates=rates,
            recompute_next_window=True,
            effective_weights=eff_weights,
            hourly_weights=eff_sim_hourly,
            learned_weekday_weights=eff_sim_wd,
            activity_profile=sim_act_profile,
        )
        weekend_full = solve_rhythm_plan_stateless(
            now=wknd_dt.timestamp(),
            energy_cfg=sim_cfg.energy,
            rhythm_cfg=sim_cfg.rhythm,
            monthly_base_budget=sim_cfg.energy.monthly_effective_budget,
            used_month=0.0,
            fed_month=0,
            month_offset=0.0,
            used_awake_day=0.0,
            fed_awake_day=0,
            completed_bouts_today=0,
            current_bout=ActiveBoutEnvelope(),
            sleep_consolidation_needed=(app.cfg.memory.consolidation_schedule == "sleep_nightly"),
            static_prefix_tokens=static_tok,
            variants=variants,
            rates=rates,
            recompute_next_window=True,
            effective_weights=eff_weights,
            hourly_weights=eff_sim_hourly,
            learned_weekday_weights=eff_sim_wd,
            activity_profile=sim_act_profile,
        )
        unit_ref = sim_cfg.llm.estimate_effective_tokens_cost(1_000_000, sim_cfg.energy, role="main")
        return {
            "live_plan": live_plan.to_dict(now),
            "weekday_full": weekday_full.to_dict(base_dt.timestamp()),
            "weekend_full": weekend_full.to_dict(wknd_dt.timestamp()),
            "unit_ref": unit_ref,
        }

    def _build_prompts_overview(self) -> dict[str, Any]:
        pm = self._app.prompts
        base = pm.base_dir
        pack_names = sorted(
            pm._list_pack_names(),
            key=lambda n: (0 if n == (self._app.cfg.prompts.base_pack or "Basic") else 1, n.lower()),
        )
        packs_info: list[dict[str, Any]] = []
        for pname in pack_names:
            pdir = base / pname
            chain = pm.get_pack_chain(pname)
            desc = ""
            extends = ""
            pt = pdir / "pack.toml"
            if pt.is_file():
                try:
                    import tomllib

                    raw_pt = tomllib.loads(pt.read_text(encoding="utf-8"))
                    desc = str(raw_pt.get("description") or "")
                    extends = str(raw_pt.get("extends") or "")
                except Exception:
                    pass

            own_files = sorted(
                f.relative_to(pdir).as_posix()
                for f in pdir.rglob("*")
                if f.is_file() and f.suffix.lower() in (".md", ".txt")
            )
            # 按继承链汇总该包全部生效文件（标注本地覆写 vs 继承来源）
            eff_map: dict[str, dict[str, Any]] = {}
            for layer in reversed(chain):
                ldir = base / layer
                if not ldir.is_dir():
                    continue
                for f in ldir.rglob("*"):
                    if f.is_file() and f.suffix.lower() in (".md", ".txt"):
                        rel = f.relative_to(ldir).as_posix()
                        eff_map[rel] = {
                            "path": rel,
                            "source_pack": layer,
                            "is_override": layer == pname,
                        }
            packs_info.append(
                {
                    "name": pname,
                    "extends": extends,
                    "description": desc,
                    "chain": chain,
                    "is_active": pname == self._app.cfg.prompts.pack,
                    "own_files": own_files,
                    "effective_files": sorted(eff_map.values(), key=lambda x: x["path"]),
                }
            )
        return {
            "now": time.time(),
            "base_dir": str(base),
            "active_pack": self._app.cfg.prompts.pack,
            "base_pack": self._app.cfg.prompts.base_pack,
            "hot_reload": self._app.cfg.prompts.hot_reload,
            "active_chain": pm.get_pack_chain(),
            "packs": packs_info,
        }

    def _safe_prompt_relpath(self, rel_path: str) -> str:
        raw = (rel_path or "").strip()
        if not raw or ":" in raw or "\x00" in raw or raw.startswith(("/", "\\")):
            raise ValueError("非法的提示词相对路径")
        cleaned = raw.replace("\\", "/")
        if Path(cleaned).is_absolute() or ".." in cleaned.split("/"):
            raise ValueError("非法的提示词相对路径")
        if not cleaned.lower().endswith((".md", ".txt")):
            raise ValueError("仅支持读写 .md 或 .txt 提示词文件")
        return cleaned

    def _read_prompt_file(self, *, pack: str, rel_path: str) -> dict[str, Any]:
        safe_pack = validate_pack_name(pack)
        safe_rel = self._safe_prompt_relpath(rel_path)
        pm = self._app.prompts
        chain = pm.get_pack_chain(safe_pack)
        for layer in chain:
            layer_dir = (pm.base_dir / layer).resolve()
            candidate = (layer_dir / safe_rel).resolve()
            try:
                candidate.relative_to(layer_dir)
            except ValueError as exc:
                raise ValueError("路径越界") from exc
            if candidate.is_file():
                return {
                    "pack": safe_pack,
                    "path": safe_rel,
                    "resolved_pack": layer,
                    "is_override": layer == safe_pack,
                    "content": candidate.read_text(encoding="utf-8"),
                }
        raise FileNotFoundError(f"未在包 {safe_pack}（继承链 {chain}）中找到提示词文件: {safe_rel}")

    def _save_prompt_file(self, *, pack: str, rel_path: str, content: str) -> dict[str, Any]:
        safe_pack = validate_pack_name(pack)
        safe_rel = self._safe_prompt_relpath(rel_path)
        pm = self._app.prompts
        pack_dir = (pm.base_dir / safe_pack).resolve()
        if not pack_dir.is_dir():
            raise ValueError(f"提示词包不存在: {safe_pack}")
        target = (pack_dir / safe_rel).resolve()
        try:
            target.relative_to(pack_dir)
        except ValueError as exc:
            raise ValueError("路径越界") from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        pm.clear_cache()
        return {
            "pack": safe_pack,
            "path": safe_rel,
            "bytes": len(content.encode("utf-8")),
        }

    def _create_prompt_pack(
        self,
        *,
        name: str,
        extends: str = "Basic",
        description: str = "",
        persona_content: str = "",
        activate: bool = False,
    ) -> dict[str, Any]:
        safe_name = validate_pack_name(name)
        safe_ext = validate_pack_name(extends or "Basic")
        pm = self._app.prompts
        pm.create_pack(
            name=safe_name,
            extends=safe_ext,
            description=description,
            persona_content=persona_content,
        )
        if activate:
            mgr = ConfigPackManager(self._app.cfg)
            mgr.apply_patch({"prompts": {"pack": safe_name}}, persist=True, prompt_manager=pm)
        return {
            "name": safe_name,
            "extends": safe_ext,
            "activated": activate,
            "overview": self._build_prompts_overview(),
        }
