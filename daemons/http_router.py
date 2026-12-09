"""HTTP/1.1 keep-alive router for kukui-display-agent (TCP loopback + AF_UNIX)."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import contextlib
import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

try:
    from .prometheus_metrics import diagnostic_snapshot_prometheus
    from .voice_activity import voice_event_is_active
except ImportError:  # pragma: no cover - flat deployment on target
    from prometheus_metrics import diagnostic_snapshot_prometheus
    from voice_activity import voice_event_is_active

KUKUI_API_VERSION = 1
MAX_JSON_BODY_BYTES = 16384
MAX_KEEPALIVE_REQUESTS = 64

VALID_LOG_LEVELS: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def read_faults_tail(
    fault_path: Path,
    *,
    limit: int = 20,
    unit: str | None = None,
) -> list[dict[str, Any]]:
    """Read bounded JSONL fault records from disk without failing on malformed lines."""
    if not fault_path.is_file():
        return []
    bounded = max(1, min(int(limit), 100))
    rows: list[dict[str, Any]] = []
    try:
        raw_lines = fault_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for raw in reversed(raw_lines):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if unit and str(obj.get("unit") or "") != unit:
            continue
        rows.append(obj)
        if len(rows) >= bounded:
            break
    rows.reverse()
    return rows


class KukuiHttpRouter:
    """Asyncio HTTP/1.1 keep-alive server handler and route dispatcher for KukuiDisplayAgent."""

    def __init__(
        self,
        agent: Any,
        *,
        logger: logging.Logger,
        query_recent_logs: Callable[..., list[dict[str, Any]]] | None = None,
        arbiter_valid_states: set[str] | frozenset[str] = frozenset({"OFF", "STANDBY", "ACTIVE"}),
        api_version: int = KUKUI_API_VERSION,
        max_json_body_bytes: int = MAX_JSON_BODY_BYTES,
        max_keepalive_requests: int = MAX_KEEPALIVE_REQUESTS,
    ) -> None:
        self.agent = agent
        self.logger = logger
        self.query_recent_logs = query_recent_logs
        self.arbiter_valid_states = arbiter_valid_states
        self.api_version = api_version
        self.max_json_body_bytes = max_json_body_bytes
        self.max_keepalive_requests = max_keepalive_requests

    def api_error(self, code: int, error_code: str, message: str) -> tuple[int, dict[str, Any]]:
        return (
            code,
            {
                "ok": False,
                "api_version": self.api_version,
                "error_code": error_code,
                "error": message,
            },
        )

    def api_schema_payload(self) -> dict[str, Any]:
        sock_path = getattr(self.agent, "unix_socket_path", None)
        return {
            "ok": True,
            "api_version": self.api_version,
            "schema": "kukui.api/1",
            "service": "kukui-display-agent",
            "prefix": "/api/v1",
            "legacy_aliases_supported": True,
            "transports": {
                "tcp": "127.0.0.1:10710",
                "unix": str(sock_path) if sock_path else None,
            },
            "headers": {
                "request": ["X-Kukui-Client", "X-Correlation-Id"],
                "response": ["X-Kukui-Api-Version", "X-Correlation-Id", "Cache-Control"],
            },
            "endpoints": {
                "GET": [
                    "/api/v1/health",
                    "/api/v1/schema",
                    "/api/v1/dashboard",
                    "/api/v1/lock-screen-view-model",
                    "/api/v1/diagnostic-snapshot",
                    "/api/v1/display/arbiter",
                    "/api/v1/voice/context",
                    "/api/v1/voice/config",
                    "/api/v1/voice/events",
                    "/api/v1/metrics/prometheus",
                    "/api/v1/logs/recent",
                    "/api/v1/logs/level",
                    "/api/v1/events/stream",
                    "/api/v1/eval/traces",
                    "/api/v1/faults",
                    "/api/v1/ui/card",
                ],
                "POST": [
                    "/api/v1/logs/level",
                    "/api/v1/display/power-key",
                    "/api/v1/eval/traces/config",
                    "/api/v1/eval/traces/forget-last",
                    "/api/v1/dashboard/action",
                    "/api/v1/display/state",
                    "/api/v1/display/wake",
                    "/api/v1/display/standby",
                    "/api/v1/display/off",
                    "/api/v1/refresh",
                    "/api/v1/voice/event",
                    "/api/v1/voice/cue",
                    "/api/v1/voice/action",
                    "/api/v1/voice/feedback",
                    "/api/v1/voice/playback/stop",
                    "/api/v1/voice/barge-in",
                    "/api/v1/voice/pause",
                    "/api/v1/voice/resume",
                    "/api/v1/voice/processing/start",
                    "/api/v1/voice/processing/stop",
                    "/api/v1/voice/config",
                    "/api/v1/voice/config/apply",
                    "/api/v1/voice/preview",
                    "/api/v1/voice/audio/mute/toggle",
                    "/api/v1/voice/audio/night/toggle",
                    "/api/v1/voice/audio/volume/down",
                    "/api/v1/voice/audio/volume/up",
                    "/api/v1/ui/card",
                    "/api/v1/ui/card/dismiss",
                    "/api/v1/ui/card/action",
                    "/api/v1/ui/home",
                ],
            },
            "voice_event_fields": [
                "source",
                "phase",
                "status",
                "summary",
                "detail",
                "transcript",
                "is_final",
                "corr_id",
                "emitted_ns",
                "playback_id",
                "capture_reason",
                "request_cue",
            ],
        }

    async def read_json_body(
        self,
        reader: asyncio.StreamReader,
        headers: dict[str, str],
        *,
        require_json_ct: bool = False,
    ) -> tuple[dict[str, Any] | None, tuple[int, dict[str, Any]] | None]:
        if "origin" in headers:
            return None, self.api_error(403, "browser_origin_forbidden", "only native local callers are allowed")
        if require_json_ct:
            ct = headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if ct != "application/json":
                return None, self.api_error(403, "content_type_required", "Content-Type application/json required")
        raw_len = headers.get("content-length", "").strip()
        if not raw_len:
            return {}, None
        try:
            length = int(raw_len)
        except ValueError:
            return None, self.api_error(400, "invalid_content_length", "invalid Content-Length header")
        if length < 0:
            return None, self.api_error(400, "invalid_content_length", "negative Content-Length")
        if length > self.max_json_body_bytes:
            return None, self.api_error(413, "payload_too_large", f"payload exceeds {self.max_json_body_bytes} bytes")
        if length == 0:
            return {}, None
        raw = await asyncio.wait_for(reader.readexactly(length), 2)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, self.api_error(400, "invalid_json", "invalid json")
        if not isinstance(parsed, dict):
            return None, self.api_error(400, "invalid_json", "json body must be an object")
        return parsed, None

    async def _handle_get(self, path: str, parsed_uri: Any) -> tuple[int, Any]:
        agent = self.agent
        if path == "/health":
            sock_path = getattr(agent, "unix_socket_path", None)
            sock_active = bool(sock_path and getattr(agent, "_unix_server", None) is not None)
            return 200, {
                "ok": True,
                "service": "kukui-display-agent",
                "ready": True,
                "unix_socket": str(sock_path) if sock_active else None,
                "status": agent._status_with_voice_event(agent.current_status),
            }
        if path == "/schema":
            return 200, self.api_schema_payload()
        if path == "/dashboard":
            if agent.dashboard is None:
                return self.api_error(404, "dashboard_not_configured", "dashboard not configured")
            return 200, agent.dashboard.document()
        if path == "/voice/config":
            return 200, agent.voice_settings_snapshot()
        if path == "/voice/events":
            return 200, {"ok": True, "events": list(agent.voice_events)}
        if path == "/lock-screen-view-model":
            return 200, {"ok": True, "lock_screen_view_model": agent.lock_screen_view_model_payload()}
        if path == "/diagnostic-snapshot":
            return 200, {"ok": True, "snapshot": agent.diagnostic_snapshot()}
        if path == "/voice/context":
            return 200, agent.voice_context_snapshot()
        if path == "/metrics/prometheus":
            return 200, diagnostic_snapshot_prometheus(agent.diagnostic_snapshot())
        if path == "/display/arbiter":
            return 200, {"ok": True, "arbiter": agent._arbiter_snapshot()}
        if path == "/logs/level":
            cur_lvl = logging.getLogger().level
            return 200, {"ok": True, "level": logging.getLevelName(cur_lvl), "debug": cur_lvl <= logging.DEBUG}
        if path == "/eval/traces":
            qs = parse_qs(parsed_uri.query)
            include_text = (qs.get("include_text") or ["0"])[0] in {"1", "true", "yes"}
            try:
                limit = int((qs.get("limit") or ["50"])[0])
            except ValueError:
                limit = 50
            return 200, agent.eval_traces.snapshot(include_text=include_text, limit=limit)
        if path == "/ui/card":
            get_card = getattr(agent, "get_ui_card", None)
            card = get_card() if callable(get_card) else None
            return 200, {"ok": True, "card": card}
        if path == "/faults":
            qs = parse_qs(parsed_uri.query)
            unit = (qs.get("unit") or [""])[0] or None
            try:
                limit = int((qs.get("limit") or ["20"])[0])
            except ValueError:
                limit = 20
            fault_path = getattr(agent, "faults_path", Path(agent.state_dir) / "faults.jsonl")
            rows = await asyncio.to_thread(read_faults_tail, Path(fault_path), limit=limit, unit=unit)
            return 200, {"ok": True, "count": len(rows), "path": str(fault_path), "faults": rows}
        if path == "/logs/recent":
            if self.query_recent_logs is None:
                return self.api_error(503, "logctl_unavailable", "kukui_logctl unavailable")
            qs = parse_qs(parsed_uri.query)
            svc = (qs.get("svc") or [""])[0] or None
            corr = (qs.get("corr_id") or [""])[0] or None
            since = (qs.get("since") or ["30 minutes ago"])[0]
            try:
                prio = int((qs.get("prio") or ["6"])[0])
            except ValueError:
                prio = 6
            try:
                limit = int((qs.get("limit") or ["50"])[0])
            except ValueError:
                limit = 50
            limit = max(1, min(limit, 200))
            try:
                rows = await asyncio.to_thread(
                    self.query_recent_logs,
                    service=svc,
                    max_priority=prio,
                    corr_id=corr,
                    since=since,
                    limit=limit,
                )
                return 200, {"ok": True, "count": len(rows), "logs": rows}
            except Exception as exc:
                return self.api_error(500, "log_query_failed", type(exc).__name__)
        return self.api_error(404, "not_found", "not found")

    async def _handle_post(
        self,
        path: str,
        payload: dict[str, Any],
        corr_id: str,
    ) -> tuple[int, Any, str]:
        agent = self.agent
        if path == "/dashboard/action":
            if agent.dashboard is None:
                return *self.api_error(404, "dashboard_not_configured", "dashboard not configured"), corr_id
            if not payload:
                return *self.api_error(400, "invalid_action_request", "empty action payload"), corr_id
            code, body = await agent.dashboard.handle_action(payload)
            return code, body, corr_id

        if path == "/eval/traces/config":
            try:
                cfg = agent.eval_traces.set_config(
                    enabled=payload.get("enabled") if "enabled" in payload else None,
                    mode=str(payload["mode"]) if "mode" in payload else None,
                )
                return 200, {"ok": True, "config": cfg}, corr_id
            except ValueError as err:
                return *self.api_error(400, "invalid_eval_config", str(err)), corr_id

        if path == "/eval/traces/forget-last":
            forget_fn = getattr(agent.eval_traces, "forget_last", None)
            removed = bool(forget_fn()) if callable(forget_fn) else False
            return 200, {"ok": True, "removed": removed}, corr_id

        if path == "/ui/card":
            set_fn = getattr(agent, "set_ui_card", None)
            if not callable(set_fn):
                return *self.api_error(501, "ui_card_unsupported", "ui card unsupported"), corr_id
            code, body = await set_fn(payload)
            return code, body, corr_id

        if path == "/ui/card/dismiss":
            dismiss_fn = getattr(agent, "dismiss_ui_card", None)
            if not callable(dismiss_fn):
                return *self.api_error(501, "ui_card_unsupported", "ui card unsupported"), corr_id
            code, body = await dismiss_fn()
            return code, body, corr_id

        if path == "/ui/home":
            dismiss_fn = getattr(agent, "dismiss_ui_card", None)
            if callable(dismiss_fn):
                await dismiss_fn()
            go_home_fn = getattr(agent, "go_home", None)
            if callable(go_home_fn):
                await go_home_fn()
            else:
                with contextlib.suppress(TimeoutError, OSError):
                    proc = await asyncio.create_subprocess_exec(
                        "gapplication",
                        "action",
                        "io.github.tinnci.HaShell",
                        "show-overlay",
                        "'none'",
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
            return 200, {"ok": True, "action": "home"}, corr_id

        if path == "/ui/card/action":
            act_fn = getattr(agent, "execute_ui_card_action", None)
            if not callable(act_fn):
                return *self.api_error(501, "ui_card_unsupported", "ui card unsupported"), corr_id
            code, body = await act_fn(payload)
            return code, body, corr_id

        if path == "/display/power-key":
            act = str(payload.get("action") or "single").strip().lower()
            if act not in {"single", "double"}:
                return *self.api_error(400, "invalid_power_key_action", "action must be single or double"), corr_id
            return 200, await agent.handle_power_key_action(act, reason="http_power_key"), corr_id

        if path == "/logs/level":
            raw_lvl = str(payload.get("level") or "").strip().upper()
            if raw_lvl == "TOGGLE":
                lvl_name = agent._toggle_debug_logging(reason="http_api")
            elif raw_lvl in VALID_LOG_LEVELS:
                lvl_name = agent._set_log_level(VALID_LOG_LEVELS[raw_lvl], reason="http_api")
            else:
                return (
                    *self.api_error(
                        400,
                        "invalid_log_level",
                        "level must be DEBUG, INFO, WARNING, ERROR, or toggle",
                    ),
                    corr_id,
                )
            return (
                200,
                {"ok": True, "level": lvl_name, "debug": logging.getLogger().level <= logging.DEBUG},
                corr_id,
            )

        if path in {"/display/wake", "/display/standby", "/display/off", "/display/state"}:
            target_map = {"/display/wake": "ACTIVE", "/display/standby": "STANDBY", "/display/off": "OFF"}
            target = target_map.get(path) or str(payload.get("state") or "STANDBY").strip().upper()
            if target not in self.arbiter_valid_states:
                return *self.api_error(400, "invalid_display_state", f"invalid state: {target}"), corr_id
            source = str(payload.get("source") or "REMOTE_HA").strip().upper()
            reason = str(payload.get("reason") or path.lstrip("/").replace("/", "_"))
            force_req = bool(payload.get("force", False))
            conf = float(payload.get("confidence", 1.0))
            tta = int(payload.get("tta_passes", 1))
            vp6_meta = payload.get("vp6_meta") if isinstance(payload.get("vp6_meta"), dict) else None
            try:
                body = await agent.apply_display_state(
                    source,
                    target,
                    reason=reason,
                    confidence=conf,
                    tta_passes=tta,
                    force=force_req,
                    vp6_meta=vp6_meta,
                )
                return 200, body, corr_id
            except ValueError as err:
                return *self.api_error(400, "invalid_display_request", str(err)), corr_id

        if path == "/refresh":
            agent.force_refresh.set()
            return 200, {"ok": True}, corr_id

        if path == "/voice/event":
            if corr_id and not payload.get("corr_id"):
                payload["corr_id"] = corr_id
            elif payload.get("corr_id") and not corr_id:
                corr_id = str(payload["corr_id"]).strip()[:32]
            bg_tasks = getattr(agent, "_http_bg_tasks", None)
            if bg_tasks is None:
                bg_tasks = set()
                with contextlib.suppress(Exception):
                    agent._http_bg_tasks = bg_tasks
            if str(payload.get("phase") or "") == "playback_started" and hasattr(agent, "_stop_feedback_and_cues"):
                t1 = asyncio.create_task(agent._stop_feedback_and_cues())
                bg_tasks.add(t1)
                t1.add_done_callback(bg_tasks.discard)
            req_cue = str(payload.get("request_cue") or "").strip()
            ev = agent._set_voice_event(payload)
            if req_cue:
                t2 = asyncio.create_task(agent.play_voice_cue({"cue": req_cue}))
                bg_tasks.add(t2)
                t2.add_done_callback(bg_tasks.discard)
            return 200, {"ok": True, "event": ev, "cue_scheduled": req_cue or None}, corr_id

        payload_routes: dict[str, Callable[[dict[str, Any]], Awaitable[tuple[int, dict[str, Any]]]]] = {
            "/voice/cue": agent.play_voice_cue,
            "/voice/action": agent.handle_voice_action,
            "/voice/feedback": agent.play_voice_feedback,
            "/voice/playback/stop": agent.stop_voice_playback,
            "/voice/barge-in": agent.handle_barge_in,
            "/voice/pause": agent.pause_voice,
            "/voice/config": agent.update_voice_config,
            "/voice/preview": agent.preview_voice_audio,
        }
        if path in payload_routes:
            code, body = await payload_routes[path](payload)
            return code, body, corr_id

        noarg_routes: dict[str, Callable[[], Awaitable[tuple[int, dict[str, Any]]]]] = {
            "/voice/resume": agent.resume_voice,
            "/voice/processing/start": agent.start_processing_loop,
            "/voice/processing/stop": agent.stop_processing_loop,
            "/voice/audio/mute/toggle": lambda: agent.toggle_audio_setting("audio_muted"),
            "/voice/audio/night/toggle": lambda: agent.toggle_audio_setting("night_mode"),
            "/voice/audio/volume/down": lambda: agent.adjust_audio_volume(-0.05),
            "/voice/audio/volume/up": lambda: agent.adjust_audio_volume(0.05),
        }
        if path in noarg_routes:
            code, body = await noarg_routes[path]()
            return code, body, corr_id

        if path == "/voice/config/apply":
            result = await agent.apply_voice_config()
            return (200 if result.get("ok") else 500), result, corr_id

        return *self.api_error(404, "not_found", "not found"), corr_id

    async def handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            for req_idx in range(self.max_keepalive_requests):
                timeout_s = 2.0 if req_idx == 0 else 15.0
                request_bytes = await asyncio.wait_for(reader.readline(), timeout_s)
                if not request_bytes:
                    break
                request_line = request_bytes.decode(errors="replace").strip()
                if not request_line:
                    break
                headers: dict[str, str] = {}
                while line := await asyncio.wait_for(reader.readline(), 2):
                    if line in {b"\r\n", b"\n"}:
                        break
                    decoded = line.decode(errors="replace").strip()
                    if ":" in decoded:
                        name, value = decoded.split(":", 1)
                        headers[name.lower()] = value.strip()
                parts = request_line.split(" ", 2)
                if len(parts) != 3:
                    break
                method, target_uri, proto = parts
                parsed_uri = urlsplit(target_uri)
                path = parsed_uri.path
                if path.startswith("/api/v1/"):
                    path = path[7:]
                corr_id = str(headers.get("x-correlation-id") or "").strip()[:32]
                conn_hdr = headers.get("connection", "").strip().lower()
                keep_alive = (proto == "HTTP/1.1" and conn_hdr != "close") or conn_hdr == "keep-alive"
                force_close = False

                if method == "GET" and path == "/events/stream":
                    initial = self.agent._sse_initial_status_payload() if hasattr(self.agent, "_sse_initial_status_payload") else {
                        "phase": str((self.agent.voice_event or {}).get("phase") or ""),
                        "active": voice_event_is_active(self.agent.voice_event),
                        "corr_id": str((self.agent.voice_event or {}).get("corr_id") or ""),
                    }
                    await self.agent.sse_hub.serve_stream(
                        reader,
                        writer,
                        api_version=self.api_version,
                        initial_data=initial,
                    )
                    return

                if method == "GET":
                    code, body = await self._handle_get(path, parsed_uri)
                elif method == "POST":
                    payload, err_resp = await self.read_json_body(
                        reader,
                        headers,
                        require_json_ct=(path == "/dashboard/action"),
                    )
                    if err_resp is not None:
                        force_close = True
                        code, body = err_resp
                    else:
                        code, body, corr_id = await self._handle_post(path, payload or {}, corr_id)
                else:
                    code, body = self.api_error(405, "method_not_allowed", "method not allowed")

                is_prometheus = isinstance(body, str)
                if not is_prometheus and isinstance(body, dict) and "api_version" not in body:
                    body = {"api_version": self.api_version, **body}
                payload_bytes = body.encode() if is_prometheus else json.dumps(body, ensure_ascii=False).encode()
                reason = "OK" if 200 <= code < 300 else "Error"
                close_conn = force_close or (not keep_alive) or (req_idx + 1 >= self.max_keepalive_requests)
                resp_headers = [
                    f"HTTP/1.1 {code} {reason}",
                    f"Content-Type: {'text/plain; version=0.0.4' if is_prometheus else 'application/json'}",
                    f"Content-Length: {len(payload_bytes)}",
                    f"X-Kukui-Api-Version: {self.api_version}",
                    "Cache-Control: no-store",
                ]
                if corr_id:
                    resp_headers.append(f"X-Correlation-Id: {corr_id}")
                resp_headers.append(f"Connection: {'close' if close_conn else 'keep-alive'}")
                client_hdr = str(headers.get("x-kukui-client") or "")[:32]
                http_fields: dict[str, Any] = {
                    "method": method,
                    "path": path,
                    "status": code,
                    "client": client_hdr,
                }
                http_extra: dict[str, Any] = {"fields": http_fields}
                if corr_id:
                    http_extra["corr_id"] = corr_id
                if code >= 400:
                    if isinstance(body, dict) and body.get("error_code"):
                        http_fields["error_code"] = str(body["error_code"])
                    http_extra["event"] = "http_error"
                    self.logger.warning("%s %s -> %d", method, path, code, extra=http_extra)
                else:
                    http_extra["event"] = "http_request"
                    self.logger.debug("%s %s -> %d", method, path, code, extra=http_extra)
                writer.write(("\r\n".join(resp_headers) + "\r\n\r\n").encode() + payload_bytes)
                await writer.drain()
                if close_conn:
                    break
        except (ValueError, TimeoutError, asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
