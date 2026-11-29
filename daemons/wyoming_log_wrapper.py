#!/usr/bin/env python3
"""Launcher wrapper for wyoming_satellite: structured logging, SIGUSR2 toggle, and in-process HTTP keep-alive hooks."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from pathlib import Path
import runpy
import signal
import sys
import time
from typing import Any, Optional, Union
from urllib.parse import urlsplit
import uuid

OPT_DIR = Path("/opt/mtk-apu")
if OPT_DIR.is_dir() and str(OPT_DIR) not in sys.path:
    sys.path.insert(0, str(OPT_DIR))

try:
    from structured_log import configure_logging
except ImportError:  # pragma: no cover
    configure_logging = None

_LEVEL_MAP = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def _resolve_startup_level(argv: list[str]) -> tuple[int, bool]:
    debug_flag = "--debug" in argv
    if debug_flag:
        return logging.DEBUG, True
    raw = os.environ.get("WYOMING_LOG_LEVEL") or os.environ.get("KUKUI_LOG_LEVEL") or "INFO"
    return _LEVEL_MAP.get(raw.strip().upper(), logging.INFO), False


def build_voice_event_payload(kind: str, text: str = "") -> dict[str, object]:
    """Mirror voice-event.py payload normalization without writing raw text to logs."""
    summary = ""
    transcript = ""
    response = ""
    is_final = False
    if kind == "transcript":
        cleaned = " ".join(text.strip().split())
        if cleaned:
            kind = "thinking"
            transcript = cleaned[:120]
            summary = transcript
            is_final = True
        else:
            kind = "no_input"
    elif kind == "synthesize":
        cleaned = " ".join(text.strip().split())
        kind = "speaking"
        if cleaned:
            response = cleaned[:240]
            summary = response
    elif kind == "error":
        kind = "no_input" if text.strip() == "No text recognized" else "error"
    payload: dict[str, object] = {"source": "satellite", "phase": kind, "status": "ok"}
    if summary:
        payload["summary"] = summary
    if transcript:
        payload["transcript"] = transcript
        payload["is_final"] = is_final
    if response:
        payload["response"] = response
    return payload


class _AgentKeepAliveClient:
    """Minimal asyncio HTTP/1.1 keep-alive client for Kukui local agent."""

    def __init__(self, base_url: str | None = None, *, timeout: float = 0.25) -> None:
        raw = base_url or os.environ.get("KUKUI_AGENT_URL") or os.environ.get("AGENT_BASE_URL") or "http://127.0.0.1:10710"
        parsed = urlsplit(raw)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = int(parsed.port or 10710)
        self.prefix = parsed.path.rstrip("/")
        self.timeout = timeout
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._lock = asyncio.Lock()

    def _close_locked(self) -> None:
        if self._writer is not None:
            with contextlib.suppress(Exception):
                self._writer.close()
        self._reader = None
        self._writer = None

    async def _send_once(
        self,
        path: str,
        body_bytes: bytes,
        headers: dict[str, str],
    ) -> tuple[int, str]:
        if self._reader is None or self._writer is None or self._writer.is_closing():
            self._close_locked()
            self._reader, self._writer = await asyncio.wait_for(
                asyncio.open_connection(self.host, self.port),
                self.timeout,
            )
        assert self._reader is not None and self._writer is not None
        full_path = f"{self.prefix}{path}" if self.prefix else path
        req_lines = [
            f"POST {full_path} HTTP/1.1",
            f"Host: {self.host}:{self.port}",
            f"Content-Length: {len(body_bytes)}",
            "Connection: keep-alive",
        ]
        for k, v in headers.items():
            req_lines.append(f"{k}: {v}")
        raw_req = ("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8") + body_bytes
        self._writer.write(raw_req)
        await asyncio.wait_for(self._writer.drain(), self.timeout)

        status_line = await asyncio.wait_for(self._reader.readline(), self.timeout)
        if not status_line:
            raise ConnectionError("EOF from agent")
        parts = status_line.decode("ascii", "replace").strip().split(" ", 2)
        if len(parts) < 2 or not parts[1].isdigit():
            raise ValueError(f"bad HTTP status line: {parts!r}")
        status_code = int(parts[1])

        content_len = 0
        close_after = False
        while True:
            hdr = await asyncio.wait_for(self._reader.readline(), self.timeout)
            if not hdr or hdr in {b"\r\n", b"\n"}:
                break
            decoded = hdr.decode("ascii", "replace").strip()
            if ":" in decoded:
                name, val = decoded.split(":", 1)
                low = name.strip().lower()
                if low == "content-length":
                    with contextlib.suppress(ValueError):
                        content_len = max(0, int(val.strip()))
                elif low == "connection" and val.strip().lower() == "close":
                    close_after = True

        if content_len > 0:
            await asyncio.wait_for(self._reader.readexactly(content_len), self.timeout)
        if close_after:
            self._close_locked()
        return status_code, f"http_{status_code}"

    async def post_json(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        corr_id: str = "",
    ) -> tuple[bool, str, float]:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else b""
        headers = {"X-Kukui-Client": "wyoming-satellite"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if corr_id:
            headers["X-Correlation-Id"] = corr_id

        t0 = time.monotonic()
        async with self._lock:
            for attempt in range(2):
                try:
                    code, detail = await self._send_once(path, body_bytes, headers)
                    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    return (200 <= code < 300), detail, latency_ms
                except Exception as exc:
                    self._close_locked()
                    if attempt == 0:
                        continue
                    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    return False, str(exc) or type(exc).__name__, latency_ms
        return False, "unreachable", round((time.monotonic() - t0) * 1000.0, 2)


class _InprocHookDispatcher:
    """In-process replacement for voice-event.py and wake-display.sh hook subprocesses."""

    def __init__(self, logger: logging.Logger, orig_runner: Any) -> None:
        self.logger = logger
        self.orig_runner = orig_runner
        self._client: _AgentKeepAliveClient | None = None
        self._corr_id: str = ""
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._corr_path = Path(os.environ.get("XDG_RUNTIME_DIR", "/run/user/10000")) / "kukui-display" / "voice-corr-id"

    def _get_client(self) -> _AgentKeepAliveClient:
        if self._client is None:
            self._client = _AgentKeepAliveClient()
        return self._client

    def _resolve_corr_id(self, kind: str) -> str:
        if kind != "listening" and self._corr_id:
            return self._corr_id
        cid = uuid.uuid4().hex[:8]
        self._corr_id = cid
        with contextlib.suppress(OSError):
            self._corr_path.parent.mkdir(parents=True, exist_ok=True)
            self._corr_path.write_text(cid, encoding="utf-8")
        return cid

    async def _fallback_script(self, script_name: str, arg: str, *, wait: bool) -> None:
        base_dir = Path(__file__).resolve().parent
        # Fall back to standard wyoming_satellite dir when running from /opt/mtk-apu in tests.
        if not (base_dir / script_name).exists():
            alt = Path.home() / "wyoming_satellite" / script_name
            if alt.exists():
                base_dir = alt.parent
        script = str(base_dir / script_name)
        proc = await asyncio.create_subprocess_exec(
            "/bin/sh", script, arg,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        if wait:
            await proc.wait()

    async def _wake_display_task(self, corr_id: str) -> None:
        ok, detail, latency_ms = await self._get_client().post_json(
            "/api/v1/display/wake",
            {"source": "LOCAL_VOICE", "reason": "wake_word"},
            corr_id=corr_id,
        )
        if not ok:
            self.logger.warning(
                "wake display request failed (%s)",
                detail,
                extra={
                    "event": "wake_display_failed",
                    "corr_id": corr_id,
                    "fields": {"error": detail, "latency_ms": latency_ms, "inproc": True},
                },
            )

    async def dispatch(
        self,
        command: Optional[list[str]],
        command_input: Optional[Union[str, Any]] = None,
    ) -> None:
        if not command:
            return

        joined = " ".join(command)
        if "wake-display.sh" in joined:
            cid = self._corr_id
            task = asyncio.create_task(self._wake_display_task(cid))
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)
            return

        if "voice-event.py" in joined:
            kind = command[-1]
            text = ""
            if command_input is not None:
                if hasattr(command_input, "event"):
                    text = json.dumps(command_input.event().to_dict(), ensure_ascii=False)
                else:
                    text = str(command_input)
            if kind not in {"listening", "transcript", "synthesize", "error"}:
                text = ""

            payload = build_voice_event_payload(kind, text)
            payload["emitted_ns"] = str(time.monotonic_ns())
            corr_id = self._resolve_corr_id(kind)
            payload["corr_id"] = corr_id
            if kind == "listening":
                payload["capture_reason"] = "follow_up" if text.strip() == "follow_up" else "wake"
            if kind == "idle":
                payload["reason"] = "wake_detector_ready"

            cue = None
            if payload["phase"] == "error":
                cue = "error"
            elif kind == "listening":
                cue = payload.get("capture_reason")
            elif kind == "stt":
                cue = "done"
            if cue is not None:
                payload["request_cue"] = cue

            ok, detail, latency_ms = await self._get_client().post_json(
                "/api/v1/voice/event",
                payload,
                corr_id=corr_id,
            )
            phase = str(payload.get("phase") or kind)
            meta_fields: dict[str, Any] = {
                "kind": kind,
                "phase": phase,
                "transcript_len": len(str(payload.get("transcript") or "")),
                "response_len": len(str(payload.get("response") or "")),
                "cue": str(cue or ""),
                "latency_ms": latency_ms,
                "inproc": True,
            }
            if ok:
                level_fn = self.logger.debug if kind in {"stt", "idle"} else self.logger.info
                level_fn(
                    "voice hook %s -> %s",
                    kind,
                    phase,
                    extra={"event": "voice_hook", "corr_id": corr_id, "fields": meta_fields},
                )
                return

            self.logger.warning(
                "voice hook %s -> %s failed to post to agent",
                kind,
                phase,
                extra={"event": "voice_event_post_failed", "corr_id": corr_id, "fields": {**meta_fields, "error": detail}},
            )
            if payload["phase"] == "error":
                await self._fallback_script("voice-error.sh", "error", wait=True)
            elif cue is not None:
                await self._fallback_script("play-cue.sh", str(cue), wait=False)
            return

        await self.orig_runner(command, command_input)


def _install_inproc_hooks(logger: logging.Logger) -> bool:
    if os.environ.get("WYOMING_INPROC_HOOKS", "1") == "0":
        return False
    try:
        import wyoming_satellite.utils.misc as _misc
        import wyoming_satellite.satellite as _sat
    except ImportError:
        return False

    orig = _misc.run_event_command
    dispatcher = _InprocHookDispatcher(logger, orig)
    _misc.run_event_command = dispatcher.dispatch  # type: ignore[assignment]
    _sat.run_event_command = dispatcher.dispatch  # type: ignore[assignment]
    return True


def main() -> None:
    logger = logging.getLogger("wyoming-satellite")
    level, debug_flag = _resolve_startup_level(sys.argv[1:])
    if configure_logging is not None:
        logger = configure_logging("wyoming-satellite", level=level)
        # Prevent third-party modules calling basicConfig() from overriding our formatter.
        logging.basicConfig = lambda *args, **kwargs: None  # type: ignore[assignment]

        def _toggle_debug(_signum: int, _frame: object) -> None:
            root = logging.getLogger()
            next_level = logging.INFO if root.level <= logging.DEBUG else logging.DEBUG
            root.setLevel(next_level)
            logger.info(
                "log level changed via SIGUSR2",
                extra={
                    "event": "log_level_changed",
                    "fields": {"level": logging.getLevelName(next_level), "reason": "SIGUSR2"},
                },
            )

        if hasattr(signal, "SIGUSR2"):
            signal.signal(signal.SIGUSR2, _toggle_debug)

    inproc_hooks = _install_inproc_hooks(logger)
    logger.info(
        "starting wyoming-satellite",
        extra={
            "event": "startup",
            "fields": {
                "level": logging.getLevelName(level),
                "debug_flag": debug_flag,
                "inproc_hooks": inproc_hooks,
            },
        },
    )

    sys.argv = ["wyoming_satellite", *sys.argv[1:]]
    runpy.run_module("wyoming_satellite", run_name="__main__")


if __name__ == "__main__":
    main()
