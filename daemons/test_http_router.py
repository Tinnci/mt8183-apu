#!/usr/bin/env python3
"""Unit tests for http_router.py (routes, validation, UDS+TCP connection handling, /faults)."""
from __future__ import annotations

import asyncio
from collections import deque
import json
import logging
from pathlib import Path
import sys
import tempfile
import types

DAEMONS_DIR = Path(__file__).resolve().parents[1] / "daemons"
sys.path.insert(0, str(DAEMONS_DIR))

if "prometheus_metrics" not in sys.modules:
    stub_prom = types.ModuleType("prometheus_metrics")
    stub_prom.diagnostic_snapshot_prometheus = lambda _snap: "# TYPE kukui_up gauge\nkukui_up 1\n"
    sys.modules["prometheus_metrics"] = stub_prom

if "voice_activity" not in sys.modules:
    stub_va = types.ModuleType("voice_activity")
    stub_va.voice_event_is_active = lambda ev, current_ms=None: bool(ev)
    sys.modules["voice_activity"] = stub_va

from http_router import KukuiHttpRouter  # noqa: E402


class _FakeAgent:
    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.faults_path = state_dir / "faults.jsonl"
        self.unix_socket_path = state_dir / "agent.sock"
        self._unix_server = object()
        self.current_status = {"system": {"status": "ok"}}
        self.voice_event = {"phase": "idle"}
        self.voice_events: deque[dict] = deque(maxlen=8)
        self.dashboard = None
        self.force_refresh = asyncio.Event()

    def _status_with_voice_event(self, status: dict) -> dict:
        return status

    def diagnostic_snapshot(self) -> dict:
        return {"ok": True}

    def voice_settings_snapshot(self) -> dict:
        return {"ok": True}

    def voice_context_snapshot(self) -> dict:
        return {"ok": True}

    def lock_screen_view_model_payload(self) -> dict:
        return {"available": False}

    def _arbiter_snapshot(self) -> dict:
        return {"state": "STANDBY"}

    def _set_voice_event(self, payload: dict) -> dict:
        self.voice_event = dict(payload)
        return self.voice_event

    async def play_voice_cue(self, payload: dict) -> tuple[int, dict]:
        return 200, {"ok": True, "cue": payload.get("cue")}


async def _send_raw_unix(sock_path: Path, req: str) -> tuple[int, dict]:
    reader, writer = await asyncio.open_unix_connection(str(sock_path))
    try:
        writer.write(req.encode("utf-8"))
        await writer.drain()
        status_line = await reader.readline()
        code = int(status_line.decode().split()[1])
        clen = 0
        while line := await reader.readline():
            if line in {b"\r\n", b"\n"}:
                break
            if line.lower().startswith(b"content-length:"):
                clen = int(line.split(b":", 1)[1].strip())
        body = json.loads((await reader.readexactly(clen)).decode("utf-8")) if clen else {}
        return code, body
    finally:
        writer.close()
        await writer.wait_closed()


def test_http_router_unix_socket_and_faults() -> None:
    async def _run() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            fault_rows = [
                {"ts": "2026-11-29T10:00:00+08:00", "unit": "wyoming-satellite.service", "lines": []},
                {"ts": "2026-11-29T10:05:00+08:00", "unit": "vp6-vad-proxy.service", "lines": []},
            ]
            (state_dir / "faults.jsonl").write_text(
                "\n".join(json.dumps(r) for r in fault_rows) + "\n", encoding="utf-8"
            )
            agent = _FakeAgent(state_dir)
            router = KukuiHttpRouter(agent, logger=logging.getLogger("test-router"))
            sock = state_dir / "agent.sock"
            server = await asyncio.start_unix_server(router.handle_connection, path=str(sock))
            async with server:
                code, health = await _send_raw_unix(
                    sock,
                    "GET /api/v1/health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                )
                assert code == 200
                assert health["unix_socket"] == str(sock)
                assert health["api_version"] == 1

                code, schema = await _send_raw_unix(
                    sock,
                    "GET /api/v1/schema HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                )
                assert code == 200
                assert "/api/v1/faults" in schema["endpoints"]["GET"]

                code, faults = await _send_raw_unix(
                    sock,
                    "GET /api/v1/faults?unit=vp6-vad-proxy.service HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                )
                assert code == 200
                assert faults["count"] == 1
                assert faults["faults"][0]["unit"] == "vp6-vad-proxy.service"

                # Browser Origin forbidden check
                code, err = await _send_raw_unix(
                    sock,
                    "POST /api/v1/refresh HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                )
                assert code == 403
                assert err["error_code"] == "browser_origin_forbidden"

    asyncio.run(_run())


def main() -> None:
    test_http_router_unix_socket_and_faults()
    print("ALL HTTP ROUTER TESTS PASSED!")


if __name__ == "__main__":
    main()
