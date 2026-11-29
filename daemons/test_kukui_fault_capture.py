#!/usr/bin/env python3
"""Unit tests for kukui_fault_capture.py and kukui_logctl faults subcommand."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading

DAEMONS_DIR = Path(__file__).resolve().parents[1] / "daemons"
sys.path.insert(0, str(DAEMONS_DIR))

import kukui_fault_capture  # noqa: E402
import kukui_logctl  # noqa: E402


def test_redaction_and_bounded_jsonl() -> None:
    raw = 'Authorization: Bearer secret_token_123 {"transcript":"关闭客厅灯","response":"好的"} sk-proj-99999999'
    red = kukui_fault_capture.redact_fault_text(raw)
    assert "secret_token_123" not in red
    assert "关闭客厅灯" not in red
    assert "好的" not in red
    assert "sk-proj-99999999" not in red
    assert "[REDACTED]" in red
    assert "[TOKEN]" in red

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "faults.jsonl"
        for idx in range(30):
            kukui_fault_capture.append_bounded_jsonl(
                out,
                {"ts": str(idx), "unit": "vp6-vad-proxy.service", "pad": "x" * 300},
                max_bytes=4096,
            )
        assert out.stat().st_size <= 4096
        rows = kukui_logctl.query_faults(path=out, limit=50)
        assert rows[-1]["ts"] == "29"
        assert int(rows[0]["ts"]) > 0


def test_offdevice_syslog_and_webhook_forwarding() -> None:
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_sock.bind(("127.0.0.1", 0))
    udp_sock.settimeout(2.0)
    udp_port = udp_sock.getsockname()[1]

    received_http: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            received_http.append(json.loads(self.rfile.read(ln).decode("utf-8")))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_args):
            return

    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    try:
        entry = {"ts": "2026-11-29T18:00:00+08:00", "unit": "wyoming-satellite.service", "lines": []}
        res = kukui_fault_capture.forward_fault_offdevice(
            entry,
            {
                "KUKUI_REMOTE_SYSLOG_HOST": "127.0.0.1",
                "KUKUI_REMOTE_SYSLOG_PORT": str(udp_port),
                "KUKUI_REMOTE_LOG_URL": f"http://127.0.0.1:{httpd.server_port}/faults",
            },
        )
        assert res == {"syslog": True, "webhook": True}
        dgram, _ = udp_sock.recvfrom(4096)
        assert b"wyoming-satellite.service" in dgram
        assert len(received_http) == 1
        assert received_http[0]["unit"] == "wyoming-satellite.service"
    finally:
        httpd.shutdown()
        httpd.server_close()
        udp_sock.close()


def main() -> None:
    test_redaction_and_bounded_jsonl()
    test_offdevice_syslog_and_webhook_forwarding()
    print("ALL FAULT CAPTURE TESTS PASSED!")


if __name__ == "__main__":
    main()
