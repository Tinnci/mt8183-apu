#!/usr/bin/env python3
"""Unit tests for daemons/kukui_logctl.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kukui_logctl  # noqa: E402


def test_normalize_and_filter() -> None:
    sample_lines = [
        json.dumps({
            "__REALTIME_TIMESTAMP": "1795929000000000",
            "PRIORITY": "6",
            "_SYSTEMD_USER_UNIT": "vp6-proximity.service",
            "MESSAGE": json.dumps({
                "svc": "vp6-proximity",
                "lvl": "INFO",
                "event": "near_wake",
                "corr_id": "deadbeef",
                "msg": "woke display",
                "fields": {"conf": 0.91},
            }),
        }),
        json.dumps({
            "__REALTIME_TIMESTAMP": "1795929001000000",
            "PRIORITY": "4",
            "SYSLOG_IDENTIFIER": "ha-shell",
            "MESSAGE": '<4>{"svc":"ha-shell","lvl":"WARNING","domain":"Gtk","event":"log","corr_id":"deadbeef","msg":"snapshot warn"}',
        }),
        json.dumps({
            "__REALTIME_TIMESTAMP": "1795929002000000",
            "PRIORITY": "3",
            "CONTAINER_NAME": "homeassistant",
            "MESSAGE": "2026-11-29 17:02:44.873+08:00 ERROR (MainThread) [homeassistant] something failed",
        }),
        json.dumps({
            "__REALTIME_TIMESTAMP": "1795929003000000",
            "PRIORITY": "3",
            "CONTAINER_NAME": "doubao-asr",
            "MESSAGE": "INFO:wyoming_doubao_asr.client:Doubao ASR streaming request started",
        }),
        json.dumps({
            "__REALTIME_TIMESTAMP": "1795929004000000",
            "PRIORITY": "3",
            "CONTAINER_NAME": "homeassistant",
            "MESSAGE": "\x1b[33m2026-11-29 17:02:44.873+08:00 WARNING (MainThread) [custom_components.tcl_udp_ac] timeout\x1b[0m",
        }),
    ]

    all_rows = kukui_logctl.query_recent_logs(_journal_lines=sample_lines, max_priority=6)
    assert len(all_rows) == 5
    assert all_rows[0]["svc"] == "vp6-proximity"
    assert all_rows[0]["corr_id"] == "deadbeef"
    assert all_rows[0]["fields"] == {"conf": 0.91}

    assert all_rows[1]["svc"] == "ha-shell"
    assert all_rows[1]["lvl"] == "WARNING"
    assert all_rows[1]["msg"] == "snapshot warn"

    assert all_rows[2]["svc"] == "homeassistant"
    assert all_rows[2]["lvl"] == "ERROR"
    assert all_rows[2]["prio"] == "3"
    assert all_rows[2]["corr_id"] == ""

    assert all_rows[3]["svc"] == "doubao-asr"
    assert all_rows[3]["lvl"] == "INFO"
    assert all_rows[3]["prio"] == "6"

    assert all_rows[4]["svc"] == "homeassistant"
    assert all_rows[4]["lvl"] == "WARNING"
    assert all_rows[4]["prio"] == "4"
    assert "\x1b[" not in all_rows[4]["msg"]

    corr_rows = kukui_logctl.query_recent_logs(_journal_lines=sample_lines, corr_id="deadbeef")
    assert len(corr_rows) == 2

    warn_rows = kukui_logctl.query_recent_logs(_journal_lines=sample_lines, max_priority=4)
    assert [r["svc"] for r in warn_rows] == ["ha-shell", "homeassistant", "homeassistant"]

    err_rows = kukui_logctl.query_recent_logs(_journal_lines=sample_lines, max_priority=3)
    assert len(err_rows) == 1
    assert err_rows[0]["svc"] == "homeassistant"
    assert err_rows[0]["lvl"] == "ERROR"

    assert "ha-shell" in kukui_logctl.SERVICE_MATCHERS
    assert kukui_logctl.SERVICE_MATCHERS["homeassistant"] == ("CONTAINER_NAME", "homeassistant")


def main() -> None:
    test_normalize_and_filter()
    print("ALL KUKUI LOGCTL TESTS PASSED!")


if __name__ == "__main__":
    main()
