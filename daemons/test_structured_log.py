#!/usr/bin/env python3
"""Unit tests for daemons/structured_log.py."""
from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import structured_log  # noqa: E402


def _capture_emit(service: str, level: int, use_syslog_prefix: bool | None, fn) -> list[str]:
    buf = io.StringIO()
    old_stderr = sys.stderr
    try:
        sys.stderr = buf
        logger = structured_log.configure_logging(
            service,
            level=level,
            use_syslog_prefix=use_syslog_prefix,
        )
        fn(logger)
    finally:
        sys.stderr = old_stderr
    return [line for line in buf.getvalue().splitlines() if line.strip()]


def test_syslog_priority_prefixes() -> None:
    def emit(log: logging.Logger) -> None:
        log.critical("crit")
        log.error("err")
        log.warning("warn")
        log.info("info", extra={"event": "boot", "corr_id": "abc12345", "fields": {"tier": 5}})
        log.debug("dbg")

    lines = _capture_emit("vp6-test", logging.DEBUG, True, emit)
    assert len(lines) == 5, lines
    expected_prios = ["<2>", "<3>", "<4>", "<6>", "<7>"]
    for line, prefix in zip(lines, expected_prios, strict=True):
        assert line.startswith(prefix), f"Expected {prefix!r} prefix in {line!r}"
        obj = json.loads(line[len(prefix):])
        assert obj["svc"] == "vp6-test"
        assert "ts" not in obj

    info_obj = json.loads(lines[3][3:])
    assert info_obj == {
        "svc": "vp6-test",
        "lvl": "INFO",
        "event": "boot",
        "msg": "info",
        "corr_id": "abc12345",
        "fields": {"tier": 5},
    }, info_obj


def test_env_detection_and_interactive_mode() -> None:
    old_js = os.environ.get("JOURNAL_STREAM")
    try:
        os.environ["JOURNAL_STREAM"] = "8:12345"
        lines_js = _capture_emit("svc-a", logging.INFO, None, lambda lg: lg.warning("w1"))
        assert lines_js[0].startswith("<4>{\"svc\":\"svc-a\""), lines_js

        os.environ.pop("JOURNAL_STREAM", None)
        lines_tty = _capture_emit("svc-a", logging.INFO, None, lambda lg: lg.warning("w2"))
        assert not lines_tty[0].startswith("<"), lines_tty
        ts_part, json_part = lines_tty[0].split(" ", 1)
        assert "T" in ts_part, ts_part
        assert json.loads(json_part)["msg"] == "w2"
    finally:
        if old_js is None:
            os.environ.pop("JOURNAL_STREAM", None)
        else:
            os.environ["JOURNAL_STREAM"] = old_js


def test_exception_and_corr_id() -> None:
    def emit(log: logging.Logger) -> None:
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            log.exception("failed step", extra={"event": "step_fail", "corr_id": structured_log.new_corr_id()})

    lines = _capture_emit("svc-b", logging.INFO, True, emit)
    assert len(lines) == 1
    assert lines[0].startswith("<3>")
    obj = json.loads(lines[0][3:])
    assert obj["lvl"] == "ERROR"
    assert obj["event"] == "step_fail"
    assert len(obj["corr_id"]) == 8
    assert "RuntimeError: boom" in obj["exc"]


def main() -> None:
    test_syslog_priority_prefixes()
    test_env_detection_and_interactive_mode()
    test_exception_and_corr_id()
    print("ALL STRUCTURED LOG TESTS PASSED!")


if __name__ == "__main__":
    main()
