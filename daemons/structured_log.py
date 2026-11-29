#!/usr/bin/env python3
"""Stdlib-only structured JSON logger with systemd/journald priority prefixes.

When running under systemd (``JOURNAL_STREAM`` set in environment), lines are
formatted as ``<N>{"svc":...}`` with numeric syslog priority ``N`` so
``systemd-journald`` natively indexes ``PRIORITY`` without emitting duplicate
wall-clock timestamps inside ``MESSAGE``.

When run interactively (no ``JOURNAL_STREAM``), lines include an ISO-8601
local timestamp prefix for human readability while keeping JSON fields intact.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
import sys
import traceback
from typing import Any, Optional
import uuid

SYSLOG_PRIO_MAP: dict[int, int] = {
    logging.CRITICAL: 2,  # LOG_CRIT
    logging.ERROR: 3,     # LOG_ERR
    logging.WARNING: 4,   # LOG_WARNING
    logging.INFO: 6,      # LOG_INFO
    logging.DEBUG: 7,     # LOG_DEBUG
}


def _map_syslog_prio(levelno: int) -> int:
    if levelno >= logging.CRITICAL:
        return 2
    if levelno >= logging.ERROR:
        return 3
    if levelno >= logging.WARNING:
        return 4
    if levelno >= logging.INFO:
        return 6
    return 7


def new_corr_id() -> str:
    """Return an 8-character correlation ID for tracing multi-step events."""
    return uuid.uuid4().hex[:8]


class StructuredJournalFormatter(logging.Formatter):
    """Formats LogRecords as single-line JSON with optional <prio> systemd prefix."""

    def __init__(self, service: str, use_syslog_prefix: Optional[bool] = None) -> None:
        super().__init__()
        self.service = str(service)
        if use_syslog_prefix is None:
            self.use_syslog_prefix = bool(os.environ.get("JOURNAL_STREAM"))
        else:
            self.use_syslog_prefix = bool(use_syslog_prefix)

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "svc": self.service,
            "lvl": record.levelname,
            "event": getattr(record, "event", None) or record.name,
            "msg": record.getMessage(),
        }
        corr_id = getattr(record, "corr_id", None)
        if corr_id:
            payload["corr_id"] = str(corr_id)
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict) and fields:
            payload["fields"] = fields
        if record.exc_info:
            payload["exc"] = "".join(traceback.format_exception(*record.exc_info)).strip()
        elif record.exc_text:
            payload["exc"] = str(record.exc_text).strip()

        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
        if self.use_syslog_prefix:
            return f"<{_map_syslog_prio(record.levelno)}>{line}"
        iso_ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")
        return f"{iso_ts} {line}"


def configure_logging(
    service: str,
    level: int = logging.INFO,
    use_syslog_prefix: Optional[bool] = None,
) -> logging.Logger:
    """Configure root logging with StructuredJournalFormatter and return service logger."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(StructuredJournalFormatter(service, use_syslog_prefix=use_syslog_prefix))
    root.addHandler(handler)
    root.setLevel(level)
    logging.captureWarnings(True)
    return logging.getLogger(service)
