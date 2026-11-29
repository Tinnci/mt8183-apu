#!/usr/bin/env python3
"""Read-only unified RAM journald inspector across Edge AI, HA, Docker, and ha-shell."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Optional

SERVICE_MATCHERS: dict[str, tuple[str, str]] = {
    "vp6-proximity": ("_SYSTEMD_USER_UNIT", "vp6-proximity.service"),
    "vp6-vad-proxy": ("_SYSTEMD_USER_UNIT", "vp6-vad-proxy.service"),
    "kukui-display-agent": ("_SYSTEMD_USER_UNIT", "kukui-display-agent.service"),
    "wyoming-satellite": ("_SYSTEMD_USER_UNIT", "wyoming-satellite.service"),
    "ha-shell": ("SYSLOG_IDENTIFIER", "ha-shell"),
    "ha-shell-phoc": ("SYSLOG_IDENTIFIER", "ha-shell-phoc"),
    "homeassistant": ("CONTAINER_NAME", "homeassistant"),
    "mosquitto": ("CONTAINER_NAME", "mosquitto"),
    "matter-server": ("CONTAINER_NAME", "matter-server"),
    "doubao-asr": ("CONTAINER_NAME", "doubao-asr"),
    "wakeword": ("CONTAINER_NAME", "wakeword"),
}

PRIO_TO_LEVEL = {
    "0": "EMERG",
    "1": "ALERT",
    "2": "CRITICAL",
    "3": "ERROR",
    "4": "WARNING",
    "5": "NOTICE",
    "6": "INFO",
    "7": "DEBUG",
}

LEVEL_TO_PRIO = {
    "CRITICAL": "2",
    "ERROR": "3",
    "WARNING": "4",
    "WARN": "4",
    "INFO": "6",
    "DEBUG": "7",
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_PY_LOG_RE = re.compile(r"^(CRITICAL|ERROR|WARNING|WARN|INFO|DEBUG):")
_HA_LOG_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:\d{2})?\s+"
    r"(CRITICAL|ERROR|WARNING|INFO|DEBUG)\b"
)


def _infer_plain_level_and_prio(raw_msg: str, default_prio: str) -> tuple[str, str]:
    """Infer true log level/priority from plain container stderr lines (e.g., Docker journald)."""
    cleaned = _ANSI_RE.sub("", raw_msg).lstrip()
    match = _PY_LOG_RE.match(cleaned) or _HA_LOG_RE.match(cleaned)
    if match:
        lvl = "WARNING" if match.group(1) == "WARN" else match.group(1)
        return lvl, LEVEL_TO_PRIO.get(lvl, default_prio)
    return PRIO_TO_LEVEL.get(default_prio, "INFO"), default_prio


def _decode_message(raw: Any) -> str:
    if isinstance(raw, list):
        try:
            return bytes(int(b) for b in raw).decode("utf-8", errors="replace")
        except (ValueError, TypeError):
            return str(raw)
    if raw is None:
        return ""
    return str(raw)


def _format_ts(realtime_us: Any) -> str:
    try:
        us = int(realtime_us)
        return datetime.fromtimestamp(us / 1_000_000, tz=timezone.utc).astimezone().isoformat(timespec="milliseconds")
    except (TypeError, ValueError):
        return ""


def normalize_journal_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw journalctl JSON entry into a unified structured record."""
    prio = str(entry.get("PRIORITY", "6"))
    raw_msg = _decode_message(entry.get("MESSAGE")).strip()

    default_svc = (
        entry.get("CONTAINER_NAME")
        or str(entry.get("_SYSTEMD_USER_UNIT") or "").removesuffix(".service")
        or str(entry.get("_SYSTEMD_UNIT") or "").removesuffix(".service")
        or entry.get("SYSLOG_IDENTIFIER")
        or "kernel"
    )

    parsed: dict[str, Any] | None = None
    json_candidate = raw_msg
    if len(json_candidate) >= 4 and json_candidate[0] == "<" and json_candidate[2] == ">" and json_candidate[1].isdigit():
        json_candidate = json_candidate[3:]
    if json_candidate.startswith("{") and json_candidate.endswith("}"):
        try:
            obj = json.loads(json_candidate)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = None

    if parsed is not None:
        svc = str(parsed.get("svc") or default_svc)
        lvl = str(parsed.get("lvl") or PRIO_TO_LEVEL.get(prio, "INFO"))
        event = str(parsed.get("event") or parsed.get("domain") or svc)
        corr_id = str(parsed.get("corr_id") or "")
        msg = str(parsed.get("msg") or "")
        fields = parsed.get("fields") if isinstance(parsed.get("fields"), dict) else {}
        if parsed.get("exc") and "exc" not in fields:
            fields = {**fields, "exc": parsed["exc"]}
    else:
        svc = str(default_svc)
        lvl, prio = _infer_plain_level_and_prio(raw_msg, prio)
        event = str(entry.get("SYSLOG_IDENTIFIER") or svc)
        corr_id = ""
        msg = _ANSI_RE.sub("", raw_msg)
        fields = {}

    return {
        "ts": _format_ts(entry.get("__REALTIME_TIMESTAMP")),
        "prio": prio,
        "svc": svc,
        "lvl": lvl,
        "event": event,
        "corr_id": corr_id,
        "msg": msg,
        "fields": fields,
    }


def query_recent_logs(
    *,
    service: Optional[str] = None,
    max_priority: int = 6,
    corr_id: Optional[str] = None,
    since: str = "30 minutes ago",
    limit: int = 50,
    _journal_lines: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Query volatile RAM journald (or supplied test JSON lines) without touching eMMC."""
    limit = max(1, min(int(limit), 200))
    max_priority = max(0, min(int(max_priority), 7))

    if _journal_lines is None:
        fetch_n = limit if not corr_id else max(limit * 10, 500)
        cmd = [
            "journalctl",
            "--since",
            since,
            "-p",
            f"0..{max_priority}",
            "-n",
            str(fetch_n),
            "-o",
            "json",
            "--no-pager",
            "--reverse",
        ]
        if service:
            key = service.strip()
            if key in SERVICE_MATCHERS:
                field, val = SERVICE_MATCHERS[key]
                cmd.append(f"{field}={val}")
            elif key.endswith(".service"):
                cmd.append(f"_SYSTEMD_USER_UNIT={key}")
            else:
                cmd.append(f"SYSLOG_IDENTIFIER={key}")
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5)
        raw_lines = out.splitlines()
        reverse_back = True
    else:
        raw_lines = list(_journal_lines)
        reverse_back = False

    results: list[dict[str, Any]] = []
    for raw in raw_lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        rec = normalize_journal_entry(obj)
        if int(rec["prio"]) > max_priority:
            continue
        if corr_id and rec["corr_id"] != corr_id:
            continue
        results.append(rec)
        if len(results) >= limit:
            break

    if reverse_back:
        results.reverse()
    return results


def query_faults(
    *,
    path: Optional[Path] = None,
    unit: Optional[str] = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Read bounded crash snapshots from faults.jsonl."""
    fault_path = path or (Path.home() / ".local" / "state" / "kukui-display" / "faults.jsonl")
    if not fault_path.is_file():
        return []
    bounded = max(1, min(int(limit), 100))
    rows: list[dict[str, Any]] = []
    for raw in reversed(fault_path.read_text(encoding="utf-8", errors="replace").splitlines()):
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    if argv and argv[0] == "faults":
        p = argparse.ArgumentParser(prog="kukui-logctl faults", description="Inspect captured eMMC crash snapshots.")
        p.add_argument("--unit", default="", help="Filter by unit name (e.g. wyoming-satellite.service)")
        p.add_argument("--limit", type=int, default=20)
        p.add_argument("--path", default="", help="Override faults.jsonl path")
        p.add_argument("--json", action="store_true", help="Emit JSON output")
        ns = p.parse_args(argv[1:])
        ns._subcommand = "faults"
        return ns
    p = argparse.ArgumentParser(description="Inspect unified Kukui RAM journald logs.")
    p.add_argument("--svc", default="", help=f"Filter by service alias ({', '.join(sorted(SERVICE_MATCHERS))})")
    p.add_argument("--prio", type=int, default=6, help="Max syslog priority 0=emerg..7=debug (default 6)")
    p.add_argument("--corr-id", default="", help="Filter by 8-char correlation ID")
    p.add_argument("--since", default="30 minutes ago")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    ns = p.parse_args(argv)
    ns._subcommand = "logs"
    return ns


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if getattr(args, "_subcommand", "logs") == "faults":
        fault_path = Path(args.path) if args.path else None
        rows = query_faults(path=fault_path, unit=args.unit or None, limit=args.limit)
        if args.json:
            print(json.dumps({"ok": True, "count": len(rows), "faults": rows}, ensure_ascii=False, indent=2))
        else:
            for f in rows:
                print(
                    f"{f.get('ts', '')} unit={f.get('unit', '')} scope={f.get('scope', '')} "
                    f"lines={len(f.get('lines') or [])} cross_warnings={len(f.get('cross_warnings') or [])} "
                    f"kernel_hints={len(f.get('kernel_hints') or [])}"
                )
        return 0
    rows = query_recent_logs(
        service=args.svc or None,
        max_priority=args.prio,
        corr_id=args.corr_id or None,
        since=args.since,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps({"ok": True, "count": len(rows), "logs": rows}, ensure_ascii=False, indent=2))
    else:
        for r in rows:
            cid = f" [{r['corr_id']}]" if r["corr_id"] else ""
            print(f"{r['ts']} {r['lvl']:8s} {r['svc']}/{r['event']}{cid}: {r['msg']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
