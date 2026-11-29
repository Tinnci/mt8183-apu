#!/usr/bin/env python3
"""Capture failed systemd unit context into a bounded eMMC JSONL blackbox and optional off-device sink."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from typing import Any, Optional
import urllib.error
import urllib.request

DEFAULT_MAX_BYTES = 262144  # 256 KiB cap on eMMC fault blackbox
DEFAULT_TAIL_LINES = 30
DEFAULT_REMOTE_ENV = Path.home() / ".config" / "kukui-display" / "remote-log.env"

_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_TOKEN_RE = re.compile(r"\b(?:sk-|ghp_|xox[baprs]-|eyJ)[A-Za-z0-9._-]{8,}")
_TEXT_FIELD_RE = re.compile(
    r'("(?:transcript|response|prompt|message|text)"\s*:\s*")([^"]{1,512})(")',
    re.IGNORECASE,
)


def redact_fault_text(text: str) -> str:
    """Strip credentials and speech transcript/response strings from fault snapshots."""
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", str(text or ""))
    cleaned = _TOKEN_RE.sub("[TOKEN]", cleaned)
    cleaned = _TEXT_FIELD_RE.sub(r"\1[REDACTED]\3", cleaned)
    return cleaned[:512]


def load_remote_env(env_path: Path | None = None) -> dict[str, str]:
    """Read optional remote syslog/webhook settings without polluting os.environ."""
    path = env_path or Path(os.environ.get("KUKUI_REMOTE_LOG_ENV", str(DEFAULT_REMOTE_ENV)))
    cfg: dict[str, str] = {}
    if path.is_file():
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip().strip('"').strip("'")
    for key in ("KUKUI_REMOTE_SYSLOG_HOST", "KUKUI_REMOTE_SYSLOG_PORT", "KUKUI_REMOTE_LOG_URL"):
        if os.environ.get(key):
            cfg[key] = os.environ[key].strip()
    return cfg


def _parse_journal_json(raw_output: str) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for raw in raw_output.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        unit = (
            obj.get("CONTAINER_NAME")
            or obj.get("_SYSTEMD_USER_UNIT")
            or obj.get("_SYSTEMD_UNIT")
            or obj.get("SYSLOG_IDENTIFIER")
            or ""
        )
        records.append({
            "ts": str(obj.get("__REALTIME_TIMESTAMP", "")),
            "prio": str(obj.get("PRIORITY", "6")),
            "unit": str(unit),
            "msg": redact_fault_text(str(obj.get("MESSAGE", ""))),
        })
    return records


def collect_unit_lines(unit: str, *, user_scope: bool, tail_lines: int) -> list[dict[str, str]]:
    match_field = f"_SYSTEMD_USER_UNIT={unit}" if user_scope else f"_SYSTEMD_UNIT={unit}"
    try:
        out = subprocess.check_output(
            ["journalctl", "-n", str(tail_lines), "-o", "json", "--no-pager", match_field],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return _parse_journal_json(out)


def collect_recent_warnings(*, limit: int = 10, since: str = "5 minutes ago") -> list[dict[str, str]]:
    """Collect recent >=WARNING records across units from RAM journald."""
    try:
        out = subprocess.check_output(
            [
                "journalctl",
                "--since",
                since,
                "-p",
                "0..4",
                "-n",
                str(max(1, limit)),
                "-o",
                "json",
                "--no-pager",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return _parse_journal_json(out)


def collect_kernel_hints(*, limit: int = 5, since: str = "5 minutes ago") -> list[str]:
    """Check RAM journal for recent OOM / kernel warning hints."""
    try:
        out = subprocess.check_output(
            ["journalctl", "-k", "--since", since, "-p", "0..4", "-n", str(max(1, limit)), "-o", "cat", "--no-pager"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [redact_fault_text(line) for line in out.splitlines() if line.strip()]


def append_bounded_jsonl(path: Path, entry: dict, *, max_bytes: int = DEFAULT_MAX_BYTES) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"

    existing: list[str] = []
    if path.exists():
        try:
            existing = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        except OSError:
            existing = []
    existing.append(line)

    total = sum(len(x.encode("utf-8")) for x in existing)
    while len(existing) > 1 and total > max_bytes:
        removed = existing.pop(0)
        total -= len(removed.encode("utf-8"))

    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text("".join(existing), encoding="utf-8")
    tmp_path.replace(path)


def forward_fault_offdevice(entry: dict[str, Any], cfg: dict[str, str]) -> dict[str, bool]:
    """Best-effort optional off-device >=WARNING / fault forwarding over UDP syslog or HTTP."""
    delivered = {"syslog": False, "webhook": False}
    host = cfg.get("KUKUI_REMOTE_SYSLOG_HOST", "").strip()
    if host:
        try:
            port = int(cfg.get("KUKUI_REMOTE_SYSLOG_PORT") or "514")
            ts = str(entry.get("ts") or "-")
            unit = re.sub(r"[^A-Za-z0-9_.-]", "_", str(entry.get("unit") or "kukui"))
            body = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))[:1400]
            msg = f"<27>1 {ts} kukui {unit} - ID0 - {body}".encode("utf-8", errors="replace")
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.settimeout(1.0)
                sock.sendto(msg, (host, port))
                delivered["syslog"] = True
            finally:
                sock.close()
        except Exception:
            delivered["syslog"] = False

    url = cfg.get("KUKUI_REMOTE_LOG_URL", "").strip()
    if url:
        try:
            data = json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json", "X-Kukui-Client": "fault-capture"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                delivered["webhook"] = 200 <= int(getattr(resp, "status", 200)) < 300
        except (OSError, urllib.error.URLError, ValueError):
            delivered["webhook"] = False

    return delivered


def capture_fault(
    unit: str,
    *,
    user_scope: bool = False,
    output: Optional[Path] = None,
    tail_lines: int = DEFAULT_TAIL_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
    remote_env_path: Path | None = None,
) -> Path:
    if output is None:
        if user_scope:
            output = Path.home() / ".local" / "state" / "kukui-display" / "faults.jsonl"
        else:
            output = Path("/var/log/kukui-faults.jsonl")

    entry = {
        "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "unit": unit,
        "scope": "user" if user_scope else "system",
        "lines": collect_unit_lines(unit, user_scope=user_scope, tail_lines=tail_lines),
        "cross_warnings": collect_recent_warnings(limit=10, since="5 minutes ago"),
        "kernel_hints": collect_kernel_hints(limit=5, since="5 minutes ago"),
    }
    append_bounded_jsonl(output, entry, max_bytes=max_bytes)

    cfg = load_remote_env(remote_env_path)
    if cfg.get("KUKUI_REMOTE_SYSLOG_HOST") or cfg.get("KUKUI_REMOTE_LOG_URL"):
        forward_fault_offdevice(entry, cfg)
    return output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Capture failed systemd unit journal tail to bounded JSONL.")
    p.add_argument("unit", help="systemd unit name (e.g. vp6-proximity.service)")
    p.add_argument("--user", action="store_true", help="Query user unit instead of system unit")
    p.add_argument("--output", default="", help="Override output JSONL path")
    p.add_argument("--tail-lines", type=int, default=DEFAULT_TAIL_LINES)
    p.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    out = Path(args.output) if args.output else None
    capture_fault(
        args.unit,
        user_scope=args.user,
        output=out,
        tail_lines=max(1, args.tail_lines),
        max_bytes=max(4096, args.max_bytes),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
