#!/usr/bin/env python3
"""Capture recent journal lines for a failed systemd unit into a bounded JSONL file."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Optional

DEFAULT_MAX_BYTES = 262144  # 256 KiB cap on eMMC fault blackbox
DEFAULT_TAIL_LINES = 30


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

    records: list[dict[str, str]] = []
    for raw in out.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        records.append({
            "ts": str(obj.get("__REALTIME_TIMESTAMP", "")),
            "prio": str(obj.get("PRIORITY", "6")),
            "msg": str(obj.get("MESSAGE", ""))[:512],
        })
    return records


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


def capture_fault(
    unit: str,
    *,
    user_scope: bool = False,
    output: Optional[Path] = None,
    tail_lines: int = DEFAULT_TAIL_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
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
    }
    append_bounded_jsonl(output, entry, max_bytes=max_bytes)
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
