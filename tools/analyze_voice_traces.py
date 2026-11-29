#!/usr/bin/env python3
"""Offline analyzer for Kukui redacted voice turn evaluation traces."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import urllib.request

_MARKDOWN_RE = re.compile(r"(?:\*\*|__|```|^#+\s|^\s*[-*]\s)", re.MULTILINE)
_URL_RE = re.compile(r"https?://\S+")


def percentile(values: list[int | float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(float(v) for v in values)
    idx = min(len(s) - 1, max(0, math.ceil((pct / 100.0) * len(s)) - 1))
    return round(s[idx], 1)


def speakability_issues(response: str) -> list[str]:
    issues: list[str] = []
    if not response:
        return issues
    if _MARKDOWN_RE.search(response):
        issues.append("markdown_syntax")
    if _URL_RE.search(response):
        issues.append("raw_url")
    if len(response) >= 240:
        issues.append("truncated_240")
    return issues


def summarize_traces(traces: list[dict[str, Any]]) -> dict[str, Any]:
    anomalies: Counter[str] = Counter()
    phases: Counter[str] = Counter()
    semantic_counts: Counter[str] = Counter()
    speakability: Counter[str] = Counter()
    buckets: dict[str, list[int | float]] = {
        "asr_ms": [],
        "llm_ms": [],
        "tts_wait_ms": [],
        "playback_ms": [],
        "e2e_ms": [],
    }
    for tr in traces:
        phases[str(tr.get("terminal_phase") or "unknown")] += 1
        for a in tr.get("anomalies") or []:
            anomalies[str(a)] += 1
        for sp in tr.get("semantic_phases") or []:
            semantic_counts[str(sp)] += 1
        for iss in speakability_issues(str(tr.get("response") or "")):
            speakability[iss] += 1
        timings = tr.get("timings_ms") or {}
        for k in buckets:
            val = timings.get(k)
            if isinstance(val, (int, float)):
                buckets[k].append(val)

    latency = {
        k: {
            "count": len(vals),
            "p50": percentile(vals, 50),
            "p95": percentile(vals, 95),
        }
        for k, vals in buckets.items()
    }
    return {
        "total_turns": len(traces),
        "terminal_phases": dict(phases),
        "anomalies": dict(anomalies),
        "semantic_phases": dict(semantic_counts),
        "speakability_issues": dict(speakability),
        "latency_ms": latency,
    }


def load_traces(*, url: str = "", file_path: str = "") -> list[dict[str, Any]]:
    if url:
        with urllib.request.urlopen(url, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return list(data.get("traces") or [])
    p = Path(file_path)
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("{"):
        data = json.loads(raw)
        return list(data.get("traces") or [])
    if raw.startswith("["):
        return list(json.loads(raw))
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def export_replay_jsonl(traces: list[dict[str, Any]], out_path: Path) -> int:
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for tr in traces:
            tx = str(tr.get("transcript") or "").strip()
            if not tx:
                continue
            row = {
                "corr_id": tr.get("corr_id", ""),
                "user_text": tx,
                "expected_response": tr.get("response", ""),
                "anomalies": tr.get("anomalies") or [],
                "semantic_phases": tr.get("semantic_phases") or [],
                "timings_ms": tr.get("timings_ms") or {},
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analyze Kukui redacted voice evaluation traces.")
    src_group = p.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--url", help="Trace endpoint URL, e.g. http://127.0.0.1:10710/api/v1/eval/traces?include_text=1")
    src_group.add_argument("--file", help="Path to JSON or JSONL trace dump")
    p.add_argument("--export-replay", default="", help="Optional output JSONL path for llm-gateway replay")
    p.add_argument("--json", action="store_true", help="Print JSON summary")
    args = p.parse_args(argv)

    traces = load_traces(url=args.url or "", file_path=args.file or "")
    summary = summarize_traces(traces)
    if args.export_replay:
        exported = export_replay_jsonl(traces, Path(args.export_replay))
        summary["exported_replay_cases"] = exported

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"Total turns: {summary['total_turns']}")
        print(f"Terminal phases: {summary['terminal_phases']}")
        print(f"Anomalies: {summary['anomalies']}")
        print(f"Semantic phases: {summary['semantic_phases']}")
        print(f"Speakability issues: {summary['speakability_issues']}")
        for stage, stats in summary["latency_ms"].items():
            print(f"  {stage:12s} n={stats['count']:3d}  p50={stats['p50']} ms  p95={stats['p95']} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
