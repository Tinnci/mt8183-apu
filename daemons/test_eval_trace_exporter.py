#!/usr/bin/env python3
"""Unit tests for eval_trace_exporter.py and tools/analyze_voice_traces.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "daemons"))
sys.path.insert(0, str(ROOT / "tools"))

import analyze_voice_traces  # noqa: E402
from eval_trace_exporter import EvalTraceExporter, redact_pii  # noqa: E402


def test_pii_redaction() -> None:
    sample = "Call 13812345678 or email foo.bar@example.com with Bearer sk-abc1234567890abcdef"
    red = redact_pii(sample)
    assert "13812345678" not in red
    assert "foo.bar@example.com" not in red
    assert "sk-abc1234567890abcdef" not in red
    assert "[PHONE]" in red
    assert "[EMAIL]" in red
    assert "[TOKEN]" in red


def test_trace_assembly_anomalies_and_analysis() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        exp = EvalTraceExporter(runtime_dir=Path(tmp), enabled=True, mode="all", max_entries=5, slow_e2e_ms=5000)
        assert exp.config_snapshot()["enabled"] is True

        t0 = 1_700_000_000_000
        exp.record_event({"source": "satellite", "phase": "listening", "corr_id": "aaaa1111"}, {"phase": "listening", "source": "satellite", "corr_id": "aaaa1111"}, ts_ms=t0)
        exp.record_event({"source": "doubao_asr", "phase": "listening", "transcript": "我的手机号13800138000", "corr_id": "aaaa1111"}, {"phase": "listening", "source": "doubao_asr", "transcript": "我的手机号13800138000", "corr_id": "aaaa1111"}, ts_ms=t0 + 400)
        exp.record_event({"source": "satellite", "phase": "thinking", "transcript": "我的手机号13800138000", "corr_id": "aaaa1111"}, {"phase": "thinking", "source": "satellite", "transcript": "我的手机号13800138000", "corr_id": "aaaa1111"}, ts_ms=t0 + 1200)
        exp.record_event({"source": "llm_gateway", "phase": "searching", "corr_id": "aaaa1111"}, {"phase": "searching", "source": "llm_gateway", "corr_id": "aaaa1111"}, ts_ms=t0 + 1400)
        exp.record_event({"source": "satellite", "phase": "speaking", "response": "**结果** http://example.com ok", "corr_id": "aaaa1111"}, {"phase": "speaking", "source": "satellite", "response": "**结果** http://example.com ok", "corr_id": "aaaa1111"}, ts_ms=t0 + 2000)
        exp.record_event({"source": "snd-command", "phase": "playback_finished", "playback_id": "999", "corr_id": "aaaa1111"}, {"phase": "playback_finished", "source": "snd-command", "playback_id": "999", "corr_id": "aaaa1111"}, dropped=True, drop_reason="playback_id_mismatch", ts_ms=t0 + 2100)
        exp.record_event({"source": "snd-command", "phase": "playback_started", "playback_id": "100", "corr_id": "aaaa1111"}, {"phase": "speaking", "source": "snd-command", "playback_id": "100", "corr_id": "aaaa1111"}, ts_ms=t0 + 2200)
        rec = exp.record_event({"source": "snd-command", "phase": "playback_finished", "playback_id": "100", "corr_id": "aaaa1111"}, {"phase": "playback_finished", "source": "snd-command", "playback_id": "100", "corr_id": "aaaa1111"}, ts_ms=t0 + 3600)

        assert rec is not None
        assert "13800138000" not in rec["transcript"]
        assert "[PHONE]" in rec["transcript"]
        assert "dropped_event" in rec["anomalies"]
        assert rec["semantic_phases"] == ["searching"]
        assert rec["timings_ms"]["asr_ms"] == 1200
        assert rec["timings_ms"]["llm_ms"] == 800
        assert rec["timings_ms"]["e2e_ms"] == 3600

        # Second turn within 15s should be tagged retry_15s
        t1 = t0 + 8000
        exp.record_event({"source": "satellite", "phase": "listening", "corr_id": "bbbb2222"}, {"phase": "listening", "source": "satellite", "corr_id": "bbbb2222"}, ts_ms=t1)
        rec2 = exp.record_event({"source": "satellite", "phase": "interrupted", "corr_id": "bbbb2222"}, {"phase": "interrupted", "source": "satellite", "corr_id": "bbbb2222"}, ts_ms=t1 + 600)
        assert rec2 is not None
        assert "retry_15s" in rec2["anomalies"]
        assert "barge_in" in rec2["anomalies"]

        no_text = exp.snapshot(include_text=False)
        assert all("transcript" not in row and "response" not in row for row in no_text["traces"])
        with_text = exp.snapshot(include_text=True)
        assert len(with_text["traces"]) == 2

        summary = analyze_voice_traces.summarize_traces(with_text["traces"])
        assert summary["total_turns"] == 2
        assert summary["anomalies"]["retry_15s"] == 1
        assert summary["speakability_issues"]["markdown_syntax"] == 1
        assert summary["speakability_issues"]["raw_url"] == 1

        replay_out = Path(tmp) / "replay.jsonl"
        exported = analyze_voice_traces.export_replay_jsonl(with_text["traces"], replay_out)
        assert exported == 1
        replay_row = json.loads(replay_out.read_text(encoding="utf-8").strip())
        assert replay_row["corr_id"] == "aaaa1111"


def main() -> None:
    test_pii_redaction()
    test_trace_assembly_anomalies_and_analysis()
    print("ALL EVAL TRACE EXPORTER TESTS PASSED!")


if __name__ == "__main__":
    main()
