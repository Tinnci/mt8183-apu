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

        assert exp.forget_last() is True
        after = exp.snapshot(include_text=True)
        assert after["count"] == 1
        assert after["traces"][0]["corr_id"] == "aaaa1111"
        lines = (Path(tmp) / "eval-traces.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        assert exp.forget_last() is True
        assert exp.forget_last() is False


def test_dedup_trailing_terminal_and_jsonl_compaction() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        exp = EvalTraceExporter(runtime_dir=Path(tmp), enabled=True, mode="all", max_entries=10, slow_e2e_ms=5000)
        t0 = 1_700_000_000_000
        exp.record_event({"source": "satellite", "phase": "listening", "corr_id": "c1"}, {"phase": "listening", "source": "satellite", "corr_id": "c1"}, ts_ms=t0)
        exp.record_event({"source": "snd-command", "phase": "playback_started", "playback_id": "pb1", "corr_id": "c1"}, {"phase": "speaking", "source": "snd-command", "playback_id": "pb1", "corr_id": "c1"}, ts_ms=t0 + 100)
        rec = exp.record_event({"source": "snd-command", "phase": "playback_finished", "playback_id": "pb1", "corr_id": "c1"}, {"phase": "playback_finished", "source": "snd-command", "playback_id": "pb1", "corr_id": "c1"}, ts_ms=t0 + 400)
        assert rec is not None
        # Duplicate trailing playback_finished from satellite 40ms later & trailing interrupted with same playback_id
        dup1 = exp.record_event({"source": "satellite", "phase": "playback_finished", "corr_id": "c1"}, {"phase": "playback_finished", "source": "satellite", "corr_id": "c1"}, ts_ms=t0 + 440)
        dup2 = exp.record_event({"source": "display", "phase": "interrupted", "playback_id": "pb1", "corr_id": ""}, {"phase": "interrupted", "source": "display", "playback_id": "pb1", "corr_id": ""}, ts_ms=t0 + 500)
        assert dup1 is None
        assert dup2 is None
        assert exp.snapshot()["count"] == 1
        assert "satellite" in exp.snapshot()["traces"][0]["sources"]

        # Append 24 more turns (max_entries=10, compact threshold = 20) -> file stays bounded
        for idx in range(2, 26):
            tx = t0 + idx * 20_000
            exp.record_event({"source": "satellite", "phase": "listening", "corr_id": f"c{idx}"}, {"phase": "listening", "source": "satellite", "corr_id": f"c{idx}"}, ts_ms=tx)
            exp.record_event({"source": "satellite", "phase": "playback_finished", "corr_id": f"c{idx}"}, {"phase": "playback_finished", "source": "satellite", "corr_id": f"c{idx}"}, ts_ms=tx + 200)

        lines = (Path(tmp) / "eval-traces.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 20

        # Reload into fresh exporter -> compacts to <= max_entries and restores last trace
        reloaded = EvalTraceExporter(runtime_dir=Path(tmp), enabled=True, mode="all", max_entries=10, slow_e2e_ms=5000)
        assert reloaded.snapshot()["count"] == 10
        assert reloaded.snapshot()["traces"][-1]["corr_id"] == "c25"
        assert len((Path(tmp) / "eval-traces.jsonl").read_text(encoding="utf-8").splitlines()) == 10

        # Status placeholders do not overwrite transcript & wake_detector_ready_ignored is not in dropped_events
        exp2 = EvalTraceExporter(runtime_dir=Path(tmp), enabled=True, mode="all", max_entries=10, slow_e2e_ms=5000)
        exp2.record_event({"source": "satellite", "phase": "listening", "corr_id": "c_ph"}, {"phase": "listening", "source": "satellite", "corr_id": "c_ph"}, ts_ms=t0 + 600_000)
        exp2.record_event({"source": "doubao_asr", "phase": "stt", "transcript": "客厅开灯", "corr_id": "c_ph"}, {"phase": "stt", "transcript": "客厅开灯", "corr_id": "c_ph"}, ts_ms=t0 + 600_100)
        exp2.record_event({"source": "satellite", "phase": "thinking", "transcript": "正在处理", "corr_id": "c_ph"}, {"phase": "thinking", "transcript": "正在处理", "corr_id": "c_ph"}, ts_ms=t0 + 600_200)
        exp2.record_event({"source": "satellite", "phase": "wake_detector_ready"}, {"phase": "thinking"}, ts_ms=t0 + 600_250, dropped=True, drop_reason="wake_detector_ready_ignored")
        fin = exp2.record_event({"source": "satellite", "phase": "playback_finished", "corr_id": "c_ph"}, {"phase": "playback_finished", "corr_id": "c_ph"}, ts_ms=t0 + 600_500)
        assert fin is not None
        assert fin["transcript"] == "客厅开灯"
        assert fin["dropped_events"] == []

        # Distinct healthy follow-up within 15s is NOT retry_15s, while complaint follow-up IS retry_15s and response_latency_ms triggers slow_response
        exp3 = EvalTraceExporter(runtime_dir=Path(tmp), enabled=True, mode="all", max_entries=10, slow_e2e_ms=15000, slow_response_ms=2500)
        t2 = t0 + 800_000
        exp3.record_event({"source": "satellite", "phase": "listening", "corr_id": "q1"}, {"phase": "listening", "corr_id": "q1"}, ts_ms=t2)
        exp3.record_event({"source": "satellite", "phase": "thinking", "transcript": "查看待办清单", "corr_id": "q1"}, {"phase": "thinking", "transcript": "查看待办清单", "corr_id": "q1"}, ts_ms=t2 + 3000)
        exp3.record_event({"source": "satellite", "phase": "speaking", "corr_id": "q1"}, {"phase": "speaking", "corr_id": "q1"}, ts_ms=t2 + 3100)
        exp3.record_event({"source": "snd-command", "phase": "playback_started", "playback_id": "p1", "corr_id": "q1"}, {"phase": "speaking", "playback_id": "p1", "corr_id": "q1"}, ts_ms=t2 + 4000)
        r_a = exp3.record_event({"source": "snd-command", "phase": "playback_finished", "playback_id": "p1", "corr_id": "q1"}, {"phase": "playback_finished", "playback_id": "p1", "corr_id": "q1"}, ts_ms=t2 + 7500)
        assert r_a is not None
        assert r_a["timings_ms"]["response_latency_ms"] == 1000
        assert "slow_response" not in r_a["anomalies"]

        exp3.record_event({"source": "satellite", "phase": "listening", "corr_id": "q2"}, {"phase": "listening", "corr_id": "q2"}, ts_ms=t2 + 10_000)
        exp3.record_event({"source": "satellite", "phase": "thinking", "transcript": "开始3分钟倒计时", "corr_id": "q2"}, {"phase": "thinking", "transcript": "开始3分钟倒计时", "corr_id": "q2"}, ts_ms=t2 + 11_000)
        r_b = exp3.record_event({"source": "satellite", "phase": "playback_finished", "corr_id": "q2"}, {"phase": "playback_finished", "corr_id": "q2"}, ts_ms=t2 + 12_000)
        assert r_b is not None and "retry_15s" not in r_b["anomalies"]

        exp3.record_event({"source": "satellite", "phase": "listening", "corr_id": "q3"}, {"phase": "listening", "corr_id": "q3"}, ts_ms=t2 + 15_000)
        exp3.record_event({"source": "satellite", "phase": "thinking", "transcript": "我不是叫你新建待办吗", "corr_id": "q3"}, {"phase": "thinking", "transcript": "我不是叫你新建待办吗", "corr_id": "q3"}, ts_ms=t2 + 16_000)
        exp3.record_event({"source": "satellite", "phase": "speaking", "corr_id": "q3"}, {"phase": "speaking", "corr_id": "q3"}, ts_ms=t2 + 18_800)
        exp3.record_event({"source": "snd-command", "phase": "playback_started", "playback_id": "p3", "corr_id": "q3"}, {"phase": "speaking", "playback_id": "p3", "corr_id": "q3"}, ts_ms=t2 + 19_000)
        r_c = exp3.record_event({"source": "snd-command", "phase": "playback_finished", "playback_id": "p3", "corr_id": "q3"}, {"phase": "playback_finished", "playback_id": "p3", "corr_id": "q3"}, ts_ms=t2 + 21_000)
        assert r_c is not None
        assert "retry_15s" in r_c["anomalies"]
        assert "slow_response" in r_c["anomalies"]


def main() -> None:
    test_pii_redaction()
    test_trace_assembly_anomalies_and_analysis()
    test_dedup_trailing_terminal_and_jsonl_compaction()
    print("ALL EVAL TRACE EXPORTER TESTS PASSED!")


if __name__ == "__main__":
    main()
