#!/usr/bin/env python3
"""Unit tests for voice_state_machine.py."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import sys
import types

DAEMONS_DIR = Path(__file__).resolve().parents[1] / "daemons"
sys.path.insert(0, str(DAEMONS_DIR))

if "asr_endpoint" not in sys.modules:
    stub_asr = types.ModuleType("asr_endpoint")
    stub_asr.asr_metrics_realtime_interrupt_ready = lambda m: bool((m.get("endpoint") or {}).get("interrupt_ready"))
    stub_asr.asr_metrics_request_key = lambda m: str(m.get("request_id") or "")
    stub_asr.asr_endpoint_summary = lambda m: dict(m.get("endpoint") or {})
    sys.modules["asr_endpoint"] = stub_asr

if "voice_activity" not in sys.modules:
    import time

    stub_va = types.ModuleType("voice_activity")
    stub_va.VOICE_EVENT_MAX_RESPONSE = 240
    stub_va.clamp_text = lambda v, max_length=120: str(v or "").strip()[:max_length]
    stub_va.now_ms = lambda: int(time.time() * 1000)
    stub_va.voice_event_is_active = lambda ev, current_ms=None: bool(
        ev and int(ev.get("expires_ms", "0")) > (current_ms if current_ms is not None else int(time.time() * 1000))
    )

    def _from_payload(payload, *, lang=None, current_ms=None, translate=None):
        data = payload or {}
        phase = str(data.get("phase") or "idle")
        if phase == "playback_started":
            phase = "speaking"
        base = current_ms if current_ms is not None else int(time.time() * 1000)
        ttl = int(data.get("ttl_ms", 6000))
        out = {
            "phase": phase,
            "status": str(data.get("status") or "ok"),
            "summary": str(data.get("summary") or phase),
            "detail": str(data.get("detail") or ""),
            "expires_ms": str(base + ttl),
            "is_final": "true" if data.get("is_final") in (True, "true", "1") else "false",
        }
        for k in ("source", "emitted_ns", "playback_id", "capture_reason", "corr_id", "transcript", "response"):
            if k in data and data[k] not in (None, ""):
                out[k] = str(data[k])
        return out

    def _from_metrics(metrics, *, lang=None, current_ms=None, translate=None):
        if metrics.get("phase") in {"starting", "streaming"} and not metrics.get("stale"):
            return _from_payload({"phase": "listening", "source": "asr_metrics"}, current_ms=current_ms)
        return None

    stub_va.voice_event_from_payload = _from_payload
    stub_va.voice_event_from_asr_metrics = _from_metrics
    sys.modules["voice_activity"] = stub_va

from voice_state_machine import VoiceStateMachine  # noqa: E402


def test_transitions_drops_and_transcript_propagation() -> None:
    updates: list[tuple[str, str, str]] = []
    sm = VoiceStateMachine(
        lang="zh-Hans",
        translate=lambda k, _lang=None, **_kw: k,
        logger=logging.getLogger("test-vsm"),
        on_state_updated=lambda *, source, prev_phase, event: updates.append((source, prev_phase, event["phase"])),
    )

    # Start listening
    ev1 = sm.set_voice_event({"source": "satellite", "phase": "listening", "corr_id": "turn01", "emitted_ns": "100"})
    assert ev1["phase"] == "listening"
    assert len(updates) == 1

    # Out-of-order monotonic clock drop from same source
    dropped_old = sm.set_voice_event({"source": "satellite", "phase": "stt", "emitted_ns": "50"})
    assert dropped_old["phase"] == "listening"
    assert sm.voice_events[-1]["drop_reason"] == "clock_order_dropped"

    # Live partial transcript stored and propagated to thinking
    ev2 = sm.set_voice_event({"source": "doubao_asr", "phase": "stt", "transcript": "打开客厅灯", "is_final": False})
    assert ev2["transcript"] == "打开客厅灯"
    ev3 = sm.set_voice_event({"source": "satellite", "phase": "thinking"})
    assert ev3["transcript"] == "打开客厅灯"
    assert ev3["corr_id"] == "turn01"
    assert ev3["is_final"] == "true"

    # Late doubao_asr interim update ignored during thinking
    late = sm.set_voice_event({"source": "doubao_asr", "phase": "stt", "transcript": "old"})
    assert late["phase"] == "thinking"
    assert sm.voice_events[-1]["drop_reason"] == "doubao_asr_late"

    # Status placeholder ("正在处理") must not clobber real live transcript
    sm.set_voice_event({"source": "satellite", "phase": "listening", "corr_id": "turn02"})
    sm.set_voice_event({"source": "doubao_asr", "phase": "stt", "transcript": "今天天气怎么样", "is_final": True})
    ev_ph = sm.set_voice_event({"source": "satellite", "phase": "thinking", "transcript": "正在处理"})
    assert ev_ph["transcript"] == "今天天气怎么样"
    assert sm.last_live_transcript == "今天天气怎么样"

    # doubao_asr internal UUID corr_id must be pinned to active satellite corr_id and not downgrade stt -> listening
    sm.set_voice_event({"source": "satellite", "phase": "listening", "corr_id": "sat_turn_9"})
    sm.set_voice_event({"source": "satellite", "phase": "stt", "corr_id": "sat_turn_9"})
    ev_asr = sm.set_voice_event({"source": "doubao_asr", "phase": "listening", "corr_id": "asr_uuid_1", "transcript": "打开玄关灯"})
    assert ev_asr["corr_id"] == "sat_turn_9"
    assert ev_asr["phase"] == "stt"

    # Playback ID mismatch dropped
    sm.set_voice_event({"source": "snd-command", "phase": "playback_started", "playback_id": "200", "response": "好的"})
    mismatch = sm.set_voice_event({"source": "snd-command", "phase": "playback_finished", "playback_id": "999"})
    assert mismatch["phase"] == "speaking"
    assert sm.voice_events[-1]["drop_reason"] == "playback_id_mismatch"


def test_asr_staleness_and_realtime_barge_in() -> None:
    barge_ins: list[dict] = []

    async def _on_barge(payload: dict) -> None:
        barge_ins.append(payload)

    sm = VoiceStateMachine(
        lang="zh-Hans",
        translate=lambda k, _lang=None, **_kw: k,
        logger=logging.getLogger("test-vsm"),
        asr_metrics_stale_seconds=5.0,
        on_barge_in=_on_barge,
    )
    m1 = sm.annotate_asr_metrics_freshness({"request_id": "r1", "phase": "streaming", "frames": 10}, now=100.0)
    assert m1["stale"] is False
    m2 = sm.annotate_asr_metrics_freshness({"request_id": "r1", "phase": "streaming", "frames": 10}, now=106.0)
    assert m2["stale"] is True
    assert m2["endpoint"]["state"] == "stale"

    sm.set_voice_event({"source": "satellite", "phase": "speaking"})
    triggered = asyncio.run(sm.maybe_barge_in_from_asr_metrics({"request_id": "b1", "endpoint": {"interrupt_ready": True}}))
    assert triggered is True
    assert barge_ins == [{"reason": "asr_endpoint", "request_id": "b1"}]
    # Same request key deduplicated
    again = asyncio.run(sm.maybe_barge_in_from_asr_metrics({"request_id": "b1", "endpoint": {"interrupt_ready": True}}))
    assert again is False


def main() -> None:
    test_transitions_drops_and_transcript_propagation()
    test_asr_staleness_and_realtime_barge_in()
    print("ALL VOICE STATE MACHINE TESTS PASSED!")


if __name__ == "__main__":
    main()
