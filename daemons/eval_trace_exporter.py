"""Opt-in, RAM-only, PII-redacted end-to-end voice turn trace assembler."""
from __future__ import annotations

from collections import deque
import contextlib
import datetime as dt
import json
import os
from pathlib import Path
import re
from typing import Any

VOICE_TERMINAL_PHASES = {"playback_finished", "no_input", "error", "interrupted", "cancelled"}
SEMANTIC_PHASES = {"searching", "executing", "clarifying", "confirming"}

_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_SECRET_RE = re.compile(
    r"(?i)(?:bearer\s+[A-Za-z0-9._\-]{8,}|sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,})"
)
_STATUS_PLACEHOLDER_TEXTS = frozenset(
    {
        "正在处理",
        "正在处理…",
        "正在听",
        "正在听…",
        "处理中",
        "处理中…",
        "正在思考",
        "正在思考…",
        "正在聆听",
        "正在聆听…",
        "聆听中",
        "聆听中…",
        "思考中",
        "思考中…",
        "说话中",
        "说话中…",
    }
)


def _now_ms() -> int:
    return round(dt.datetime.now(tz=dt.UTC).timestamp() * 1000)


def redact_pii(text: str | None) -> str:
    """Scrub phone numbers, emails, and bearer/API tokens from text."""
    if not text:
        return ""
    cleaned = _SECRET_RE.sub("[TOKEN]", str(text))
    cleaned = _EMAIL_RE.sub("[EMAIL]", cleaned)
    cleaned = _PHONE_RE.sub("[PHONE]", cleaned)
    return " ".join(cleaned.split())


_RETRY_TEXT_CUES = ("再说", "重新", "为什么没有", "我不是叫你", "再试", "没听清")


def _bigram_similarity(a: str, b: str) -> float:
    ta = "".join(ch for ch in str(a or "").lower() if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")
    tb = "".join(ch for ch in str(b or "").lower() if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")
    if len(ta) < 2 or len(tb) < 2:
        return 1.0 if ta and ta == tb else 0.0
    ba = {ta[i : i + 2] for i in range(len(ta) - 1)}
    bb = {tb[i : i + 2] for i in range(len(tb) - 1)}
    return len(ba & bb) / max(1, len(ba | bb))


class EvalTraceExporter:
    """Assemble privacy-redacted per-turn voice traces in RAM for offline quality/latency analysis."""

    def __init__(
        self,
        *,
        runtime_dir: str | Path | None = None,
        enabled: bool | None = None,
        mode: str | None = None,
        max_entries: int = 200,
        slow_e2e_ms: int = 15000,
        slow_response_ms: int = 3500,
    ) -> None:
        self.enabled = (
            bool(enabled)
            if enabled is not None
            else os.environ.get("KUKUI_EVAL_TRACES", "0").strip() == "1"
        )
        raw_mode = mode if mode is not None else os.environ.get("KUKUI_EVAL_MODE", "anomalies")
        self.mode = raw_mode if raw_mode in {"anomalies", "all"} else "anomalies"
        self.max_entries = max(10, int(max_entries))
        self.slow_e2e_ms = max(500, int(slow_e2e_ms))
        self.slow_response_ms = max(500, int(slow_response_ms))
        self.runtime_dir = Path(runtime_dir) if runtime_dir is not None else None
        self.jsonl_path = (self.runtime_dir / "eval-traces.jsonl") if self.runtime_dir is not None else None

        self._traces: deque[dict[str, Any]] = deque(maxlen=self.max_entries)
        self._active: dict[str, Any] | None = None
        self._last_terminal_ms: int = 0
        self._last_corr_id: str = ""
        self._last_playback_id: str = ""
        self._last_transcript: str = ""
        self._last_terminal_phase: str = ""
        self._last_had_issue: bool = False
        self._counter = 0
        self._jsonl_lines = 0
        self._load_ram_jsonl()

    def _load_ram_jsonl(self) -> None:
        if self.jsonl_path is None or not self.jsonl_path.exists():
            return
        total_lines = 0
        rows: deque[dict[str, Any]] = deque(maxlen=self.max_entries)
        with contextlib.suppress(OSError):
            with self.jsonl_path.open("r", encoding="utf-8") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line:
                        continue
                    total_lines += 1
                    with contextlib.suppress(ValueError):
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            rows.append(obj)
        self._traces.extend(rows)
        self._jsonl_lines = total_lines
        if self._traces:
            last = self._traces[-1]
            self._last_terminal_ms = int(last.get("terminal_ms") or 0)
            self._last_corr_id = str(last.get("corr_id") or "")
            self._last_playback_id = str(last.get("playback_id") or "")
        if total_lines > self.max_entries:
            self._rewrite_ram_jsonl()

    def set_config(self, *, enabled: bool | None = None, mode: str | None = None) -> dict[str, Any]:
        if enabled is not None:
            self.enabled = bool(enabled)
        if mode is not None:
            if mode not in {"anomalies", "all"}:
                raise ValueError("mode must be 'anomalies' or 'all'")
            self.mode = mode
        return self.config_snapshot()

    def config_snapshot(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "count": len(self._traces),
            "max_entries": self.max_entries,
            "slow_e2e_ms": self.slow_e2e_ms,
        }

    def _new_turn(self, corr_id: str, now_ms: int) -> dict[str, Any]:
        self._counter += 1
        cid = corr_id or f"turn-{self._counter:06d}"
        gap_from_prev_ms = (
            max(0, now_ms - self._last_terminal_ms)
            if self._last_terminal_ms > 0 and cid != self._last_corr_id
            else -1
        )
        return {
            "corr_id": cid,
            "started_ms": now_ms,
            "gap_from_prev_ms": gap_from_prev_ms,
            "terminal_ms": None,
            "terminal_phase": "",
            "listening_ms": None,
            "first_interim_ms": None,
            "thinking_ms": None,
            "speaking_ms": None,
            "playback_started_ms": None,
            "interim_count": 0,
            "semantic_phases": [],
            "sources": [],
            "playback_id": "",
            "transcript": "",
            "response": "",
            "transcript_len": 0,
            "response_len": 0,
            "dropped_events": [],
            "anomalies": [],
        }

    def _finalize_turn(self, turn: dict[str, Any], now_ms: int, reason: str = "") -> dict[str, Any] | None:
        if not turn.get("terminal_ms"):
            turn["terminal_ms"] = now_ms
        if not turn.get("terminal_phase") and reason:
            turn["terminal_phase"] = reason

        started = int(turn["started_ms"])
        term_ms = int(turn["terminal_ms"])
        thinking_ms = turn.get("thinking_ms")
        speaking_ms = turn.get("speaking_ms")
        pb_start = turn.get("playback_started_ms")

        e2e_ms = max(0, term_ms - started)
        asr_ms = max(0, thinking_ms - started) if isinstance(thinking_ms, int) else None
        llm_ms = (
            max(0, speaking_ms - thinking_ms)
            if isinstance(thinking_ms, int) and isinstance(speaking_ms, int)
            else None
        )
        tts_wait_ms = (
            max(0, pb_start - speaking_ms)
            if isinstance(speaking_ms, int) and isinstance(pb_start, int)
            else None
        )
        response_latency_ms = (
            max(0, pb_start - thinking_ms)
            if isinstance(thinking_ms, int) and isinstance(pb_start, int)
            else (llm_ms + tts_wait_ms if llm_ms is not None and tts_wait_ms is not None else None)
        )
        playback_ms = max(0, term_ms - pb_start) if isinstance(pb_start, int) else None

        anomalies = list(turn.get("anomalies") or [])
        phase = str(turn.get("terminal_phase") or "")
        tx = str(turn.get("transcript") or "")
        gap_ms = int(turn.get("gap_from_prev_ms", -1))
        if 0 <= gap_ms <= 15000 and (
            self._last_had_issue
            or phase in {"error", "no_input", "interrupted", "cancelled"}
            or _bigram_similarity(tx, self._last_transcript) >= 0.35
            or any(cue in tx for cue in _RETRY_TEXT_CUES)
        ):
            anomalies.append("retry_15s")
        if phase == "error" and "error" not in anomalies:
            anomalies.append("error")
        if phase == "no_input" and "no_input" not in anomalies:
            anomalies.append("no_input")
        if phase in {"interrupted", "cancelled"} and "barge_in" not in anomalies:
            anomalies.append("barge_in")
        if turn.get("dropped_events") and "dropped_event" not in anomalies:
            anomalies.append("dropped_event")
        if int(turn.get("response_len") or 0) >= 240 and "truncated_response" not in anomalies:
            anomalies.append("truncated_response")
        if response_latency_ms is not None and response_latency_ms >= self.slow_response_ms and "slow_response" not in anomalies:
            anomalies.append("slow_response")
        if e2e_ms >= self.slow_e2e_ms and "slow_e2e" not in anomalies:
            anomalies.append("slow_e2e")

        record: dict[str, Any] = {
            "corr_id": turn["corr_id"],
            "started_ms": started,
            "terminal_ms": term_ms,
            "terminal_phase": phase,
            "transcript": turn["transcript"],
            "response": turn["response"],
            "transcript_len": int(turn["transcript_len"]),
            "response_len": int(turn["response_len"]),
            "interim_count": int(turn["interim_count"]),
            "semantic_phases": list(turn["semantic_phases"]),
            "sources": list(turn["sources"]),
            "playback_id": turn["playback_id"],
            "dropped_events": list(turn["dropped_events"]),
            "anomalies": anomalies,
            "timings_ms": {
                "e2e_ms": e2e_ms,
                "asr_ms": asr_ms,
                "llm_ms": llm_ms,
                "tts_wait_ms": tts_wait_ms,
                "response_latency_ms": response_latency_ms,
                "playback_ms": playback_ms,
            },
        }
        self._last_terminal_ms = term_ms
        self._last_corr_id = str(turn["corr_id"])
        self._last_playback_id = str(turn.get("playback_id") or "")
        self._last_transcript = tx
        self._last_terminal_phase = phase
        self._last_had_issue = bool(
            phase in {"error", "no_input", "interrupted", "cancelled"} or turn.get("dropped_events")
        )

        keep = self.mode == "all" or bool(anomalies)
        if keep:
            self._traces.append(record)
            self._append_ram_jsonl(record)
            return record
        return None

    def _rewrite_ram_jsonl(self) -> None:
        if self.jsonl_path is None:
            return
        with contextlib.suppress(OSError):
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.jsonl_path.with_suffix(".jsonl.tmp")
            content = "".join(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                for row in self._traces
            )
            tmp_path.write_text(content, encoding="utf-8")
            os.replace(tmp_path, self.jsonl_path)
            self._jsonl_lines = len(self._traces)

    def _append_ram_jsonl(self, record: dict[str, Any]) -> None:
        if self.jsonl_path is None:
            return
        with contextlib.suppress(OSError):
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            self._jsonl_lines += 1
        compact_threshold = self.max_entries + max(10, self.max_entries // 4)
        if self._jsonl_lines >= compact_threshold:
            self._rewrite_ram_jsonl()

    def record_event(
        self,
        payload: dict[str, Any],
        event: dict[str, str],
        *,
        dropped: bool = False,
        drop_reason: str = "",
        ts_ms: int | None = None,
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        now_ms = ts_ms if ts_ms is not None else _now_ms()
        raw_phase = str(payload.get("phase") or event.get("phase") or "")
        phase = str(event.get("phase") or raw_phase)
        source = str(payload.get("source") or event.get("source") or "")
        corr_id = str(payload.get("corr_id") or event.get("corr_id") or "")
        pid = str(payload.get("playback_id") or event.get("playback_id") or "")

        if dropped:
            if (
                self._active is not None
                and drop_reason not in {"cue_only", "wake_detector_ready_ignored"}
                and len(self._active["dropped_events"]) < 16
            ):
                self._active["dropped_events"].append(
                    {"phase": raw_phase, "source": source, "reason": drop_reason, "ts_ms": now_ms}
                )
            return None

        if raw_phase == "idle":
            return None

        if self._active is None and phase in VOICE_TERMINAL_PHASES:
            same_corr = bool(corr_id and corr_id == self._last_corr_id)
            same_pb = bool(pid and pid == self._last_playback_id)
            if (same_corr or same_pb) and 0 <= (now_ms - self._last_terminal_ms) <= 5000:
                if self._traces and source and source not in self._traces[-1]["sources"]:
                    self._traces[-1]["sources"].append(source)
                return None

        if raw_phase == "listening" and source != "doubao_asr":
            if self._active is not None and (
                corr_id != self._active.get("corr_id") or self._active.get("terminal_ms") is not None
            ):
                prev = self._active
                self._active = None
                self._finalize_turn(prev, now_ms, reason="superseded")
            if self._active is None:
                self._active = self._new_turn(corr_id, now_ms)
                self._active["listening_ms"] = now_ms

        if self._active is None:
            self._active = self._new_turn(corr_id, now_ms)

        turn = self._active
        if corr_id and turn["corr_id"].startswith("turn-"):
            turn["corr_id"] = corr_id
        if source and source not in turn["sources"]:
            turn["sources"].append(source)

        if source == "doubao_asr":
            turn["interim_count"] += 1
            if turn["first_interim_ms"] is None:
                turn["first_interim_ms"] = now_ms
        if phase == "thinking" and turn["thinking_ms"] is None:
            turn["thinking_ms"] = now_ms
        if raw_phase in SEMANTIC_PHASES and raw_phase not in turn["semantic_phases"]:
            turn["semantic_phases"].append(raw_phase)
        if phase == "speaking" and turn["speaking_ms"] is None:
            turn["speaking_ms"] = now_ms
        if raw_phase == "playback_started" and turn["playback_started_ms"] is None:
            turn["playback_started_ms"] = now_ms

        if pid:
            turn["playback_id"] = pid

        tx = str(event.get("transcript") or payload.get("transcript") or "").strip()
        if tx and tx not in _STATUS_PLACEHOLDER_TEXTS:
            red_tx = redact_pii(tx)[:320]
            turn["transcript"] = red_tx
            turn["transcript_len"] = len(red_tx)

        resp = str(event.get("response") or payload.get("response") or "")
        if resp:
            red_resp = redact_pii(resp)[:320]
            turn["response"] = red_resp
            turn["response_len"] = len(red_resp)

        if phase in VOICE_TERMINAL_PHASES:
            turn["terminal_phase"] = phase
            turn["terminal_ms"] = now_ms
            self._active = None
            return self._finalize_turn(turn, now_ms, reason=phase)
        return None

    def flush_expired(self, *, ts_ms: int | None = None) -> dict[str, Any] | None:
        if not self.enabled or self._active is None:
            return None
        prev = self._active
        self._active = None
        return self._finalize_turn(prev, ts_ms if ts_ms is not None else _now_ms(), reason="expired")

    def snapshot(self, *, include_text: bool = False, limit: int = 50) -> dict[str, Any]:
        lim = max(1, min(int(limit), self.max_entries))
        rows = list(self._traces)[-lim:]
        if not include_text:
            rows = [
                {k: v for k, v in row.items() if k not in {"transcript", "response"}}
                for row in rows
            ]
        return {
            "ok": True,
            "config": self.config_snapshot(),
            "count": len(rows),
            "traces": rows,
        }

    def forget_last(self) -> bool:
        """Drop the most recent trace entry and atomically rewrite the tmpfs JSONL log."""
        if not self._traces:
            return False
        self._traces.pop()
        self._rewrite_ram_jsonl()
        return True
