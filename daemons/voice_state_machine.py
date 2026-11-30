"""Voice turn state machine for kukui-display-agent."""
from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
import datetime as dt
import logging
from typing import Any

try:
    from .asr_endpoint import asr_metrics_realtime_interrupt_ready, asr_metrics_request_key
    from .voice_activity import (
        VOICE_EVENT_MAX_RESPONSE,
        clamp_text,
        now_ms,
        voice_event_from_asr_metrics as _voice_event_from_asr_metrics,
        voice_event_from_payload as _voice_event_from_payload,
        voice_event_is_active,
    )
except ImportError:  # pragma: no cover - flat deployment on target
    from asr_endpoint import asr_metrics_realtime_interrupt_ready, asr_metrics_request_key
    from voice_activity import (
        VOICE_EVENT_MAX_RESPONSE,
        clamp_text,
        now_ms,
        voice_event_from_asr_metrics as _voice_event_from_asr_metrics,
        voice_event_from_payload as _voice_event_from_payload,
        voice_event_is_active,
    )

ASR_METRICS_STALE_PHASES = {"starting", "connect", "streaming", "send_audio"}
DEFAULT_ASR_METRICS_STALE_SECONDS = 30.0
SEMANTIC_TRANSCRIPT_PHASES = {"stt", "thinking", "searching", "executing", "clarifying", "confirming"}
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
LATE_ASR_BLOCKING_PHASES = {
    "thinking",
    "searching",
    "executing",
    "clarifying",
    "confirming",
    "speaking",
    "playback_finished",
    "interrupted",
    "cancelled",
    "no_input",
    "error",
}


def asr_metrics_signature(metrics: dict[str, Any]) -> str:
    """Return fields that should change when an ASR stream makes progress."""
    import json

    keys = (
        "request_id",
        "phase",
        "audio_bytes",
        "frames",
        "response_events",
        "vad_events",
        "interim_results",
        "final_results",
        "vad_start_seen",
        "vad_finished_seen",
        "transcript_chars",
    )
    return json.dumps({key: metrics.get(key) for key in keys}, sort_keys=True, default=str)


def _clock_scale(value: int) -> str:
    if value >= 10**17:
        return "epoch_ns"
    if value >= 10**12:
        return "mono_ns"
    return "sec"


class VoiceStateMachine:
    """Manages active voice turn state, monotonic ordering, expiry, and ASR barge-in."""

    def __init__(
        self,
        *,
        lang: str,
        translate: Callable[..., str],
        logger: logging.Logger,
        eval_traces: Any = None,
        asr_metrics_stale_seconds: float = DEFAULT_ASR_METRICS_STALE_SECONDS,
        on_state_updated: Callable[..., None] | None = None,
        on_expired: Callable[[], None] | None = None,
        on_barge_in: Callable[[dict[str, Any]], Awaitable[Any]] | None = None,
        on_refresh_needed: Callable[[], None] | None = None,
    ) -> None:
        self.lang = lang
        self._translate = translate
        self._logger = logger
        self.eval_traces = eval_traces
        self.asr_metrics_stale_seconds = asr_metrics_stale_seconds
        self._on_state_updated = on_state_updated
        self._on_expired = on_expired
        self._on_barge_in = on_barge_in
        self._on_refresh_needed = on_refresh_needed

        self.voice_event: dict[str, str] | None = None
        self.voice_events: deque[dict[str, Any]] = deque(maxlen=64)
        self.last_live_transcript: str = ""
        self.last_response_text: str = ""
        self._voice_expiry_handle: asyncio.TimerHandle | None = None
        self.last_asr_metrics: dict[str, Any] = {}
        self.last_asr_metrics_signature: str = ""
        self.last_asr_metrics_changed_at: float = 0.0
        self.last_realtime_barge_in_key: str = ""

    def event_from_payload(
        self,
        payload: dict[str, Any] | None,
        *,
        current_ms: int | None = None,
    ) -> dict[str, str]:
        return _voice_event_from_payload(
            payload,
            lang=self.lang,
            current_ms=current_ms,
            translate=self._translate,
        )

    def event_from_asr_metrics(
        self,
        metrics: dict[str, Any] | None,
        *,
        current_ms: int | None = None,
    ) -> dict[str, str] | None:
        return _voice_event_from_asr_metrics(
            metrics,
            lang=self.lang,
            current_ms=current_ms,
            translate=self._translate,
        )

    def status_with_voice_event(self, status: Any) -> dict[str, dict[str, str]]:
        if not voice_event_is_active(self.voice_event):
            if (self.voice_event or {}).get("phase") in {"listening", "stt", "thinking", "speaking"}:
                self.voice_event = self.event_from_payload({"phase": "uncertain", "status": "warning"})
            else:
                self.voice_event = None
            if self.voice_event is None:
                return status.as_sections() if hasattr(status, "as_sections") else status
        if hasattr(status, "as_sections"):
            return status.as_sections(self.voice_event)
        return {**status, "voice_event": self.voice_event or {}}

    def set_voice_event(self, payload: dict[str, Any] | None) -> dict[str, str]:
        if not isinstance(payload, dict):
            raise ValueError("voice event must be an object")
        current = self.voice_event or {}
        source = str(payload.get("source") or "")
        phase = str(payload.get("phase") or "")
        log_corr_id = str(payload.get("corr_id") or current.get("corr_id") or "")
        entry: dict[str, Any] = {
            "received_ms": now_ms(),
            **{
                key: payload[key]
                for key in (
                    "kind",
                    "phase",
                    "source",
                    "corr_id",
                    "emitted_ns",
                    "playback_id",
                    "capture_reason",
                    "cue",
                    "status",
                    "elapsed_ms",
                )
                if key in payload
            },
        }
        self.voice_events.append(entry)

        if not payload.get("corr_id") and payload.get("turn_id"):
            payload = {**payload, "corr_id": str(payload["turn_id"])[:32]}
            log_corr_id = str(payload["corr_id"])

        def _record_drop(
            reason: str,
            *,
            warn: bool = False,
            extra_fields: dict[str, Any] | None = None,
        ) -> dict[str, str]:
            entry["dropped"] = True
            entry["drop_reason"] = reason
            if self.eval_traces is not None:
                self.eval_traces.record_event(payload, current, dropped=True, drop_reason=reason)
            fields: dict[str, Any] = {
                "drop_reason": reason,
                "phase": phase,
                "source": source,
                "current_phase": str(current.get("phase") or ""),
            }
            if extra_fields:
                fields.update(extra_fields)
            extra: dict[str, Any] = {"event": "voice_event_dropped", "fields": fields}
            if log_corr_id:
                extra["corr_id"] = log_corr_id
            if warn:
                self._logger.warning("voice event dropped (%s)", reason, extra=extra)
            else:
                self._logger.debug("voice event ignored (%s)", reason, extra=extra)
            return dict(current)

        if payload.get("kind") == "cue":
            return _record_drop("cue_only", warn=False)
        if payload.get("reason") == "wake_detector_ready" and current.get("phase") in {
            "listening",
            "stt",
            "thinking",
            "speaking",
            "no_input",
            "error",
            "playback_finished",
        }:
            return _record_drop("wake_detector_ready_ignored", warn=False)
        if (
            phase in {"playback_finished", "playback_failed", "playback_stopped"}
            and payload.get("playback_id")
            and current.get("playback_id") != payload["playback_id"]
        ):
            return _record_drop(
                "playback_id_mismatch",
                warn=True,
                extra_fields={
                    "incoming_playback_id": str(payload.get("playback_id") or ""),
                    "current_playback_id": str(current.get("playback_id") or ""),
                },
            )

        cur_source = str(current.get("source") or "")
        if (
            source == "doubao_asr"
            and voice_event_is_active(current)
            and current.get("phase") in LATE_ASR_BLOCKING_PHASES
        ):
            return _record_drop("doubao_asr_late", warn=False)
        if (
            payload.get("emitted_ns")
            and current.get("emitted_ns")
            and voice_event_is_active(current)
            and (not source or not cur_source or source == cur_source)
        ):
            try:
                new_ns = int(payload["emitted_ns"])
                cur_ns = int(current["emitted_ns"])
                if _clock_scale(new_ns) == _clock_scale(cur_ns) and new_ns < cur_ns:
                    return _record_drop(
                        "clock_order_dropped",
                        warn=True,
                        extra_fields={"incoming_ns": str(new_ns), "current_ns": str(cur_ns)},
                    )
            except (ValueError, TypeError):
                return _record_drop(
                    "invalid_emitted_ns",
                    warn=True,
                    extra_fields={"emitted_ns": str(payload.get("emitted_ns") or "")},
                )

        if source == "doubao_asr":
            if voice_event_is_active(current) and current.get("corr_id"):
                payload = {**payload, "corr_id": current["corr_id"]}
            if current.get("phase") == "stt" and phase == "listening":
                phase = "stt"
                payload = {**payload, "phase": "stt"}
            live_text = clamp_text(payload.get("transcript") or payload.get("summary"), 120)
            if live_text and live_text not in _STATUS_PLACEHOLDER_TEXTS:
                self.last_live_transcript = live_text
        elif phase in {"listening", "idle", "no_input", "error"}:
            self.last_live_transcript = ""
            self.last_response_text = ""
        elif phase in SEMANTIC_TRANSCRIPT_PHASES:
            if (
                not payload.get("corr_id")
                and voice_event_is_active(current)
                and current.get("corr_id")
            ):
                payload = {**payload, "corr_id": current["corr_id"]}
            final_text = clamp_text(payload.get("transcript") or payload.get("summary"), 120)
            if final_text and final_text not in _STATUS_PLACEHOLDER_TEXTS:
                self.last_live_transcript = final_text
            elif str(payload.get("transcript") or "").strip() in _STATUS_PLACEHOLDER_TEXTS and self.last_live_transcript:
                payload = {**payload, "transcript": self.last_live_transcript}
            live = self.last_live_transcript
            if live:
                if not payload.get("summary"):
                    payload = {**payload, "summary": live}
                if not payload.get("transcript"):
                    payload = {**payload, "transcript": live}
            if phase == "thinking" and "is_final" not in payload:
                payload = {**payload, "is_final": True}
        elif phase in {"speaking", "playback_started", "playback_finished", "interrupted", "cancelled"}:
            resp_text = clamp_text(payload.get("response"), VOICE_EVENT_MAX_RESPONSE)
            if resp_text:
                self.last_response_text = resp_text
            if self.last_live_transcript and not payload.get("transcript"):
                payload = {**payload, "transcript": self.last_live_transcript}
            if self.last_response_text and not payload.get("response"):
                payload = {**payload, "response": self.last_response_text}
            if not payload.get("playback_id") and current.get("playback_id"):
                payload = {**payload, "playback_id": current["playback_id"]}
            if phase == "playback_started" and self.last_response_text and not payload.get("summary"):
                payload = {**payload, "summary": self.last_response_text}

        prev_phase = str(current.get("phase") or "")
        event = self.event_from_payload(payload)
        self.voice_event = event
        if self.eval_traces is not None:
            self.eval_traces.record_event(payload, event, dropped=False)
        self.schedule_voice_expiry(event)
        if self._on_state_updated is not None:
            self._on_state_updated(source=source, prev_phase=prev_phase, event=event)
        if source != "doubao_asr" and self._on_refresh_needed is not None:
            self._on_refresh_needed()

        new_phase = str(event.get("phase") or "")
        try:
            ttl_ms = max(0, int(event.get("expires_ms", "0")) - now_ms())
        except ValueError:
            ttl_ms = 0
        transcript_val = str(event.get("transcript") or "")
        response_val = str(event.get("response") or "")
        trans_fields: dict[str, Any] = {
            "prev_phase": prev_phase,
            "phase": new_phase,
            "source": str(event.get("source") or source),
            "playback_id": str(event.get("playback_id") or ""),
            "ttl_ms": ttl_ms,
            "has_transcript": bool(transcript_val),
            "transcript_len": len(transcript_val),
            "has_response": bool(response_val),
            "response_len": len(response_val),
            "is_final": str(event.get("is_final") or "").lower() == "true",
        }
        ev_corr = str(event.get("corr_id") or log_corr_id)
        if prev_phase != new_phase or source != "doubao_asr":
            log_extra: dict[str, Any] = {"event": "voice_phase_transition", "fields": trans_fields}
            if ev_corr:
                log_extra["corr_id"] = ev_corr
            self._logger.info(
                "voice phase %s -> %s (%s)",
                prev_phase or "none",
                new_phase,
                trans_fields["source"],
                extra=log_extra,
            )
        else:
            log_extra = {"event": "voice_interim_update", "fields": trans_fields}
            if ev_corr:
                log_extra["corr_id"] = ev_corr
            self._logger.debug("voice interim update (%s)", new_phase, extra=log_extra)
        return event

    def schedule_voice_expiry(self, event: dict[str, str]) -> None:
        handle = self._voice_expiry_handle
        if handle is not None:
            handle.cancel()
            self._voice_expiry_handle = None
        try:
            loop = asyncio.get_running_loop()
            expires_ms = int(event.get("expires_ms", "0"))
        except (RuntimeError, ValueError):
            return
        delay_s = max(0.05, (expires_ms - now_ms()) / 1000.0 + 0.05)
        self._voice_expiry_handle = loop.call_later(delay_s, self.on_voice_event_expired)

    def on_voice_event_expired(self) -> None:
        self._voice_expiry_handle = None
        if voice_event_is_active(self.voice_event):
            return
        prev = self.voice_event or {}
        prev_phase = str(prev.get("phase") or "")
        prev_source = str(prev.get("source") or "")
        prev_corr = str(prev.get("corr_id") or "")
        self.last_live_transcript = ""
        self.last_response_text = ""
        if self.eval_traces is not None:
            self.eval_traces.flush_expired()
        if self._on_expired is not None:
            self._on_expired()
        if prev_phase:
            extra: dict[str, Any] = {
                "event": "voice_event_expired",
                "fields": {"prev_phase": prev_phase, "source": prev_source},
            }
            if prev_corr:
                extra["corr_id"] = prev_corr
            self._logger.info("voice event expired (%s)", prev_phase, extra=extra)

    async def apply_asr_metrics_voice_event(self, metrics: dict[str, Any]) -> None:
        if await self.maybe_barge_in_from_asr_metrics(metrics):
            return
        event = self.event_from_asr_metrics(metrics)
        if event is None:
            return
        if (self.voice_event or {}).get("source") in {"satellite", "snd-command", "doubao_asr"}:
            return
        if voice_event_is_active(self.voice_event) and (self.voice_event or {}).get("phase") not in {
            "listening",
            "stt",
        }:
            return
        self.voice_event = event

    def annotate_asr_metrics_freshness(
        self,
        metrics: dict[str, Any],
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        if not metrics:
            return {}
        current = asyncio.get_running_loop().time() if now is None else now
        annotated = dict(metrics)
        signature = asr_metrics_signature(metrics)
        if signature != self.last_asr_metrics_signature:
            self.last_asr_metrics_signature = signature
            self.last_asr_metrics_changed_at = current
        if self.last_asr_metrics_changed_at <= 0:
            self.last_asr_metrics_changed_at = current
        stable_for_ms = max(0, round((current - self.last_asr_metrics_changed_at) * 1000))
        stale_after_ms = max(0, round(self.asr_metrics_stale_seconds * 1000))
        phase = str(annotated.get("phase") or "")
        stale = phase in ASR_METRICS_STALE_PHASES and stable_for_ms >= stale_after_ms
        annotated["observed_at"] = dt.datetime.now(tz=dt.UTC).isoformat()
        annotated["observed_stable_for_ms"] = stable_for_ms
        annotated["stale_after_ms"] = stale_after_ms
        annotated["stale"] = stale
        if stale:
            endpoint = annotated.get("endpoint") if isinstance(annotated.get("endpoint"), dict) else {}
            annotated["endpoint"] = {
                **endpoint,
                "state": "stale",
                "interrupt_ready": False,
                "terminal": True,
                "reason": "stale_stream",
                "failure_phase": phase or None,
            }
        return annotated

    async def maybe_barge_in_from_asr_metrics(self, metrics: dict[str, Any]) -> bool:
        if not asr_metrics_realtime_interrupt_ready(metrics):
            return False
        if not voice_event_is_active(self.voice_event):
            return False
        if (self.voice_event or {}).get("phase") != "speaking":
            return False
        key = asr_metrics_request_key(metrics)
        if key and key == self.last_realtime_barge_in_key:
            return False
        self.last_realtime_barge_in_key = key
        if self._on_barge_in is not None:
            await self._on_barge_in({"reason": "asr_endpoint", "request_id": key})
        return True
