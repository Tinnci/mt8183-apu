#!/usr/bin/env python3
"""Launcher wrapper for wyoming_satellite: structured logging, SIGUSR1/2 handlers, UDS/HTTP hooks, and in-proc snd."""
from __future__ import annotations

import array
import asyncio
import atexit
from collections import deque
import contextlib
import datetime as dt
import json
import logging
import math
import os
from pathlib import Path
import runpy
import shutil
import signal
import sys
import time
from typing import Any, Callable, ClassVar, Optional, Union
from urllib.parse import urlsplit
import uuid

OPT_DIR = Path("/opt/mtk-apu")
if OPT_DIR.is_dir() and str(OPT_DIR) not in sys.path:
    sys.path.insert(0, str(OPT_DIR))

try:
    from structured_log import configure_logging
except ImportError:  # pragma: no cover
    configure_logging = None

_LEVEL_MAP = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def _resolve_startup_level(argv: list[str]) -> tuple[int, bool]:
    debug_flag = "--debug" in argv
    if debug_flag:
        return logging.DEBUG, True
    raw = os.environ.get("WYOMING_LOG_LEVEL") or os.environ.get("KUKUI_LOG_LEVEL") or "INFO"
    return _LEVEL_MAP.get(raw.strip().upper(), logging.INFO), False


def pcm_level(data: bytes, sample_width: int = 2) -> float:
    """Return bounded PCM RMS amplitude (0.0..1.0), matching audio-level.py."""
    usable = len(data) - (len(data) % sample_width)
    if usable <= 0:
        return 0.0
    samples = array.array("h" if sample_width == 2 else "i")
    samples.frombytes(data[:usable])
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0.0
    mean_sq = sum(value * value for value in samples) / len(samples)
    return min(1.0, math.sqrt(mean_sq) / float(2 ** (sample_width * 8 - 1)))


class _SatelliteAudioEnv:
    """Mtime-cached reader for ~/.config/kukui-display/satellite.env playback settings."""

    def __init__(self, env_path: Path | None = None) -> None:
        self.env_path = env_path or Path(
            os.environ.get("KUKUI_VOICE_ENV", str(Path.home() / ".config" / "kukui-display" / "satellite.env"))
        )
        self._cached_mtime_ns: int = -1
        self._values: dict[str, str] = {}

    def _load(self) -> dict[str, str]:
        try:
            st = self.env_path.stat()
            if st.st_mtime_ns == self._cached_mtime_ns:
                return self._values
            parsed: dict[str, str] = {}
            for raw in self.env_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                parsed[k.strip()] = v.strip().strip('"').strip("'")
            self._values = parsed
            self._cached_mtime_ns = st.st_mtime_ns
        except OSError:
            pass
        return self._values

    def get(self, key: str, default: str) -> str:
        env_vals = self._load()
        if key in os.environ and os.environ[key] != "":
            return os.environ[key]
        val = env_vals.get(key)
        return val if val not in (None, "") else default

    def playback_params(self, *, now_hour: int | None = None) -> dict[str, Any]:
        sink = self.get("KUKUI_SND_SINK", "kukui_voice_sink")
        device = self.get("KUKUI_SND_DEVICE", "default")
        muted = self.get("KUKUI_AUDIO_MUTED", "0") == "1"
        night_mode = self.get("KUKUI_NIGHT_MODE", "0") == "1"
        vol_day = float(self.get("KUKUI_TTS_VOLUME_DAY", "1.0"))
        vol_night = float(self.get("KUKUI_TTS_VOLUME_NIGHT", "0.72"))
        day_start = int(self.get("KUKUI_TTS_DAY_START_HOUR", "7"))
        night_start = int(self.get("KUKUI_TTS_NIGHT_START_HOUR", "22"))
        if night_mode:
            target = vol_night
        else:
            hour = dt.datetime.now().hour if now_hour is None else now_hour
            if day_start <= night_start:
                is_day = day_start <= hour < night_start
            else:
                is_day = hour >= day_start or hour < night_start
            target = vol_day if is_day else vol_night
        effective_volume = 0.0 if muted else target
        max_vol = max(0.2, min(1.0, float(self.get("KUKUI_TTS_MAX_VOLUME", "0.85"))))
        if not muted:
            effective_volume = min(effective_volume, max_vol)
        return {
            "sink": sink,
            "device": device,
            "muted": muted,
            "target_volume": target,
            "effective_volume": effective_volume,
            "set_volume": self.get("KUKUI_TTS_SET_VOLUME", "1") == "1",
        }


class _CaptureAudioMonitor:
    """In-process capture RMS publisher (active only while streaming), pre-roll buffer, and no-speech guard."""

    def __init__(
        self,
        *,
        logger: logging.Logger,
        runtime_dir: Path | None = None,
        preroll_ms: float | None = None,
        no_speech_timeout_s: float | None = None,
        no_speech_rms: float | None = None,
    ) -> None:
        self.logger = logger
        uid = os.getuid() if hasattr(os, "getuid") else 10000
        self._runtime_dir = runtime_dir or Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{uid}"))
        self._level_path = self._runtime_dir / "kukui-capture-level"
        self._level_tmp = self._level_path.with_suffix(f".{os.getpid()}.tmp")
        self.preroll_ms = float(
            os.environ.get("KUKUI_PREROLL_MS", "450") if preroll_ms is None else preroll_ms
        )
        self.no_speech_timeout_s = float(
            os.environ.get("KUKUI_NO_SPEECH_TIMEOUT_S", "5.0")
            if no_speech_timeout_s is None
            else no_speech_timeout_s
        )
        self.no_speech_rms = float(
            os.environ.get("KUKUI_NO_SPEECH_RMS_THRESHOLD", "0.012")
            if no_speech_rms is None
            else no_speech_rms
        )
        self._preroll_bytes_cap = max(0, int(16000 * 2 * max(0.0, self.preroll_ms) / 1000.0))
        self._preroll_chunks: deque[tuple[Any, bytes]] = deque()
        self._preroll_bytes = 0
        self._stream_started_at = 0.0
        self._speech_seen = False
        self._last_level_us = 0
        self._streaming = False

    def push_idle_chunk(self, event: Any, audio_bytes: bytes) -> None:
        if self._preroll_bytes_cap <= 0 or not audio_bytes:
            return
        self._preroll_chunks.append((event, audio_bytes))
        self._preroll_bytes += len(audio_bytes)
        while self._preroll_bytes > self._preroll_bytes_cap and len(self._preroll_chunks) > 1:
            _, dropped = self._preroll_chunks.popleft()
            self._preroll_bytes -= len(dropped)

    def start_stream(self) -> list[Any]:
        self._streaming = True
        self._stream_started_at = time.monotonic()
        self._speech_seen = False
        self._last_level_us = 0
        chunks = [ev for ev, _ in self._preroll_chunks]
        self._preroll_chunks.clear()
        self._preroll_bytes = 0
        return chunks

    def stop_stream(self) -> None:
        was_streaming = self._streaming
        self._streaming = False
        self._speech_seen = False
        if was_streaming or self._level_path.exists():
            with contextlib.suppress(OSError):
                self._level_tmp.unlink(missing_ok=True)
                self._level_path.unlink(missing_ok=True)

    def process_streaming_chunk(self, audio_bytes: bytes, *, sample_width: int = 2) -> bool:
        """Update capture RMS while streaming; return True if no-speech guard elapsed cleanly."""
        if not self._streaming:
            self.start_stream()
        rms = pcm_level(audio_bytes, sample_width)
        if rms >= self.no_speech_rms:
            self._speech_seen = True

        now_us = time.monotonic_ns() // 1000
        if now_us - self._last_level_us >= 80000:
            self._last_level_us = now_us
            with contextlib.suppress(OSError):
                self._level_tmp.write_text(f"{now_us} {rms:.8f}\n", encoding="ascii")
                self._level_tmp.replace(self._level_path)

        if (
            self.no_speech_timeout_s > 0
            and not self._speech_seen
            and (time.monotonic() - self._stream_started_at) >= self.no_speech_timeout_s
        ):
            self.logger.info(
                "local VAD no-speech guard triggered after %.2fs",
                self.no_speech_timeout_s,
                extra={
                    "event": "voice_no_speech_abort",
                    "fields": {"timeout_s": self.no_speech_timeout_s, "threshold": self.no_speech_rms},
                },
            )
            return True
        return False


def _is_no_text_recognized_error(text: str) -> bool:
    raw = text.strip()
    if not raw:
        return False
    if raw == "No text recognized":
        return True
    if raw.startswith("{"):
        with contextlib.suppress(ValueError, TypeError):
            obj = json.loads(raw)
            if isinstance(obj, dict):
                data = obj.get("data") if isinstance(obj.get("data"), dict) else obj
                code = str(data.get("code") or "").strip().lower()
                msg = str(data.get("text") or "").strip().lower()
                if code == "stt-no-text-recognized" or msg == "no text recognized":
                    return True
    return False


def build_voice_event_payload(kind: str, text: str = "") -> dict[str, object]:
    """Mirror voice-event.py payload normalization without writing raw text to logs."""
    summary = ""
    transcript = ""
    response = ""
    is_final = False
    if kind == "transcript":
        cleaned = " ".join(text.strip().split())
        if cleaned:
            kind = "thinking"
            transcript = cleaned[:120]
            summary = transcript
            is_final = True
        else:
            kind = "no_input"
    elif kind == "synthesize":
        cleaned = " ".join(text.strip().split())
        kind = "speaking"
        if cleaned:
            response = cleaned[:240]
            summary = response
    elif kind == "error":
        kind = "no_input" if _is_no_text_recognized_error(text) else "error"
    payload: dict[str, object] = {"source": "satellite", "phase": kind, "status": "ok"}
    if summary:
        payload["summary"] = summary
    if transcript:
        payload["transcript"] = transcript
        payload["is_final"] = is_final
    if response:
        payload["response"] = response
    return payload


class _AgentKeepAliveClient:
    """Minimal asyncio HTTP/1.1 keep-alive client preferring host UDS (agent.sock) with TCP fallback."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        socket_path: str | Path | None = None,
        timeout: float = 0.25,
    ) -> None:
        raw_env_url = os.environ.get("KUKUI_AGENT_URL") or os.environ.get("AGENT_BASE_URL")
        raw = base_url or raw_env_url or "http://127.0.0.1:10710"
        parsed = urlsplit(raw)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = int(parsed.port or 10710)
        self.prefix = parsed.path.rstrip("/")
        self.timeout = timeout

        if socket_path is not None:
            self.socket_path: Path | None = Path(socket_path) if str(socket_path).strip() else None
        elif base_url is not None or raw_env_url:
            # Explicit URL overrides automatic Unix socket selection.
            raw_sock = os.environ.get("KUKUI_AGENT_SOCKET", "").strip()
            self.socket_path = Path(raw_sock) if raw_sock and raw_sock.lower() not in {"none", "off", "0"} else None
        else:
            raw_sock = os.environ.get("KUKUI_AGENT_SOCKET")
            if raw_sock is None:
                rt = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
                self.socket_path = rt / "kukui-display" / "agent.sock"
            elif raw_sock.strip().lower() in {"", "none", "off", "0"}:
                self.socket_path = None
            else:
                self.socket_path = Path(raw_sock.strip())

        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._using_unix: bool = False
        self._lock = asyncio.Lock()

    def _close_locked(self) -> None:
        if self._writer is not None:
            with contextlib.suppress(Exception):
                self._writer.close()
        self._reader = None
        self._writer = None
        self._using_unix = False

    async def _open_locked(self) -> None:
        self._close_locked()
        if self.socket_path is not None and self.socket_path.exists():
            try:
                self._reader, self._writer = await asyncio.wait_for(
                    asyncio.open_unix_connection(str(self.socket_path)),
                    self.timeout,
                )
                self._using_unix = True
                return
            except OSError:
                self._close_locked()
        self._reader, self._writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port),
            self.timeout,
        )
        self._using_unix = False

    async def _send_once(
        self,
        path: str,
        body_bytes: bytes,
        headers: dict[str, str],
    ) -> tuple[int, str]:
        if self._reader is None or self._writer is None or self._writer.is_closing():
            await self._open_locked()
        assert self._reader is not None and self._writer is not None
        full_path = f"{self.prefix}{path}" if self.prefix else path
        host_hdr = "localhost" if self._using_unix else f"{self.host}:{self.port}"
        req_lines = [
            f"POST {full_path} HTTP/1.1",
            f"Host: {host_hdr}",
            f"Content-Length: {len(body_bytes)}",
            "Connection: keep-alive",
        ]
        for k, v in headers.items():
            req_lines.append(f"{k}: {v}")
        raw_req = ("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8") + body_bytes
        self._writer.write(raw_req)
        await asyncio.wait_for(self._writer.drain(), self.timeout)

        status_line = await asyncio.wait_for(self._reader.readline(), self.timeout)
        if not status_line:
            raise ConnectionError("EOF from agent")
        parts = status_line.decode("ascii", "replace").strip().split(" ", 2)
        if len(parts) < 2 or not parts[1].isdigit():
            raise ValueError(f"bad HTTP status line: {parts!r}")
        status_code = int(parts[1])

        content_len = 0
        close_after = False
        while True:
            hdr = await asyncio.wait_for(self._reader.readline(), self.timeout)
            if not hdr or hdr in {b"\r\n", b"\n"}:
                break
            decoded = hdr.decode("ascii", "replace").strip()
            if ":" in decoded:
                name, val = decoded.split(":", 1)
                low = name.strip().lower()
                if low == "content-length":
                    with contextlib.suppress(ValueError):
                        content_len = max(0, int(val.strip()))
                elif low == "connection" and val.strip().lower() == "close":
                    close_after = True

        if content_len > 0:
            await asyncio.wait_for(self._reader.readexactly(content_len), self.timeout)
        if close_after:
            self._close_locked()
        return status_code, f"http_{status_code}"

    async def post_json(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        corr_id: str = "",
        client_name: str = "wyoming-satellite",
    ) -> tuple[bool, str, float]:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else b""
        headers = {"X-Kukui-Client": client_name}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if corr_id:
            headers["X-Correlation-Id"] = corr_id

        t0 = time.monotonic()
        async with self._lock:
            for attempt in range(2):
                try:
                    code, detail = await self._send_once(path, body_bytes, headers)
                    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    return (200 <= code < 300), detail, latency_ms
                except Exception as exc:
                    self._close_locked()
                    if attempt == 0:
                        continue
                    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    return False, str(exc) or type(exc).__name__, latency_ms
        return False, "unreachable", round((time.monotonic() - t0) * 1000.0, 2)


class _ProcStatusProxy:
    """Expose underlying subprocess while overriding returncode to 0 after intentional barge-in."""

    def __init__(self, proc: Any, *, is_aborted: Callable[[], bool]) -> None:
        self._real = proc
        self._is_aborted = is_aborted

    @property
    def returncode(self) -> int | None:
        rc = self._real.returncode
        if self._is_aborted() and rc is not None:
            return 0
        return rc

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


class _InprocSndClient:
    """In-process replacement for snd-command-wrapper.sh + audio-level.py + curl."""

    _active_clients: ClassVar[set[_InprocSndClient]] = set()

    def __init__(
        self,
        rate: int,
        width: int,
        channels: int,
        program: str,
        program_args: list[str],
        *,
        logger: logging.Logger,
        get_client: Callable[[], _AgentKeepAliveClient],
        get_corr_id: Callable[[], str],
        env_cfg: _SatelliteAudioEnv | None = None,
        runtime_dir: Path | None = None,
    ) -> None:
        from wyoming.audio import AudioChunkConverter

        self.rate = rate
        self.width = width
        self.channels = channels
        self.program = program
        self.program_args = program_args
        self.logger = logger
        self._get_client = get_client
        self._get_corr_id = get_corr_id
        self._env_cfg = env_cfg or _SatelliteAudioEnv()
        uid = os.getuid() if hasattr(os, "getuid") else 10000
        self._runtime_dir = runtime_dir or Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{uid}"))
        self._pid_file = self._runtime_dir / "kukui-tts.pid"
        self._level_path = self._runtime_dir / "kukui-playback-level"
        self._level_tmp = self._level_path.with_suffix(f".{os.getpid()}.tmp")

        self._chunk_converter = AudioChunkConverter(rate, width, channels)
        self._proc: Any = None
        self._real_proc: Any = None
        self._aborted = False
        self._playback_id = ""
        self._backend = "pw-cat"
        self._last_level_us = 0
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    @classmethod
    def abort_all_active(cls) -> int:
        count = 0
        for client in list(cls._active_clients):
            if client.abort():
                count += 1
        return count

    def abort_from_signal(self) -> bool:
        """Async-signal-safe fast abort triggered from SIGUSR1 handler."""
        if self._aborted:
            return False
        self._aborted = True
        proc = self._real_proc
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                os.kill(proc.pid, signal.SIGTERM)
        return True

    def abort(self) -> bool:
        already = self._aborted
        self._aborted = True
        proc = self._real_proc
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.terminate()
            if proc.stdin is not None:
                with contextlib.suppress(Exception):
                    proc.stdin.close()
        with contextlib.suppress(OSError):
            self._pid_file.unlink(missing_ok=True)
        return not already

    def _build_command(self) -> tuple[str, list[str], dict[str, Any]]:
        params = self._env_cfg.playback_params()
        pw_cat = os.environ.get("PW_CAT", "pw-cat")
        if shutil.which(pw_cat):
            vol = f"{params['effective_volume']:.4f}".rstrip("0").rstrip(".") or "0"
            if "." not in vol and vol == "0":
                vol = "0"
            return (
                "pw-cat",
                [
                    pw_cat,
                    "--playback",
                    "--target",
                    str(params["sink"]),
                    "--volume",
                    vol,
                    "--latency",
                    "40ms",
                    "--media-role",
                    "Communication",
                    "--properties",
                    "application.name=kukui-tts",
                    "--raw",
                    "--rate",
                    str(self.rate),
                    "--channels",
                    str(self.channels),
                    "--format",
                    "s16" if self.width == 2 else "s32",
                    "-",
                ],
                params,
            )
        aplay = os.environ.get("APLAY", "aplay")
        return (
            "aplay",
            [
                aplay,
                "-q",
                "-D",
                str(params["device"]),
                "-r",
                str(self.rate),
                "-c",
                str(self.channels),
                "-f",
                "S16_LE" if self.width == 2 else "S32_LE",
                "-t",
                "raw",
            ],
            params,
        )

    async def _post_snd_event(self, phase: str, status: str) -> bool:
        corr_id = self._get_corr_id()
        payload: dict[str, Any] = {
            "playback_id": self._playback_id,
            "emitted_ns": str(time.monotonic_ns()),
            "source": "snd-command",
            "phase": phase,
            "status": status,
        }
        if corr_id:
            payload["corr_id"] = corr_id
        ok, detail, _lat = await self._get_client().post_json(
            "/api/v1/voice/event",
            payload,
            corr_id=corr_id,
            client_name="snd-command",
        )
        if not ok:
            self.logger.warning(
                "snd event post failed",
                extra={
                    "event": "snd_event_post_failed",
                    "corr_id": corr_id,
                    "fields": {"phase": phase, "playback_id": self._playback_id, "error": detail, "inproc": True},
                },
            )
        return ok

    def _publish_level_throttled(self, data: bytes) -> None:
        now_us = time.monotonic_ns() // 1000
        if now_us - self._last_level_us < 80000:
            return
        self._last_level_us = now_us
        lvl = pcm_level(data, self.width)
        with contextlib.suppress(OSError):
            self._level_tmp.write_text(f"{now_us} {lvl:.8f}\n", encoding="ascii")
            self._level_tmp.replace(self._level_path)

    async def connect(self) -> None:
        self._aborted = False
        self._last_level_us = 0
        self._playback_id = str(time.monotonic_ns())
        self._runtime_dir.mkdir(parents=True, exist_ok=True)
        self._backend, argv, params = self._build_command()
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self._real_proc = proc
        self._proc = _ProcStatusProxy(proc, is_aborted=lambda: self._aborted)
        _InprocSndClient._active_clients.add(self)
        with contextlib.suppress(OSError):
            self._pid_file.write_text(f"{proc.pid}\n", encoding="ascii")

        corr_id = self._get_corr_id()
        self.logger.info(
            "TTS playback started",
            extra={
                "event": "snd_playback_started",
                "corr_id": corr_id,
                "fields": {
                    "playback_id": self._playback_id,
                    "backend": self._backend,
                    "rate": self.rate,
                    "volume": str(params["target_volume"]),
                    "inproc": True,
                },
            },
        )
        task = asyncio.create_task(self._post_snd_event("playback_started", "raw"))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def write_event(self, event: Any) -> None:
        from wyoming.audio import AudioChunk

        if self._aborted or self._real_proc is None or self._real_proc.stdin is None:
            return
        if not AudioChunk.is_type(event.type):
            return
        chunk = self._chunk_converter.convert(AudioChunk.from_event(event))
        try:
            self._real_proc.stdin.write(chunk.audio)
            await self._real_proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError):
            if self._aborted:
                return
            raise
        self._publish_level_throttled(chunk.audio)

    async def disconnect(self) -> None:
        _InprocSndClient._active_clients.discard(self)
        proc = self._real_proc
        try:
            if proc is not None and proc.returncode is None:
                if proc.stdin is not None:
                    with contextlib.suppress(Exception):
                        proc.stdin.close()
                await proc.wait()
        except ProcessLookupError:
            pass
        finally:
            with contextlib.suppress(OSError):
                self._pid_file.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                self._level_tmp.unlink(missing_ok=True)
                self._level_path.unlink(missing_ok=True)
            for t in list(self._bg_tasks):
                with contextlib.suppress(Exception):
                    await t
            self._real_proc = None
            self._proc = None

        if proc is None:
            return
        corr_id = self._get_corr_id()
        rc = proc.returncode or 0
        if self._aborted:
            self.logger.info(
                "TTS playback aborted",
                extra={
                    "event": "snd_playback_aborted",
                    "corr_id": corr_id,
                    "fields": {"playback_id": self._playback_id, "backend": self._backend, "inproc": True},
                },
            )
        elif rc == 0:
            http_ok = await self._post_snd_event("playback_finished", "ok")
            self.logger.info(
                "TTS playback finished",
                extra={
                    "event": "snd_playback_finished",
                    "corr_id": corr_id,
                    "fields": {
                        "playback_id": self._playback_id,
                        "backend": self._backend,
                        "exit_code": 0,
                        "http_ok": http_ok,
                        "inproc": True,
                    },
                },
            )
        else:
            self.logger.warning(
                "TTS playback exited non-zero",
                extra={
                    "event": "snd_playback_failed",
                    "corr_id": corr_id,
                    "fields": {
                        "playback_id": self._playback_id,
                        "backend": self._backend,
                        "exit_code": rc,
                        "inproc": True,
                    },
                },
            )
            await self._post_snd_event("playback_failed", str(rc))

    async def __aenter__(self) -> _InprocSndClient:
        await self.connect()
        return self

    async def __aexit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        await self.disconnect()


class _InprocHookDispatcher:
    """In-process replacement for voice-event.py, wake-display.sh, and disconnect grace timer."""

    def __init__(self, logger: logging.Logger, orig_runner: Any) -> None:
        self.logger = logger
        self.orig_runner = orig_runner
        self._client: _AgentKeepAliveClient | None = None
        self._corr_id: str = ""
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._disconnect_grace_task: asyncio.Task[None] | None = None
        self._grace_seconds = float(os.environ.get("KUKUI_DISCONNECT_GRACE_SECONDS", "5.0"))
        runtime_dir = Path(os.environ.get("XDG_RUNTIME_DIR", "/run/user/10000"))
        self._corr_path = runtime_dir / "kukui-display" / "voice-corr-id"
        self._vp6_snap_path = runtime_dir / "vp6-vad.json"
        self._last_vp6_corr_id: str = ""

    def _get_client(self) -> _AgentKeepAliveClient:
        if self._client is None:
            self._client = _AgentKeepAliveClient()
        return self._client

    def _get_corr_id(self) -> str:
        return self._corr_id

    def _read_fresh_vp6_corr_id(self, *, max_age_s: float = 15.0) -> str:
        """Adopt a fresh, unconsumed corr_id published by vp6_vad_proxy."""
        try:
            snap = json.loads(self._vp6_snap_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        cid = str(snap.get("last_detection_corr_id") or "").strip()
        if not cid or cid == self._last_vp6_corr_id:
            return ""
        try:
            det_ts = float(snap.get("last_detection_ts") or 0.0)
        except (TypeError, ValueError):
            return ""
        if det_ts <= 0.0 or (time.time() - det_ts) > max_age_s:
            return ""
        self._last_vp6_corr_id = cid
        return cid

    def _resolve_corr_id(self, kind: str, *, capture_reason: str = "") -> str:
        if kind != "listening" and self._corr_id:
            return self._corr_id
        cid = ""
        if kind == "listening" and capture_reason != "follow_up":
            cid = self._read_fresh_vp6_corr_id()
        if not cid:
            cid = uuid.uuid4().hex[:8]
        self._corr_id = cid
        with contextlib.suppress(OSError):
            self._corr_path.parent.mkdir(parents=True, exist_ok=True)
            self._corr_path.write_text(cid, encoding="utf-8")
        return cid

    def on_server_connected(self) -> bool:
        """Cancel pending disconnect audio error if HA reconnects within the grace window."""
        task = self._disconnect_grace_task
        if task is not None and not task.done():
            task.cancel()
            self._disconnect_grace_task = None
            self.logger.info(
                "HA reconnected within disconnect grace window; alert suppressed",
                extra={"event": "voice_disconnect_grace_cancelled", "fields": {"grace_s": self._grace_seconds}},
            )
            return True
        self._disconnect_grace_task = None
        return False

    async def _run_disconnect_grace(self, command: list[str], command_input: Any) -> None:
        try:
            await asyncio.sleep(max(0.0, self._grace_seconds))
        except asyncio.CancelledError:
            return
        self._disconnect_grace_task = None
        self.logger.warning(
            "HA remained disconnected after %.1fs grace; playing error alert",
            self._grace_seconds,
            extra={"event": "voice_disconnect_grace_expired", "fields": {"grace_s": self._grace_seconds}},
        )
        await self.orig_runner(command, command_input)

    @staticmethod
    def _resolve_fallback_script_path(script_name: str) -> str:
        base_dir = Path(__file__).resolve().parent
        # Fall back to standard wyoming_satellite dir when running from /opt/mtk-apu in tests.
        if not (base_dir / script_name).exists():
            alt = Path.home() / "wyoming_satellite" / script_name
            if alt.exists():
                base_dir = alt.parent
        return str(base_dir / script_name)

    async def _fallback_script(self, script_name: str, arg: str, *, wait: bool) -> None:
        script = await asyncio.to_thread(self._resolve_fallback_script_path, script_name)
        proc = await asyncio.create_subprocess_exec(
            "/bin/sh",
            script,
            arg,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        if wait:
            await proc.wait()

    async def _wake_display_task(self, corr_id: str) -> None:
        ok, detail, latency_ms = await self._get_client().post_json(
            "/api/v1/display/wake",
            {"source": "LOCAL_VOICE", "reason": "wake_word"},
            corr_id=corr_id,
        )
        if not ok:
            self.logger.warning(
                "wake display request failed (%s)",
                detail,
                extra={
                    "event": "wake_display_failed",
                    "corr_id": corr_id,
                    "fields": {"error": detail, "latency_ms": latency_ms, "inproc": True},
                },
            )

    async def dispatch(
        self,
        command: Optional[list[str]],
        command_input: Optional[Union[str, Any]] = None,
    ) -> None:
        if not command:
            return

        joined = " ".join(command)
        if "voice-error.sh" in joined and command[-1] == "disconnected":
            if self._grace_seconds > 0:
                if self._disconnect_grace_task is None or self._disconnect_grace_task.done():
                    self.logger.info(
                        "HA disconnected; starting %.1fs grace timer",
                        self._grace_seconds,
                        extra={"event": "voice_disconnect_grace_started", "fields": {"grace_s": self._grace_seconds}},
                    )
                    self._disconnect_grace_task = asyncio.create_task(
                        self._run_disconnect_grace(command, command_input)
                    )
                return

        if "wake-display.sh" in joined:
            cid = self._corr_id
            task = asyncio.create_task(self._wake_display_task(cid))
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)
            return

        if "voice-event.py" in joined:
            kind = command[-1]
            if kind == "connected":
                self.on_server_connected()
                return
            text = ""
            if command_input is not None:
                if hasattr(command_input, "event"):
                    text = json.dumps(command_input.event().to_dict(), ensure_ascii=False)
                else:
                    text = str(command_input)
            if kind not in {"listening", "transcript", "synthesize", "error"}:
                text = ""

            payload = build_voice_event_payload(kind, text)
            payload["emitted_ns"] = str(time.monotonic_ns())
            capture_reason = (
                "follow_up" if kind == "listening" and text.strip() == "follow_up" else "wake"
            )
            corr_id = self._resolve_corr_id(kind, capture_reason=capture_reason)
            payload["corr_id"] = corr_id
            if kind == "listening":
                payload["capture_reason"] = capture_reason
            if kind == "idle":
                payload["reason"] = "wake_detector_ready"

            cue = None
            if payload["phase"] == "error":
                cue = "error"
            elif kind == "listening":
                cue = payload.get("capture_reason")
            elif kind == "stt":
                cue = "done"
            if cue is not None:
                payload["request_cue"] = cue

            ok, detail, latency_ms = await self._get_client().post_json(
                "/api/v1/voice/event",
                payload,
                corr_id=corr_id,
            )
            phase = str(payload.get("phase") or kind)
            meta_fields: dict[str, Any] = {
                "kind": kind,
                "phase": phase,
                "transcript_len": len(str(payload.get("transcript") or "")),
                "response_len": len(str(payload.get("response") or "")),
                "cue": str(cue or ""),
                "latency_ms": latency_ms,
                "inproc": True,
            }
            if ok:
                level_fn = self.logger.debug if kind in {"stt", "idle"} else self.logger.info
                level_fn(
                    "voice hook %s -> %s",
                    kind,
                    phase,
                    extra={"event": "voice_hook", "corr_id": corr_id, "fields": meta_fields},
                )
                return

            self.logger.warning(
                "voice hook %s -> %s failed to post to agent",
                kind,
                phase,
                extra={"event": "voice_event_post_failed", "corr_id": corr_id, "fields": {**meta_fields, "error": detail}},
            )
            if payload["phase"] == "error":
                await self._fallback_script("voice-error.sh", "error", wait=True)
            elif cue is not None:
                await self._fallback_script("play-cue.sh", str(cue), wait=False)
            return

        await self.orig_runner(command, command_input)


def _install_inproc_hooks(logger: logging.Logger) -> tuple[bool, bool]:
    inproc_hooks = os.environ.get("WYOMING_INPROC_HOOKS", "1") != "0"
    inproc_snd = os.environ.get("WYOMING_INPROC_SND", "1") != "0"
    if not inproc_hooks and not inproc_snd:
        return False, False
    try:
        import wyoming_satellite.utils.misc as _misc
        import wyoming_satellite.satellite as _sat
    except ImportError:
        return False, False

    orig_runner = _misc.run_event_command
    dispatcher = _InprocHookDispatcher(logger, orig_runner)
    capture_mon = _CaptureAudioMonitor(logger=logger)

    async def _post_wake_barge_in(corr_id: str) -> None:
        await dispatcher._get_client().post_json(
            "/api/v1/voice/barge-in",
            {"reason": "wake_word_barge_in"},
            corr_id=corr_id,
        )

    if inproc_hooks:
        _misc.run_event_command = dispatcher.dispatch  # type: ignore[assignment]
        _sat.run_event_command = dispatcher.dispatch  # type: ignore[assignment]

        # Cancel the disconnect grace timer immediately whenever HA reconnects or sends events.
        orig_trigger_connected = _sat.SatelliteBase.trigger_server_connected
        orig_event_from_server = _sat.SatelliteBase.event_from_server
        orig_wake_from_server = _sat.WakeStreamingSatellite.event_from_server
        orig_wake_from_mic = _sat.WakeStreamingSatellite.event_from_mic
        orig_wake_from_wake = _sat.WakeStreamingSatellite.event_from_wake
        orig_wake_disconnected = _sat.WakeStreamingSatellite.trigger_server_disonnected

        async def _wrapped_connected(self_sat: Any) -> None:
            dispatcher.on_server_connected()
            await orig_trigger_connected(self_sat)

        async def _wrapped_event_from_server(self_sat: Any, event: Any) -> None:
            dispatcher.on_server_connected()
            await orig_event_from_server(self_sat, event)

        async def _wrapped_wake_from_server(self_sat: Any, event: Any) -> None:
            dispatcher.on_server_connected()
            await orig_wake_from_server(self_sat, event)
            if not getattr(self_sat, "is_streaming", False):
                capture_mon.stop_stream()

        async def _wrapped_wake_disconnected(self_sat: Any) -> None:
            capture_mon.stop_stream()
            await orig_wake_disconnected(self_sat)

        async def _wrapped_wake_from_wake(self_sat: Any, event: Any) -> None:
            from wyoming.wake import Detection

            was_streaming = bool(getattr(self_sat, "is_streaming", False))
            if Detection.is_type(event.type) and _InprocSndClient._active_clients:
                aborted = _InprocSndClient.abort_all_active()
                if aborted > 0:
                    logger.info(
                        "wake word aborted active TTS playback (%d stream)",
                        aborted,
                        extra={"event": "wake_barge_in_abort", "fields": {"aborted": aborted}},
                    )
                    task = asyncio.create_task(_post_wake_barge_in(dispatcher._get_corr_id()))
                    dispatcher._bg_tasks.add(task)
                    task.add_done_callback(dispatcher._bg_tasks.discard)

            await orig_wake_from_wake(self_sat, event)
            if not was_streaming and getattr(self_sat, "is_streaming", False):
                preroll = capture_mon.start_stream()
                for chunk_ev in preroll:
                    await self_sat.event_to_server(chunk_ev)

        async def _wrapped_wake_from_mic(
            self_sat: Any,
            event: Any,
            audio_bytes: Optional[bytes] = None,
        ) -> None:
            from wyoming.audio import AudioChunk, AudioStop

            if AudioChunk.is_type(event.type):
                raw = audio_bytes
                if raw is None:
                    raw = AudioChunk.from_event(event).audio
                if not getattr(self_sat, "is_streaming", False):
                    capture_mon.push_idle_chunk(event, raw)
                elif not getattr(self_sat, "microphone_muted", False) and not getattr(self_sat, "_is_paused", False):
                    if capture_mon.process_streaming_chunk(raw):
                        self_sat.is_streaming = False
                        capture_mon.stop_stream()
                        await self_sat.event_to_server(AudioStop().event())
                        await self_sat.trigger_streaming_stop()
                        if not getattr(self_sat, "_is_paused", False):
                            await self_sat._send_wake_detect()
                        return

            await orig_wake_from_mic(self_sat, event, audio_bytes)

        _sat.SatelliteBase.trigger_server_connected = _wrapped_connected  # type: ignore[method-assign]
        _sat.SatelliteBase.event_from_server = _wrapped_event_from_server  # type: ignore[method-assign]
        _sat.WakeStreamingSatellite.event_from_server = _wrapped_wake_from_server  # type: ignore[method-assign]
        _sat.WakeStreamingSatellite.trigger_server_disonnected = _wrapped_wake_disconnected  # type: ignore[method-assign]
        _sat.WakeStreamingSatellite.event_from_wake = _wrapped_wake_from_wake  # type: ignore[method-assign]
        _sat.WakeStreamingSatellite.event_from_mic = _wrapped_wake_from_mic  # type: ignore[method-assign]

    installed_snd = False
    if inproc_snd:
        orig_snd_cls = _sat.SndProcessAsyncClient

        def _snd_client_factory(
            rate: int,
            width: int,
            channels: int,
            program: str,
            program_args: list[str],
        ) -> Any:
            if program.endswith("snd-command-wrapper.sh"):
                return _InprocSndClient(
                    rate,
                    width,
                    channels,
                    program,
                    program_args,
                    logger=logger,
                    get_client=dispatcher._get_client,
                    get_corr_id=dispatcher._get_corr_id,
                )
            return orig_snd_cls(rate, width, channels, program, program_args)

        _sat.SndProcessAsyncClient = _snd_client_factory  # type: ignore[assignment]
        installed_snd = True

    return inproc_hooks, installed_snd


def _write_pid_file() -> None:
    uid = os.getuid() if hasattr(os, "getuid") else 10000
    rt = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{uid}"))
    pid_path = rt / "wyoming-satellite.pid"
    with contextlib.suppress(OSError):
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text(f"{os.getpid()}\n", encoding="ascii")

    def _cleanup() -> None:
        with contextlib.suppress(OSError):
            pid_path.unlink(missing_ok=True)

    atexit.register(_cleanup)


def main() -> None:
    logger = logging.getLogger("wyoming-satellite")
    level, debug_flag = _resolve_startup_level(sys.argv[1:])
    if configure_logging is not None:
        logger = configure_logging("wyoming-satellite", level=level)
        # Prevent third-party modules calling basicConfig() from overriding our formatter.
        logging.basicConfig = lambda *args, **kwargs: None  # type: ignore[assignment]

        def _toggle_debug(_signum: int, _frame: object) -> None:
            root = logging.getLogger()
            next_level = logging.INFO if root.level <= logging.DEBUG else logging.DEBUG
            root.setLevel(next_level)
            logger.info(
                "log level changed via SIGUSR2",
                extra={
                    "event": "log_level_changed",
                    "fields": {"level": logging.getLevelName(next_level), "reason": "SIGUSR2"},
                },
            )

        def _abort_playback(_signum: int, _frame: object) -> None:
            for client in list(_InprocSndClient._active_clients):
                client.abort_from_signal()
            with contextlib.suppress(RuntimeError):
                loop = asyncio.get_running_loop()
                loop.call_soon_threadsafe(_InprocSndClient.abort_all_active)

        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, _abort_playback)
        if hasattr(signal, "SIGUSR2"):
            signal.signal(signal.SIGUSR2, _toggle_debug)

    _write_pid_file()
    inproc_hooks, inproc_snd = _install_inproc_hooks(logger)
    logger.info(
        "starting wyoming-satellite",
        extra={
            "event": "startup",
            "fields": {
                "level": logging.getLevelName(level),
                "debug_flag": debug_flag,
                "inproc_hooks": inproc_hooks,
                "inproc_snd": inproc_snd,
            },
        },
    )

    sys.argv = ["wyoming_satellite", *sys.argv[1:]]
    runpy.run_module("wyoming_satellite", run_name="__main__")


if __name__ == "__main__":
    main()
