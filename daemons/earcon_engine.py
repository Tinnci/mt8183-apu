"""Resident preloaded earcon player and fast PID-targeted barge-in helper."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import signal
import time
from pathlib import Path
from typing import Any

LOG = logging.getLogger("earcon-engine")

DEFAULT_SOUNDS_DIR = Path.home() / "wyoming_satellite/sounds"
DEFAULT_FALLBACK_DIR = Path.home() / "wyoming_satellite/fallback_clips"
RUNTIME_DIR = Path("/run/user") / str(os.getuid())
CUE_PID_FILE = RUNTIME_DIR / "kukui-cue.pid"
TTS_PID_FILE = RUNTIME_DIR / "kukui-tts.pid"

CUE_ALIASES: dict[str, tuple[str, str]] = {
    "wake": ("sounds", "awake.wav"),
    "wake_cue_volume": ("sounds", "awake.wav"),
    "awake": ("sounds", "awake.wav"),
    "follow_up": ("sounds", "follow_up.wav"),
    "follow_up_cue_volume": ("sounds", "follow_up.wav"),
    "done": ("sounds", "done.wav"),
    "processing": ("sounds", "processing_loop.wav"),
    "processing_volume": ("sounds", "processing_loop.wav"),
    "processing_loop": ("sounds", "processing_loop.wav"),
    "error": ("sounds", "error.wav"),
    "fallback_volume": ("sounds", "error.wav"),
    "preview": ("sounds", "preview.wav"),
    "tts_volume_day": ("sounds", "preview.wav"),
    "tts_volume_night": ("sounds", "preview.wav"),
    "confirmation": ("fallback", "confirmation.wav"),
    "clarify_room": ("fallback", "clarify_room.wav"),
    "thinking": ("fallback", "thinking.wav"),
    "search": ("fallback", "search.wav"),
    "request_failed": ("fallback", "request_failed.wav"),
    "network_timeout": ("fallback", "network_timeout.wav"),
    "network_unavailable": ("fallback", "network_unavailable.wav"),
    "tts_failed": ("fallback", "tts_failed.wav"),
}


def compute_adaptive_scale(
    base_vol: float,
    room_ctx: dict[str, Any] | None,
    vad_ctx: dict[str, Any] | None,
    *,
    is_night: bool = False,
) -> float:
    """Adapt earcon volume to physical proximity, light level, and ambient noise while capping speaker excursion."""
    max_vol = max(0.2, min(1.0, float(os.environ.get("KUKUI_SPEAKER_MAX_VOLUME", "0.85"))))
    vol = max(0.0, min(max_vol, float(base_vol)))
    room = room_ctx or {}
    vad = vad_ctx or {}
    zone = str(room.get("proximity_zone") or "empty")
    lux = room.get("als_lux")
    dark = is_night or (isinstance(lux, (int, float)) and lux < 15.0)
    if zone == "near" and dark:
        vol *= 0.80
    amb_rms = vad.get("ambient_rms")
    if isinstance(amb_rms, (int, float)) and amb_rms > 250.0:
        vol *= 1.10
    return round(max(0.05, min(max_vol, vol)), 3)


def read_json_snapshot(path: str | Path, max_age_s: float = 15.0) -> dict[str, Any]:
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        ts = data.get("updated_ts")
        if isinstance(ts, (int, float)) and (time.time() - float(ts)) > max_age_s:
            data = {**data, "stale": True}
        return data
    except (OSError, ValueError):
        return {}


_SINK_INPUT_RE = re.compile(r"^Sink Input #(\d+)")
_APP_NAME_RE = re.compile(r'application\.name\s*=\s*"([^"]+)"')


async def _kill_pipewire_streams(prefixes: tuple[str, ...] = ("kukui-tts", "kukui-cue-")) -> int:
    """Terminate matching PipeWire/PulseAudio sink-inputs directly via pactl (race-free)."""
    killed = 0
    try:
        proc = await asyncio.create_subprocess_exec(
            "pactl",
            "list",
            "sink-inputs",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), 0.5)
    except (OSError, TimeoutError, asyncio.CancelledError):
        return 0
    if proc.returncode != 0 or not stdout:
        return 0

    current_id: str | None = None
    matching_ids: list[str] = []
    for raw_line in stdout.decode("utf-8", errors="replace").splitlines():
        m_id = _SINK_INPUT_RE.match(raw_line.strip())
        if m_id:
            current_id = m_id.group(1)
            continue
        if current_id is not None:
            m_app = _APP_NAME_RE.search(raw_line)
            if m_app and m_app.group(1).startswith(prefixes):
                matching_ids.append(current_id)
                current_id = None

    for sid in matching_ids:
        with contextlib.suppress(OSError, TimeoutError):
            kproc = await asyncio.create_subprocess_exec(
                "pactl",
                "kill-sink-input",
                sid,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(kproc.wait(), 0.4)
            if kproc.returncode == 0:
                killed += 1
    return killed


class EarconEngine:
    """Preloads earcon WAVs into RAM (~160 KB) and launches low-latency pw-cat playback."""

    def __init__(
        self,
        sounds_dir: str | Path = DEFAULT_SOUNDS_DIR,
        fallback_dir: str | Path = DEFAULT_FALLBACK_DIR,
        pw_cat: str = "pw-cat",
    ) -> None:
        self.sounds_dir = Path(sounds_dir)
        self.fallback_dir = Path(fallback_dir)
        self.pw_cat = pw_cat
        self.clips: dict[str, bytes] = {}
        self.clip_paths: dict[str, Path] = {}
        self.active_cue_proc: asyncio.subprocess.Process | None = None
        self.active_cue_name: str | None = None
        self._load_all()

    def _load_all(self) -> None:
        for cue, (bucket, filename) in CUE_ALIASES.items():
            base = self.sounds_dir if bucket == "sounds" else self.fallback_dir
            p = base / filename
            if p.is_file():
                self.clip_paths[cue] = p
                if filename not in self.clips:
                    try:
                        self.clips[filename] = p.read_bytes()
                    except OSError:
                        pass
        LOG.info("EarconEngine preloaded %d WAV clips (%d aliases)", len(self.clips), len(self.clip_paths))

    def _write_pid(self, pid: int | None) -> None:
        try:
            CUE_PID_FILE.parent.mkdir(parents=True, exist_ok=True)
            if pid is None:
                CUE_PID_FILE.unlink(missing_ok=True)
            else:
                CUE_PID_FILE.write_text(f"{pid}\n", encoding="utf-8")
        except OSError:
            pass

    async def stop_active(self) -> dict[str, Any]:
        """Stop PipeWire streams, resident cue process, and tracked kukui-tts PID."""
        t0 = time.monotonic()
        cue_killed = False
        tts_killed = False

        pw_killed = await _kill_pipewire_streams(("kukui-tts", "kukui-cue-"))

        proc = self.active_cue_proc
        self.active_cue_proc = None
        self.active_cue_name = None
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
                cue_killed = True
            except ProcessLookupError:
                pass
        for pid_file, flag_name in ((CUE_PID_FILE, "cue"), (TTS_PID_FILE, "tts")):
            try:
                pid_txt = pid_file.read_text(encoding="utf-8").strip()
                pid = int(pid_txt)
                os.kill(pid, signal.SIGTERM)
                if flag_name == "cue":
                    cue_killed = True
                else:
                    tts_killed = True
            except (OSError, ValueError):
                pass
            try:
                pid_file.unlink(missing_ok=True)
            except OSError:
                pass

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        LOG.info(
            "playback stopped (pw=%d cue=%s tts=%s elapsed=%.2fms)",
            pw_killed,
            cue_killed,
            tts_killed,
            elapsed_ms,
            extra={
                "event": "playback_stopped",
                "fields": {
                    "pw_inputs_killed": pw_killed,
                    "cue_killed": cue_killed,
                    "tts_killed": tts_killed,
                    "elapsed_ms": elapsed_ms,
                },
            },
        )
        return {
            "pw_inputs_killed": pw_killed,
            "cue_killed": cue_killed,
            "tts_killed": tts_killed,
            "elapsed_ms": elapsed_ms,
        }

    async def stop_cues_only(self) -> int:
        """Stop active earcons/filler streams without disturbing active kukui-tts playback."""
        killed = await _kill_pipewire_streams(("kukui-cue-", "kukui-fallback"))
        proc = self.active_cue_proc
        self.active_cue_proc = None
        self.active_cue_name = None
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.terminate()
                killed += 1
        try:
            pid = int(CUE_PID_FILE.read_text(encoding="utf-8").strip())
            os.kill(pid, signal.SIGTERM)
            killed += 1
        except (OSError, ValueError):
            pass
        with contextlib.suppress(OSError):
            CUE_PID_FILE.unlink(missing_ok=True)
        return killed

    async def play_cue(
        self,
        cue: str,
        *,
        volume_scale: float = 1.0,
        muted: bool = False,
        interrupt: bool = False,
        sink: str = "kukui_voice_sink",
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        if muted:
            return {"ok": True, "cue": cue, "status": "muted", "volume": 0.0, "elapsed_ms": 0.0}

        bucket_pair = CUE_ALIASES.get(cue)
        wav_path = self.clip_paths.get(cue)
        wav_bytes = self.clips.get(bucket_pair[1]) if bucket_pair else None
        if wav_path is None and wav_bytes is None:
            return {"ok": False, "cue": cue, "status": "unknown_cue", "elapsed_ms": 0.0}

        if interrupt:
            await self.stop_active()
        elif self.active_cue_proc is not None and self.active_cue_proc.returncode is None:
            try:
                self.active_cue_proc.terminate()
            except ProcessLookupError:
                pass

        vol = max(0.05, min(1.0, float(volume_scale)))
        cmd = [
            self.pw_cat,
            "--playback",
            "--target", sink,
            "--volume", f"{vol:.3f}",
            "--latency", "20ms",
            "--media-role", "Communication",
            "--properties", f"application.name=kukui-cue-{cue}",
        ]
        try:
            if wav_bytes is not None:
                cmd.append("-")
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                assert proc.stdin is not None
                proc.stdin.write(wav_bytes)
                await proc.stdin.drain()
                proc.stdin.close()
            else:
                cmd.append(str(wav_path))
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
        except OSError as exc:
            return {"ok": False, "cue": cue, "status": "spawn_error", "error": str(exc), "elapsed_ms": 0.0}

        self.active_cue_proc = proc
        self.active_cue_name = cue
        self._write_pid(proc.pid)

        async def _reap(p: asyncio.subprocess.Process) -> None:
            try:
                await p.wait()
            finally:
                if self.active_cue_proc is p:
                    self.active_cue_proc = None
                    self.active_cue_name = None
                    self._write_pid(None)

        reap_task = asyncio.create_task(_reap(proc))
        if not hasattr(self, "_bg_tasks"):
            self._bg_tasks: set[asyncio.Task[None]] = set()
        self._bg_tasks.add(reap_task)
        reap_task.add_done_callback(self._bg_tasks.discard)
        return {
            "ok": True,
            "cue": cue,
            "status": "playing",
            "volume": vol,
            "pid": proc.pid,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }
