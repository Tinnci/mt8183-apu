#!/usr/bin/env python3
"""Unit tests for wyoming_log_wrapper.py (UDS keep-alive, in-proc snd/RMS/abort, disconnect grace)."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import types

DAEMONS_DIR = Path(__file__).resolve().parents[1] / "daemons"
sys.path.insert(0, str(DAEMONS_DIR))

if "wyoming" not in sys.modules:
    wyoming_mod = types.ModuleType("wyoming")
    wyoming_audio = types.ModuleType("wyoming.audio")

    class _AudioChunk:
        def __init__(self, rate: int = 22050, width: int = 2, channels: int = 1, audio: bytes = b"") -> None:
            self.rate = rate
            self.width = width
            self.channels = channels
            self.audio = audio

        @staticmethod
        def is_type(t: str) -> bool:
            return t == "audio-chunk"

        @classmethod
        def from_event(cls, ev: object) -> _AudioChunk:
            return ev  # type: ignore[return-value]

        @property
        def type(self) -> str:
            return "audio-chunk"

    class _AudioChunkConverter:
        def __init__(self, rate: int, width: int, channels: int) -> None:
            self.rate = rate
            self.width = width
            self.channels = channels

        def convert(self, chunk: _AudioChunk) -> _AudioChunk:
            return chunk

    wyoming_audio.AudioChunk = _AudioChunk
    wyoming_audio.AudioChunkConverter = _AudioChunkConverter
    wyoming_mod.audio = wyoming_audio
    sys.modules["wyoming"] = wyoming_mod
    sys.modules["wyoming.audio"] = wyoming_audio

from wyoming.audio import AudioChunk  # noqa: E402
from wyoming_log_wrapper import (  # noqa: E402
    _AgentKeepAliveClient,
    _CaptureAudioMonitor,
    _InprocHookDispatcher,
    _InprocSndClient,
    _SatelliteAudioEnv,
    pcm_level,
)


def test_pcm_level_and_audio_env() -> None:
    assert pcm_level(b"", 2) == 0.0
    sine_bytes = b"".join(struct.pack("<h", int(16384 * math.sin(i / 5.0))) for i in range(400))
    rms = pcm_level(sine_bytes, 2)
    assert 0.30 < rms < 0.42

    with tempfile.TemporaryDirectory() as tmp:
        env_file = Path(tmp) / "satellite.env"
        env_file.write_text(
            "KUKUI_SND_SINK=kukui_voice_sink\nKUKUI_TTS_VOLUME_DAY=1.0\n"
            "KUKUI_TTS_VOLUME_NIGHT=0.4\nKUKUI_TTS_DAY_START_HOUR=7\nKUKUI_TTS_NIGHT_START_HOUR=22\n",
            encoding="utf-8",
        )
        cfg = _SatelliteAudioEnv(env_file)
        # 1.0 day volume is capped at KUKUI_TTS_MAX_VOLUME (0.85) for speaker AEC linearity
        assert cfg.playback_params(now_hour=12)["effective_volume"] == 0.85
        assert cfg.playback_params(now_hour=23)["effective_volume"] == 0.4
        env_file.write_text("KUKUI_AUDIO_MUTED=1\nKUKUI_TTS_VOLUME_DAY=0.85\n", encoding="utf-8")
        os.utime(env_file, (env_file.stat().st_atime, env_file.stat().st_mtime + 2))
        assert cfg.playback_params(now_hour=12)["effective_volume"] == 0.0


def test_capture_monitor_preroll_rms_and_nospeech() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        mon = _CaptureAudioMonitor(
            logger=logging.getLogger("test-cap"),
            runtime_dir=tdir,
            preroll_ms=100,
            no_speech_timeout_s=0.05,
            no_speech_rms=0.05,
        )
        # Idle audio stays in pre-roll buffer with zero tmpfs writes
        c1 = AudioChunk(audio=b"\x00" * 1600)
        c2 = AudioChunk(audio=b"\x01" * 1600)
        c3 = AudioChunk(audio=b"\x02" * 1600)
        mon.push_idle_chunk(c1, c1.audio)
        mon.push_idle_chunk(c2, c2.audio)
        mon.push_idle_chunk(c3, c3.audio)
        assert not (tdir / "kukui-capture-level").exists()

        # Transition to streaming flushes bounded pre-roll (<= 3200 B for 100ms @ 16k/s16)
        flushed = mon.start_stream()
        assert len(flushed) == 2
        assert flushed == [c2, c3]

        # Quiet streaming writes RMS snapshot and trips no-speech guard after 50ms
        quiet = b"\x00" * 640
        assert mon.process_streaming_chunk(quiet) is False
        assert (tdir / "kukui-capture-level").is_file()
        import time as _t
        _t.sleep(0.06)
        assert mon.process_streaming_chunk(quiet) is True

        # Loud speech suppresses no-speech guard
        flushed2 = mon.start_stream()
        assert flushed2 == []
        loud = b"".join(struct.pack("<h", 8000) for _ in range(320))
        assert mon.process_streaming_chunk(loud) is False
        _t.sleep(0.06)
        assert mon.process_streaming_chunk(loud) is False

        # Stopping stream unlinks tmpfs RMS file
        mon.stop_stream()
        assert not (tdir / "kukui-capture-level").exists()


def test_uds_client_and_inproc_snd_playback_and_abort() -> None:
    async def _run() -> None:
        received: list[dict] = []

        async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                while line := await reader.readline():
                    if not line.strip():
                        break
                    clen = 0
                    while hdr := await reader.readline():
                        if hdr in {b"\r\n", b"\n"}:
                            break
                        if hdr.lower().startswith(b"content-length:"):
                            clen = int(hdr.split(b":", 1)[1].strip())
                    body = json.loads((await reader.readexactly(clen)).decode("utf-8")) if clen else {}
                    received.append(body)
                    resp = b'{"ok":true}'
                    writer.write(
                        f"HTTP/1.1 200 OK\r\nContent-Length: {len(resp)}\r\nConnection: keep-alive\r\n\r\n".encode()
                        + resp
                    )
                    await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            sock = tdir / "agent.sock"
            srv = await asyncio.start_unix_server(_handle, path=str(sock))
            client = _AgentKeepAliveClient(socket_path=sock)
            logger = logging.getLogger("test-wlw")

            async with srv:
                # 1. Normal playback via mocked player subprocess
                snd = _InprocSndClient(
                    22050, 2, 1, "snd-command-wrapper.sh", [],
                    logger=logger,
                    get_client=lambda: client,
                    get_corr_id=lambda: "turn99",
                    runtime_dir=tdir,
                )
                snd._build_command = lambda: ("pw-cat", [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"], {"target_volume": 0.9})  # type: ignore[method-assign]
                await snd.connect()
                assert (tdir / "kukui-tts.pid").is_file()
                sine = b"".join(struct.pack("<h", 8000) for _ in range(1000))
                await snd.write_event(AudioChunk(audio=sine))
                assert (tdir / "kukui-playback-level").is_file()
                await snd.disconnect()
                assert not (tdir / "kukui-tts.pid").exists()
                assert not (tdir / "kukui-playback-level").exists()

                phases = [r.get("phase") for r in received]
                assert "playback_started" in phases
                assert "playback_finished" in phases
                assert all(r.get("corr_id") == "turn99" for r in received)

                # 2. Fast barge-in abort suppresses playback_failed & presents returncode 0
                received.clear()
                snd2 = _InprocSndClient(
                    22050, 2, 1, "snd-command-wrapper.sh", [],
                    logger=logger,
                    get_client=lambda: client,
                    get_corr_id=lambda: "turn100",
                    runtime_dir=tdir,
                )
                snd2._build_command = lambda: ("pw-cat", [sys.executable, "-c", "import time; time.sleep(10)"], {"target_volume": 0.9})  # type: ignore[method-assign]
                await snd2.connect()
                proc_proxy = snd2._proc
                assert _InprocSndClient.abort_all_active() == 1
                await snd2.disconnect()
                assert proc_proxy.returncode == 0
                assert "playback_failed" not in [r.get("phase") for r in received]
                client._close_locked()

    asyncio.run(_run())


def test_disconnect_grace_timer() -> None:
    async def _run() -> None:
        ran_orig: list[list[str]] = []

        async def _orig(cmd, _inp=None):
            ran_orig.append(cmd)

        old_grace = os.environ.get("KUKUI_DISCONNECT_GRACE_SECONDS")
        os.environ["KUKUI_DISCONNECT_GRACE_SECONDS"] = "0.08"
        try:
            disp = _InprocHookDispatcher(logging.getLogger("test-grace"), _orig)
            # Reconnect within grace cancels alert
            await disp.dispatch(["/home/user/wyoming_satellite/voice-error.sh", "disconnected"])
            await asyncio.sleep(0.02)
            assert disp.on_server_connected() is True
            await asyncio.sleep(0.1)
            assert ran_orig == []

            # Staying disconnected triggers fallback alert
            await disp.dispatch(["/home/user/wyoming_satellite/voice-error.sh", "disconnected"])
            await asyncio.sleep(0.14)
            assert len(ran_orig) == 1
            assert ran_orig[0][-1] == "disconnected"
        finally:
            if old_grace is None:
                os.environ.pop("KUKUI_DISCONNECT_GRACE_SECONDS", None)
            else:
                os.environ["KUKUI_DISCONNECT_GRACE_SECONDS"] = old_grace

    asyncio.run(_run())


def test_no_text_recognized_json_maps_to_no_input() -> None:
    from wyoming_log_wrapper import build_voice_event_payload

    p1 = build_voice_event_payload(
        "error",
        '{"type":"error","data":{"text":"No text recognized","code":"stt-no-text-recognized"}}',
    )
    assert p1["phase"] == "no_input"
    p2 = build_voice_event_payload(
        "error",
        '{"type":"error","data":{"text":"speech-to-text failed","code":"stt-stream-failed"}}',
    )
    assert p2["phase"] == "error"


def test_vp6_corr_id_adoption_and_expiry() -> None:
    import json
    import tempfile
    import time
    from pathlib import Path

    from wyoming_log_wrapper import _InprocHookDispatcher

    with tempfile.TemporaryDirectory() as tmp:
        rt = Path(tmp)
        old_xdg = os.environ.get("XDG_RUNTIME_DIR")
        os.environ["XDG_RUNTIME_DIR"] = tmp
        try:
            async def _noop(*_a, **_kw):
                return None

            disp = _InprocHookDispatcher(logging.getLogger("test"), _noop)
            snap = rt / "vp6-vad.json"

            # 1. Fresh VP6 detection corr_id is adopted once on wake listening
            snap.write_text(
                json.dumps({"last_detection_corr_id": "vp6abc12", "last_detection_ts": time.time()}),
                encoding="utf-8",
            )
            assert disp._resolve_corr_id("listening", capture_reason="wake") == "vp6abc12"
            assert disp._corr_path.read_text(encoding="utf-8") == "vp6abc12"
            # Non-listening phase reuses active turn corr_id
            assert disp._resolve_corr_id("transcript") == "vp6abc12"

            # 2. Second wake does not reuse already-consumed ID
            second = disp._resolve_corr_id("listening", capture_reason="wake")
            assert second != "vp6abc12" and len(second) == 8

            # 3. follow_up does not consume a fresh VP6 wake ID
            snap.write_text(
                json.dumps({"last_detection_corr_id": "vp6def34", "last_detection_ts": time.time()}),
                encoding="utf-8",
            )
            fu = disp._resolve_corr_id("listening", capture_reason="follow_up")
            assert fu != "vp6def34"
            assert disp._resolve_corr_id("listening", capture_reason="wake") == "vp6def34"

            # 4. Expired detection (>15s) is ignored
            snap.write_text(
                json.dumps({"last_detection_corr_id": "vp6old99", "last_detection_ts": time.time() - 30.0}),
                encoding="utf-8",
            )
            expired = disp._resolve_corr_id("listening", capture_reason="wake")
            assert expired != "vp6old99" and len(expired) == 8
        finally:
            if old_xdg is None:
                os.environ.pop("XDG_RUNTIME_DIR", None)
            else:
                os.environ["XDG_RUNTIME_DIR"] = old_xdg


def main() -> None:
    test_pcm_level_and_audio_env()
    test_capture_monitor_preroll_rms_and_nospeech()
    test_uds_client_and_inproc_snd_playback_and_abort()
    test_disconnect_grace_timer()
    test_no_text_recognized_json_maps_to_no_input()
    test_vp6_corr_id_adoption_and_expiry()
    print("ALL WYOMING LOG WRAPPER TESTS PASSED!")


if __name__ == "__main__":
    main()
