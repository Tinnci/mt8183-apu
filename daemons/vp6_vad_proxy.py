#!/usr/bin/env python3
"""VP6 Core 0 Audio VAD Wyoming Proxy for wyoming-satellite -> wyoming-openwakeword.

Runs 3 quantized INT8 matrix multiplications (Hann DFT basis + 2-layer speech MLP)
per 160 ms audio window on MT8183 VP6 Core 0, gating out quiet bedroom audio and
steady low-frequency AC/fan noise while keeping a zero-clip pre-roll buffer so
wyoming-openwakeword stays primed at ~0% CPU until someone speaks.
"""
from __future__ import annotations

import argparse
import array
import asyncio
from collections import deque
import json
import logging
import math
from pathlib import Path
import signal
import sys
import time
from typing import Optional

from mqtt_lite import MQTTLiteClient, publish_ha_discovery

APU_PATHS = [
    Path(__file__).resolve().parent,
    Path("/opt/mtk-apu"),
    Path(__file__).resolve().parent.parent / "userspace",
]
for _p in APU_PATHS:
    if (_p / "mtk_apu.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mtk_apu import APU_GEMM_FLAG_OUT_I32, APU_GEMM_FLAG_RELU, MTKAPU

LOG = logging.getLogger("vp6-vad-proxy")

# 16 selected DFT bin indices out of 256 samples @ 16 kHz (62.5 Hz / bin):
# - [0..1]   : 62.5 Hz, 125 Hz     (low AC/fan rumble)
# - [2..11]  : 250..2625 Hz        (speech formants F1/F2/F3)
# - [12..13] : 3250 Hz, 3750 Hz    (upper speech / consonants)
# - [14..15] : 4750 Hz, 6000 Hz    (high-frequency hiss)
DFT_BINS = [1, 2, 4, 6, 8, 10, 13, 16, 20, 25, 32, 42, 52, 60, 76, 96]

STATE_IDLE = "idle"
STATE_PRIMING = "priming"
STATE_ACTIVE = "active"
STATE_PASSTHROUGH = "passthrough"

AVAIL_TOPIC = "kukui/vp6_npu/vad/availability"


def _build_hann_dft_weights() -> array.array:
    """Build [256 x 32] INT8 Hann-windowed cos/sin DFT matrix."""
    k_len = 256
    n_cols = len(DFT_BINS) * 2
    w = array.array("b", [0]) * (k_len * n_cols)
    for t in range(k_len):
        hann = 0.5 * (1.0 - math.cos(2.0 * math.pi * t / (k_len - 1)))
        row = t * n_cols
        for bi, kbin in enumerate(DFT_BINS):
            ang = 2.0 * math.pi * kbin * t / k_len
            c = int(round(127.0 * hann * math.cos(ang)))
            s = int(round(127.0 * hann * math.sin(ang)))
            w[row + bi * 2] = max(-127, min(127, c))
            w[row + bi * 2 + 1] = max(-127, min(127, s))
    return w


def _build_vad_mlp() -> tuple[array.array, array.array, array.array, array.array]:
    """Build calibrated 2-layer INT8 Speech-vs-Noise MLP (16 -> 16 -> 2)."""
    # Layer 1: [16 x 16] W1, [16] B1 -> ReLU
    w1 = [0] * (16 * 16)
    b1 = [0] * 16

    # Units 0..5: overlapping multi-band formant detectors across bands [2..13]
    speech_windows = [
        range(2, 6),   # 250 - 625 Hz (F1)
        range(4, 8),   # 500 - 1000 Hz
        range(6, 10),  # 750 - 1560 Hz (F2)
        range(8, 12),  # 1000 - 2625 Hz
        range(10, 14), # 1560 - 3750 Hz (F2/F3)
        range(2, 12),  # Full speech core
    ]
    for u, span in enumerate(speech_windows):
        weight = 14 if len(span) <= 4 else 8
        for f in range(16):
            if f in span:
                w1[f * 16 + u] = weight
            elif f in (0, 1):
                w1[f * 16 + u] = -8
            elif f in (14, 15):
                w1[f * 16 + u] = -7
        b1[u] = -140

    # Units 6..11: peak sub-band energy & harmonic richness detectors
    sub_centers = [2, 4, 6, 8, 10, 12]
    for idx, fc in enumerate(sub_centers):
        u = 6 + idx
        for f in range(16):
            if f in (fc, fc + 1):
                w1[f * 16 + u] = 20
            elif f in (0, 15):
                w1[f * 16 + u] = -9
        b1[u] = -120

    # Units 12..13: low-frequency AC/fan rumble detectors
    for u in (12, 13):
        w1[0 * 16 + u] = 28
        w1[1 * 16 + u] = 26
        for f in range(3, 12):
            w1[f * 16 + u] = -5
        b1[u] = -90

    # Units 14..15: high-frequency hiss / broadband static detectors
    for u in (14, 15):
        w1[14 * 16 + u] = 28
        w1[15 * 16 + u] = 28
        for f in range(2, 10):
            w1[f * 16 + u] = -5
        b1[u] = -80

    # Layer 2: [16 x 2] W2, [2] B2 -> [noise_logit, speech_logit]
    w2 = [0] * (16 * 2)
    b2 = [300, -300]
    for u in range(12):
        w2[u * 2 + 0] = -12
        w2[u * 2 + 1] = 14
    for u in range(12, 16):
        w2[u * 2 + 0] = 24
        w2[u * 2 + 1] = -24

    return (
        array.array("b", w1),
        array.array("i", b1),
        array.array("b", w2),
        array.array("i", b2),
    )


class VP6AudioVAD:
    """Speech VAD running DFT + 2-layer INT8 MLP on MT8183 VP6 Core 0."""

    WINDOW_SAMPLES = 2560  # 160 ms @ 16 kHz
    FRAMES = 8
    FRAME_LEN = 256
    FRAME_STEP = 320

    def __init__(self, core: int = 0) -> None:
        self.core = core
        self.apu = MTKAPU()
        if not self.apu.is_online(core):
            self.apu.close()
            raise RuntimeError(f"VP6 core {core} is offline")
        self.w_dft = _build_hann_dft_weights()
        self.w1, self.b1, self.w2, self.b2 = _build_vad_mlp()
        # Slow-adapting log2 noise floor across the 16 frequency bands
        self.noise_floor = [18.0] * 16
        self.initialized_floor = False

    def close(self) -> None:
        self.apu.close()

    def evaluate(self, pcm_bytes: bytes) -> dict[str, float | int]:
        samples = array.array("h")
        samples.frombytes(pcm_bytes[: self.WINDOW_SAMPLES * 2])
        if sys.byteorder != "little":
            samples.byteswap()
        n = len(samples)
        if n < self.FRAME_LEN:
            return {"score": 0.0, "rms": 0.0, "cycles": 0, "vp6_ms": 0.0}

        peak = 0
        sq_sum = 0.0
        for s in samples:
            a = -s if s < 0 else s
            if a > peak:
                peak = a
            sq_sum += s * s
        rms = math.sqrt(sq_sum / n)

        if peak < 16:
            return {"score": 0.0, "rms": rms, "cycles": 0, "vp6_ms": 0.0}

        # Dynamic shift so peak maps cleanly to [64..127] in int8
        rshift = max(0, peak.bit_length() - 7)
        x_in = array.array("b", [0]) * (self.FRAMES * self.FRAME_LEN)
        for m in range(self.FRAMES):
            base = m * self.FRAME_STEP
            dst = m * self.FRAME_LEN
            if base + self.FRAME_LEN > n:
                base = max(0, n - self.FRAME_LEN)
            for t in range(self.FRAME_LEN):
                val = samples[base + t] >> rshift
                x_in[dst + t] = max(-127, min(127, val))

        t0 = time.monotonic()
        # 1) VP6 Core 0 GEMM_I8: [8 x 256] @ [256 x 32] -> [8 x 32] INT32 DFT bins
        dft_out, cyc1 = self.apu.gemm_i8(
            x_in, self.w_dft, self.FRAMES, 32, self.FRAME_LEN,
            flags=APU_GEMM_FLAG_OUT_I32, core=self.core
        )

        # Compute log2 magnitudes & subtract adaptive noise floor
        log_frames = [[0.0] * 16 for _ in range(self.FRAMES)]
        mean_log = [0.0] * 16
        shift_offset = 2.0 * rshift
        for m in range(self.FRAMES):
            row = m * 32
            for b in range(16):
                re = float(dft_out[row + b * 2])
                im = float(dft_out[row + b * 2 + 1])
                mag_log = 0.5 * math.log2(re * re + im * im + 1.0) + shift_offset
                log_frames[m][b] = mag_log
                mean_log[b] += mag_log
        for b in range(16):
            mean_log[b] /= self.FRAMES

        if not self.initialized_floor:
            self.noise_floor = list(mean_log)
            self.initialized_floor = True

        feats_i8 = array.array("b", [0]) * (self.FRAMES * 16)
        for m in range(self.FRAMES):
            row = m * 16
            for b in range(16):
                excess = max(0.0, log_frames[m][b] - self.noise_floor[b])
                feats_i8[row + b] = min(127, int(round(excess * 14.0)))

        # 2) VP6 Core 0 GEMM_I8 MLP layer 1: [8 x 16] @ [16 x 16] (ReLU)
        h1, cyc2 = self.apu.gemm_i8(
            feats_i8, self.w1, self.FRAMES, 16, 16, bias=self.b1,
            mult=0x40000000, shift=6, flags=APU_GEMM_FLAG_RELU, core=self.core
        )
        # 3) VP6 Core 0 GEMM_I8 MLP layer 2: [8 x 16] @ [16 x 2] -> INT32 logits
        logits, cyc3 = self.apu.gemm_i8(
            h1, self.w2, self.FRAMES, 2, 16, bias=self.b2,
            flags=APU_GEMM_FLAG_OUT_I32, core=self.core
        )
        vp6_ms = (time.monotonic() - t0) * 1000.0

        speech_votes = 0.0
        for m in range(self.FRAMES):
            n_log = logits[m * 2] / 256.0
            s_log = logits[m * 2 + 1] / 256.0
            margin = max(-12.0, min(12.0, s_log - n_log))
            speech_votes += 1.0 / (1.0 + math.exp(-margin))
        score = speech_votes / self.FRAMES

        # Slowly track stationary room/AC/fan background only when NOT speech
        if score < 0.45:
            for b in range(16):
                rate = 0.20 if mean_log[b] < self.noise_floor[b] else 0.02
                self.noise_floor[b] += rate * (mean_log[b] - self.noise_floor[b])

        return {
            "score": score,
            "rms": rms,
            "cycles": cyc1 + cyc2 + cyc3,
            "vp6_ms": vp6_ms,
        }


async def _read_wyoming_frame(
    reader: asyncio.StreamReader,
) -> Optional[tuple[dict, bytes, bytes, bytes]]:
    """Read one complete Wyoming frame, returning (header_dict, raw_line, data_bytes, payload_bytes)."""
    line = await reader.readline()
    if not line:
        return None
    hdr = json.loads(line.decode("utf-8"))
    data_len = int(hdr.get("data_length") or 0)
    payload_len = int(hdr.get("payload_length") or 0)
    data = await reader.readexactly(data_len) if data_len > 0 else b""
    payload = await reader.readexactly(payload_len) if payload_len > 0 else b""
    return hdr, line, data, payload


class WyomingVADProxyServer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.vad_lock = asyncio.Lock()
        self.vad: Optional[VP6AudioVAD] = None
        self._last_vad_err_log = 0.0
        self._vad_was_lost = False
        self.stop_event = asyncio.Event()
        self._mqtt_publish_lock = asyncio.Lock()
        self._mqtt_task_busy = False

        # Live telemetry counters (initialized before MQTT so on_connect can read them)
        self.total_chunks = 0
        self.forwarded_chunks = 0
        self.last_score = 0.0
        self.last_rms = 0.0
        self.last_cycles = 0
        self.last_vp6_ms = 0.0
        self.gate_state = STATE_PASSTHROUGH
        self.last_mqtt_pub = 0.0
        self.last_published_voice: Optional[str] = None

        self._try_init_vad_sync()

        self.mqtt = MQTTLiteClient(
            args.mqtt_host,
            args.mqtt_port,
            client_id="kukui-vp6-vad",
            keepalive=30,
            will_topic=AVAIL_TOPIC,
            will_payload="offline",
            will_retain=True,
            on_connect=self._on_mqtt_connect,
        )

    def _try_init_vad_sync(self) -> bool:
        if self.vad is not None:
            return True
        try:
            self.vad = VP6AudioVAD(core=self.args.core)
            if self._vad_was_lost:
                LOG.info("Recovered VP6 Core %d Audio VAD", self.args.core)
            else:
                LOG.info("Initialized VP6 Core %d Audio VAD", self.args.core)
            self._vad_was_lost = False
            if self.gate_state == STATE_PASSTHROUGH:
                self.gate_state = STATE_IDLE
            return True
        except Exception as exc:
            self._vad_was_lost = True
            now = time.monotonic()
            if (now - self._last_vad_err_log) >= 30.0:
                self._last_vad_err_log = now
                LOG.warning("VP6 Core %d unavailable (%s) -> fail-open passthrough mode", self.args.core, exc)
            return False

    def _drop_vad_sync(self, reason: str) -> None:
        if self.vad is not None:
            try:
                self.vad.close()
            except Exception:
                pass
            self.vad = None
        self._vad_was_lost = True
        self.gate_state = STATE_PASSTHROUGH
        self._last_vad_err_log = time.monotonic()
        LOG.warning("VP6 Core %d VAD error (%s) -> fail-open passthrough mode", self.args.core, reason)

    def _publish_discovery(self, client: Optional[MQTTLiteClient] = None) -> None:
        c = client or self.mqtt
        publish_ha_discovery(
            c,
            "binary_sensor",
            "kukui_vp6_voice_activity",
            {
                "name": "Kukui VP6 Voice Activity",
                "state_topic": "kukui/vp6_npu/vad/voice",
                "availability_topic": AVAIL_TOPIC,
                "payload_available": "online",
                "payload_not_available": "offline",
                "device_class": "sound",
                "payload_on": "ON",
                "payload_off": "OFF",
                "icon": "mdi:microphone-outline",
            },
        )
        publish_ha_discovery(
            c,
            "sensor",
            "kukui_vp6_vad_gate",
            {
                "name": "Kukui VP6 VAD Gate",
                "state_topic": "kukui/vp6_npu/vad/state",
                "json_attributes_topic": "kukui/vp6_npu/vad/attrs",
                "availability_topic": AVAIL_TOPIC,
                "payload_available": "online",
                "payload_not_available": "offline",
                "icon": "mdi:gate",
            },
        )

    def _snapshot_telemetry(self) -> tuple[str, str, dict[str, float | int]]:
        voice_on = "ON" if self.gate_state == STATE_ACTIVE else "OFF"
        fwd_pct = round(100.0 * self.forwarded_chunks / max(1, self.total_chunks), 1)
        attrs: dict[str, float | int] = {
            "forwarded_pct": fwd_pct,
            "speech_score": round(self.last_score, 3),
            "rms": round(self.last_rms, 1),
            "vp6_cycles": self.last_cycles,
            "vp6_ms": round(self.last_vp6_ms, 2),
            "total_chunks": self.total_chunks,
            "forwarded_chunks": self.forwarded_chunks,
        }
        return voice_on, self.gate_state, attrs

    def _publish_snapshot_sync(
        self, client: MQTTLiteClient, voice_on: str, gate_state: str, attrs: dict[str, float | int]
    ) -> None:
        client.publish("kukui/vp6_npu/vad/voice", voice_on, retain=True)
        client.publish("kukui/vp6_npu/vad/state", gate_state, retain=True)
        client.publish("kukui/vp6_npu/vad/attrs", attrs, retain=True)

    def _on_mqtt_connect(self, client: MQTTLiteClient) -> None:
        self._publish_discovery(client)
        client.publish(AVAIL_TOPIC, "online", retain=True)
        voice_on, gate_state, attrs = self._snapshot_telemetry()
        self._publish_snapshot_sync(client, voice_on, gate_state, attrs)
        LOG.info("MQTT connected: published HA discovery and availability=online")

    async def _send_telemetry_async(
        self, voice_on: str, gate_state: str, attrs: dict[str, float | int]
    ) -> None:
        try:
            async with self._mqtt_publish_lock:
                await asyncio.to_thread(self._publish_snapshot_sync, self.mqtt, voice_on, gate_state, attrs)
        except Exception as exc:
            LOG.debug("MQTT telemetry publish error: %s", exc)
        finally:
            self._mqtt_task_busy = False

    def _schedule_telemetry(self, force: bool = False) -> None:
        now = time.monotonic()
        voice_on = "ON" if self.gate_state == STATE_ACTIVE else "OFF"
        if not force and voice_on == self.last_published_voice and (now - self.last_mqtt_pub) < 5.0:
            return
        if self._mqtt_task_busy and not force:
            return
        self.last_published_voice = voice_on
        self.last_mqtt_pub = now
        self._mqtt_task_busy = True
        voice_s, gate_s, attrs = self._snapshot_telemetry()
        asyncio.create_task(self._send_telemetry_async(voice_s, gate_s, attrs))

    async def handle_client(
        self, client_r: asyncio.StreamReader, client_w: asyncio.StreamWriter
    ) -> None:
        peer = client_w.get_extra_info("peername")
        LOG.info("Wyoming client connected: %s", peer)
        up_r: Optional[asyncio.StreamReader] = None
        up_w: Optional[asyncio.StreamWriter] = None

        retry_delays = (0.5, 1.0, 2.0, 2.0, 3.0)
        last_exc: Optional[OSError] = None
        for attempt, delay in enumerate(retry_delays):
            if self.stop_event.is_set() or client_r.at_eof():
                break
            try:
                up_r, up_w = await asyncio.wait_for(
                    asyncio.open_connection(self.args.upstream_host, self.args.upstream_port),
                    timeout=3.0,
                )
                if attempt > 0:
                    LOG.info(
                        "Connected to upstream wakeword %s:%d on attempt %d",
                        self.args.upstream_host, self.args.upstream_port, attempt + 1,
                    )
                break
            except (OSError, asyncio.TimeoutError) as exc:
                last_exc = exc  # type: ignore[assignment]
                if attempt == 0:
                    LOG.warning(
                        "Upstream wakeword %s:%d unavailable (%s); retrying with backoff",
                        self.args.upstream_host, self.args.upstream_port, exc,
                    )
                if attempt + 1 < len(retry_delays):
                    try:
                        await asyncio.wait_for(self.stop_event.wait(), timeout=delay)
                    except asyncio.TimeoutError:
                        pass

        if up_r is None or up_w is None:
            LOG.error(
                "Failed connecting to upstream wakeword %s:%d after %d attempts: %s",
                self.args.upstream_host, self.args.upstream_port, len(retry_delays), last_exc,
            )
            client_w.close()
            try:
                await client_w.wait_closed()
            except Exception:
                pass
            return

        async def pump_upstream_to_client() -> None:
            try:
                while True:
                    frame = await _read_wyoming_frame(up_r)
                    if frame is None:
                        break
                    hdr, line, data, payload = frame
                    if hdr.get("type") == "detection":
                        LOG.info("Upstream wakeword DETECTION: %s", hdr.get("data"))
                    client_w.write(line + data + payload)
                    await client_w.drain()
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                pass

        async def pump_client_to_upstream() -> None:
            pcm_accum = bytearray()
            # Keep ~0.8 s pre-roll chunks (at 32-80 ms/chunk -> ~30 chunks)
            preroll: deque[bytes] = deque(maxlen=self.args.preroll_chunks)
            priming_until = 0.0
            active_until = 0.0
            state = STATE_PASSTHROUGH if self.vad is None else STATE_PRIMING
            stream_rate = 16000
            stream_width = 2
            stream_channels = 1

            try:
                while True:
                    frame = await _read_wyoming_frame(client_r)
                    if frame is None:
                        break
                    hdr, line, data, payload = frame
                    ev_type = hdr.get("type")
                    raw_frame = line + data + payload

                    if ev_type != "audio-chunk":
                        if ev_type == "audio-start":
                            info = json.loads(data.decode("utf-8")) if data else hdr.get("data", {})
                            stream_rate = int(info.get("rate", 16000))
                            stream_width = int(info.get("width", 2))
                            stream_channels = int(info.get("channels", 1))
                            pcm_accum.clear()
                            preroll.clear()
                            now = time.monotonic()
                            if self.vad is None:
                                state = STATE_PASSTHROUGH
                            else:
                                state = STATE_PRIMING
                                priming_until = now + self.args.priming_s
                                active_until = 0.0
                            self.gate_state = state
                            self._schedule_telemetry(force=True)
                        elif ev_type == "audio-stop":
                            pcm_accum.clear()
                            preroll.clear()
                            state = STATE_PASSTHROUGH if self.vad is None else STATE_IDLE
                            self.gate_state = state
                            self._schedule_telemetry(force=True)

                        up_w.write(raw_frame)
                        await up_w.drain()
                        continue

                    # Handle audio-chunk
                    self.total_chunks += 1
                    now = time.monotonic()
                    vad = self.vad

                    # Fail-open or non-16kHz-mono -> direct forward
                    if vad is None or stream_rate != 16000 or stream_width != 2 or stream_channels != 1:
                        prev_gate = self.gate_state
                        state = STATE_PASSTHROUGH
                        self.gate_state = STATE_PASSTHROUGH
                        self.forwarded_chunks += 1
                        up_w.write(raw_frame)
                        await up_w.drain()
                        self._schedule_telemetry(force=(prev_gate != STATE_PASSTHROUGH))
                        continue

                    if state == STATE_PASSTHROUGH:
                        # VP6 Core 0 recovered mid-stream: smoothly re-engage with priming
                        state = STATE_PRIMING
                        priming_until = now + self.args.priming_s
                        active_until = 0.0
                        pcm_accum.clear()
                        preroll.clear()
                        self.gate_state = state
                        LOG.info("VP6 Core %d recovered mid-stream -> re-engaging VAD", self.args.core)
                        self._schedule_telemetry(force=True)
                    elif state == STATE_PRIMING and now >= priming_until:
                        state = STATE_IDLE

                    pcm_accum.extend(payload)
                    win_bytes = VP6AudioVAD.WINDOW_SAMPLES * 2
                    if len(pcm_accum) > win_bytes * 4:
                        del pcm_accum[:-win_bytes]

                    vad_triggered = False
                    if len(pcm_accum) >= win_bytes:
                        # Take 160 ms window
                        window = bytes(pcm_accum[:win_bytes])
                        del pcm_accum[:win_bytes]
                        try:
                            async with self.vad_lock:
                                cur_vad = self.vad
                                if cur_vad is None:
                                    raise RuntimeError("VP6 VAD unavailable")
                                res = await asyncio.to_thread(cur_vad.evaluate, window)
                            self.last_score = float(res["score"])
                            self.last_rms = float(res["rms"])
                            self.last_cycles = int(res["cycles"])
                            self.last_vp6_ms = float(res["vp6_ms"])
                            if self.last_score >= self.args.threshold and self.last_rms >= self.args.min_rms:
                                vad_triggered = True
                        except Exception as exc:
                            async with self.vad_lock:
                                await asyncio.to_thread(self._drop_vad_sync, str(exc))
                            state = STATE_PASSTHROUGH
                            pcm_accum.clear()
                            preroll.clear()
                            self.forwarded_chunks += 1
                            up_w.write(raw_frame)
                            await up_w.drain()
                            self._schedule_telemetry(force=True)
                            continue

                    if vad_triggered:
                        if state == STATE_IDLE:
                            # Flush pre-roll first so start of wake word is never clipped
                            if preroll:
                                for prev in preroll:
                                    up_w.write(prev)
                                    self.forwarded_chunks += 1
                                preroll.clear()
                        state = STATE_ACTIVE
                        active_until = now + self.args.hangover_s
                    elif state == STATE_ACTIVE and now >= active_until:
                        state = STATE_IDLE

                    self.gate_state = state
                    if state in (STATE_PRIMING, STATE_ACTIVE):
                        up_w.write(raw_frame)
                        await up_w.drain()
                        self.forwarded_chunks += 1
                    else:
                        preroll.append(raw_frame)

                    self._schedule_telemetry()
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                pass

        up_task = asyncio.create_task(pump_upstream_to_client())
        dn_task = asyncio.create_task(pump_client_to_upstream())
        done, pending = await asyncio.wait(
            {up_task, dn_task}, return_when=asyncio.FIRST_COMPLETED
        )
        for t in pending:
            t.cancel()
        for t in done:
            _ = t.exception() if not t.cancelled() else None

        for w in (up_w, client_w):
            try:
                w.close()
            except Exception:
                pass
        self.gate_state = STATE_IDLE if self.vad else STATE_PASSTHROUGH
        self._schedule_telemetry(force=True)
        LOG.info("Wyoming client disconnected: %s", peer)

    async def _maintenance_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                await asyncio.wait_for(self.stop_event.wait(), timeout=5.0)
                break
            except asyncio.TimeoutError:
                pass

            try:
                async with self._mqtt_publish_lock:
                    await asyncio.to_thread(self.mqtt.maybe_keepalive)
            except Exception as exc:
                LOG.debug("MQTT maintenance error: %s", exc)

            if self.vad is None:
                async with self.vad_lock:
                    recovered = await asyncio.to_thread(self._try_init_vad_sync)
                if recovered:
                    self._schedule_telemetry(force=True)

    async def serve(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self.stop_event.set)
            except NotImplementedError:
                pass

        await asyncio.to_thread(self.mqtt.ensure_connected)
        maint_task = asyncio.create_task(self._maintenance_loop())

        server = await asyncio.start_server(
            self.handle_client, self.args.listen_host, self.args.listen_port
        )
        addrs = ", ".join(str(s.getsockname()) for s in server.sockets)
        LOG.info(
            "Listening on %s -> upstream %s:%d (threshold=%.2f, min_rms=%.0f, hangover=%.1fs)",
            addrs,
            self.args.upstream_host,
            self.args.upstream_port,
            self.args.threshold,
            self.args.min_rms,
            self.args.hangover_s,
        )
        try:
            async with server:
                await self.stop_event.wait()
        finally:
            LOG.info("Shutting down VP6 VAD proxy cleanly")
            maint_task.cancel()
            try:
                await maint_task
            except asyncio.CancelledError:
                pass
            async with self.vad_lock:
                if self.vad is not None:
                    self.vad.close()
                    self.vad = None
            async with self._mqtt_publish_lock:
                await asyncio.to_thread(self.mqtt.disconnect, True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MT8183 VP6 Core 0 Audio VAD Wyoming Proxy")
    p.add_argument("--listen-host", default="127.0.0.1")
    p.add_argument("--listen-port", type=int, default=10401)
    p.add_argument("--upstream-host", default="127.0.0.1")
    p.add_argument("--upstream-port", type=int, default=10400)
    p.add_argument("--core", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.55)
    p.add_argument("--min-rms", type=float, default=90.0)
    p.add_argument("--priming-s", type=float, default=1.6)
    p.add_argument("--hangover-s", type=float, default=2.5)
    p.add_argument("--preroll-chunks", type=int, default=30)
    p.add_argument("--mqtt-host", default="127.0.0.1")
    p.add_argument("--mqtt-port", type=int, default=1883)
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    proxy = WyomingVADProxyServer(args)
    try:
        asyncio.run(proxy.serve())
    except KeyboardInterrupt:
        pass
    finally:
        if proxy.vad is not None:
            proxy.vad.close()
        proxy.mqtt.close()


if __name__ == "__main__":
    main()
