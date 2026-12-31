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
import os
from pathlib import Path
import signal
import sys
import time
from typing import Optional
import uuid

from mqtt_lite import MQTTLiteClient, publish_ha_discovery

try:
    from structured_log import new_corr_id
except ImportError:  # pragma: no cover
    def new_corr_id() -> str:
        return uuid.uuid4().hex[:8]

APU_PATHS = [
    Path(__file__).resolve().parent,
    Path("/opt/mtk-apu"),
    Path(__file__).resolve().parent.parent / "userspace",
]
for _p in APU_PATHS:
    if (_p / "mtk_apu.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mtk_apu import APU_GEMM_FLAG_OUT_I32, APU_GEMM_FLAG_RELU, MTKAPU

try:
    from vp6_microwakeword import (
        DEFAULT_CONFIG_PATH as MWW_CONFIG_PATH,
        DEFAULT_FE_LIB_PATH as MWW_FE_LIB_PATH,
        DEFAULT_MODEL_PATH as MWW_MODEL_PATH,
        VP6FusedMicroWakeWord,
        VP6MicroWakeWord,
    )
except Exception:
    VP6FusedMicroWakeWord = None  # type: ignore[misc,assignment]
    VP6MicroWakeWord = None  # type: ignore[misc,assignment]
    MWW_MODEL_PATH = Path("/opt/mtk-apu/models/alexa.tflite")
    MWW_CONFIG_PATH = Path("/opt/mtk-apu/models/alexa.json")
    MWW_FE_LIB_PATH = Path("/opt/mtk-apu/libmicro_frontend.so")

VAD_MODEL_PATH = MWW_MODEL_PATH.with_name("vad.tflite")
VAD_CONFIG_PATH = MWW_CONFIG_PATH.with_name("vad.json")
DEFAULT_MWW_RUNTIME_CONFIG_PATH = Path.home() / ".config" / "kukui-display" / "vp6-mww-config.json"

try:
    from structured_log import configure_logging
except ImportError:  # pragma: no cover - standalone fallback
    def configure_logging(service: str, level: int = logging.INFO, use_syslog_prefix=None) -> logging.Logger:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        return logging.getLogger(service)

LOG = logging.getLogger("vp6-vad-proxy")
_VALID_LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def _resolve_log_level(debug_flag: bool) -> int:
    if debug_flag:
        return logging.DEBUG
    raw = os.environ.get("VP6_LOG_LEVEL") or os.environ.get("KUKUI_LOG_LEVEL") or "INFO"
    return _VALID_LOG_LEVELS.get(raw.strip().upper(), logging.INFO)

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
STATE_NATIVE_MWW = "native_mww"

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

    def __init__(self, core: int = 0, apu: Optional[MTKAPU] = None) -> None:
        self.core = core
        self._owns_apu = apu is None
        self.apu = MTKAPU() if apu is None else apu
        if not self.apu.is_online(core):
            if self._owns_apu:
                self.apu.close()
            raise RuntimeError(f"VP6 core {core} is offline")
        self.w_dft = _build_hann_dft_weights()
        self.w1, self.b1, self.w2, self.b2 = _build_vad_mlp()
        # Slow-adapting log2 noise floor across the 16 frequency bands
        self.noise_floor = [18.0] * 16
        self.initialized_floor = False

    def close(self) -> None:
        if self._owns_apu:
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


def _encode_wyoming_frame(ev_type: str, data: Optional[dict] = None) -> bytes:
    """Serialize a Wyoming JSONL event header (with data_length when data is non-empty)."""
    if data:
        data_bytes = json.dumps(data, separators=(",", ":")).encode("utf-8")
        hdr = {"type": ev_type, "version": "1.5.2", "data_length": len(data_bytes)}
        return json.dumps(hdr, separators=(",", ":")).encode("utf-8") + b"\n" + data_bytes
    hdr = {"type": ev_type, "version": "1.5.2"}
    return json.dumps(hdr, separators=(",", ":")).encode("utf-8") + b"\n"


def _pcm16_rms(payload: bytes) -> float:
    """Compute RMS amplitude for little-endian 16-bit signed mono PCM."""
    n = len(payload) >> 1
    if n <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(payload[: n << 1])
    if sys.byteorder != "little":
        samples.byteswap()
    return math.sqrt(sum(s * s for s in samples) / n)


MWW_SENSITIVITY_PRESETS: dict[str, dict[str, object]] = {
    "conservative": {
        "cutoff": 0.90,
        "window": 5,
        "vad_min_score": 0.30,
        "vad_bypass_prob": 0.985,
        "vad_gate": True,
    },
    "balanced": {
        "cutoff": 0.84,
        "window": 5,
        "vad_min_score": 0.20,
        "vad_bypass_prob": 0.90,
        "vad_gate": True,
    },
    "sensitive": {
        "cutoff": 0.78,
        "window": 4,
        "vad_min_score": 0.15,
        "vad_bypass_prob": 0.86,
        "vad_gate": True,
    },
    "high": {
        "cutoff": 0.72,
        "window": 4,
        "vad_min_score": 0.0,
        "vad_bypass_prob": 0.0,
        "vad_gate": False,
    },
}


def resolve_mww_sensitivity_settings(args: argparse.Namespace) -> dict[str, object]:
    """Resolve effective microWakeWord sensitivity settings from preset, env, and CLI overrides."""
    raw_preset = getattr(args, "mww_sensitivity", None) or os.environ.get("VP6_MWW_SENSITIVITY") or "balanced"
    preset_name = str(raw_preset).strip().lower()
    if preset_name not in MWW_SENSITIVITY_PRESETS:
        preset_name = "balanced"
    preset = dict(MWW_SENSITIVITY_PRESETS[preset_name])

    cutoff = getattr(args, "mww_cutoff", None)
    if cutoff is None and os.environ.get("VP6_MWW_CUTOFF"):
        cutoff = float(os.environ["VP6_MWW_CUTOFF"])
    window = getattr(args, "mww_window", None)
    if window is None and os.environ.get("VP6_MWW_WINDOW"):
        window = int(os.environ["VP6_MWW_WINDOW"])
    vad_min = getattr(args, "mww_vad_min_score", None)
    if vad_min is None and os.environ.get("VP6_MWW_VAD_MIN_SCORE"):
        vad_min = float(os.environ["VP6_MWW_VAD_MIN_SCORE"])
    vad_bypass = getattr(args, "mww_vad_bypass_prob", None)
    if vad_bypass is None and os.environ.get("VP6_MWW_VAD_BYPASS_PROB"):
        vad_bypass = float(os.environ["VP6_MWW_VAD_BYPASS_PROB"])

    no_vad_gate = bool(getattr(args, "no_mww_vad_gate", False)) or (
        os.environ.get("VP6_NO_MWW_VAD_GATE", "").strip().lower() in {"1", "true", "yes"}
    )

    return {
        "preset": preset_name,
        "cutoff": float(cutoff if cutoff is not None else preset["cutoff"]),
        "window": int(window if window is not None else preset["window"]),
        "vad_min_score": float(vad_min if vad_min is not None else preset["vad_min_score"]),
        "vad_bypass_prob": float(vad_bypass if vad_bypass is not None else preset["vad_bypass_prob"]),
        "vad_gate": (not no_vad_gate) and bool(preset["vad_gate"]),
    }


def should_veto_mww_detection(
    avg_prob: float,
    vad_score: float,
    *,
    min_vad_score: float = 0.30,
    bypass_prob: float = 0.985,
) -> bool:
    """Return True when microWakeWord fired on non-speech acoustics."""
    return vad_score < min_vad_score and avg_prob < bypass_prob


class WyomingVADProxyServer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.mww_settings = resolve_mww_sensitivity_settings(args)
        self.mww_runtime_config_path = Path(
            getattr(args, "mww_runtime_config", None)
            or os.environ.get("VP6_MWW_RUNTIME_CONFIG")
            or DEFAULT_MWW_RUNTIME_CONFIG_PATH
        )
        self._mww_cfg_mtime_ns = -1
        self._last_mww_cfg_check = 0.0
        self.mww_config_source = "preset"
        self.vad_lock = asyncio.Lock()
        self.vad: Optional[VP6AudioVAD] = None
        self.mww: Optional[object] = None
        self.neural_vad: Optional[object] = None
        self.fused_mww: Optional[object] = None
        self.vad_backend = "dft_vad"
        self.mode = "initializing"
        self._last_vad_err_log = 0.0
        self._vad_was_lost = False
        self.stop_event = asyncio.Event()
        self._client_writers: set[asyncio.StreamWriter] = set()
        self._client_tasks: set[asyncio.Task[None]] = set()
        self._mqtt_publish_lock = asyncio.Lock()
        self._mqtt_task_busy = False

        # Live telemetry counters (initialized before MQTT so on_connect can read them)
        self.total_chunks = 0
        self.forwarded_chunks = 0
        self.detections = 0
        self.vetoed_detections = 0
        self.last_score = 0.0
        self.last_vad_score = 0.0
        self.last_prob = 0.0
        self.last_avg_prob = 0.0
        self.last_rms = 0.0
        self.last_cycles = 0
        self.last_vp6_ms = 0.0
        self.last_mww_cycles = 0
        self.last_mww_ms = 0.0
        self.last_neural_vad_cycles = 0
        self.last_neural_vad_ms = 0.0
        self.last_neural_vad_prob = 0.0
        self.last_neural_vad_avg_prob = 0.0
        self._vp6_ms_samples: deque[float] = deque(maxlen=256)
        self.vp6_errors = 0
        self.vp6_recoveries = 0
        self.last_detection_ts = 0.0
        self.last_detection_corr_id = ""
        self.last_detection_name = ""
        self.last_detection_prob = 0.0
        self.last_detection_vad_score = 0.0
        self.last_detection_rms = 0.0
        self.last_detection_vp6_ms = 0.0
        self.last_veto_ts = 0.0
        self.last_veto_corr_id = ""
        self.last_veto_prob = 0.0
        self.last_veto_vad_score = 0.0
        self.last_veto_rms = 0.0
        self._started_mono = time.monotonic()
        self._last_rate_mono = self._started_mono
        self._last_rate_chunks = 0
        self._last_chunks_per_sec = 0.0
        self.gate_state = STATE_PASSTHROUGH
        self.last_mqtt_pub = 0.0
        self.last_published_voice: Optional[str] = None
        self._detect_active_until = 0.0

        self._try_init_engine_sync()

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

    def _mww_available(self) -> bool:
        return (
            VP6MicroWakeWord is not None
            and Path(self.args.mww_model).exists()
            and Path(self.args.mww_fe_lib).exists()
        )

    def _try_init_engine_sync(self) -> bool:
        req_mode = getattr(self.args, "mode", "auto")
        if self.mww is not None or self.vad is not None:
            return True

        # Try native VP6 Core 0 microWakeWord first when enabled
        if req_mode in ("auto", "mww") and self._mww_available():
            try:
                self.mww = VP6MicroWakeWord(
                    model_path=self.args.mww_model,
                    config_path=self.args.mww_config,
                    fe_lib_path=self.args.mww_fe_lib,
                    core=self.args.core,
                    probability_cutoff=float(self.mww_settings["cutoff"]),
                    sliding_window_size=int(self.mww_settings["window"]),
                )
                if bool(self.mww_settings["vad_gate"]):
                    try:
                        self.vad = VP6AudioVAD(core=self.args.core, apu=self.mww.apu)
                    except Exception as vad_exc:
                        self.vad = None
                        LOG.warning("VP6 Core %d shared formant VAD init failed (%s); running MWW un-gated", self.args.core, vad_exc)
                    req_backend = str(
                        getattr(self.args, "vad_backend", None)
                        or os.environ.get("VP6_VAD_BACKEND")
                        or "neural_vad"
                    ).strip().lower()
                    vad_model = Path(getattr(self.args, "vad_model", VAD_MODEL_PATH))
                    vad_config = Path(getattr(self.args, "vad_config", VAD_CONFIG_PATH))
                    if req_backend == "neural_vad" and VP6MicroWakeWord is not None and vad_model.exists():
                        try:
                            self.neural_vad = VP6MicroWakeWord(
                                model_path=vad_model,
                                config_path=vad_config,
                                core=self.args.core,
                                apu=self.mww.apu,
                                own_frontend=False,
                            )
                            self.vad_backend = "neural_vad"
                            if VP6FusedMicroWakeWord is not None:
                                try:
                                    self.fused_mww = VP6FusedMicroWakeWord([self.mww, self.neural_vad])
                                except Exception as fuse_exc:
                                    self.fused_mww = None
                                    LOG.warning(
                                        "VP6 Core %d graph fusion failed (%s); running sequential EXEC_GRAPH",
                                        self.args.core, fuse_exc,
                                    )
                        except Exception as nvad_exc:
                            self.fused_mww = None
                            self.neural_vad = None
                            self.vad_backend = "dft_vad"
                            LOG.warning(
                                "VP6 Core %d neural VAD init failed (%s); falling back to dft_vad",
                                self.args.core, nvad_exc,
                            )
                    else:
                        self.neural_vad = None
                        self.vad_backend = "dft_vad"
                        if req_backend == "neural_vad" and not vad_model.exists():
                            LOG.warning("neural VAD model missing (%s); falling back to dft_vad", vad_model)
                else:
                    self.neural_vad = None
                    self.vad_backend = "dft_vad"
                self.mode = "native_mww"
                self.gate_state = STATE_NATIVE_MWW
                self._maybe_reload_mww_config(force=True)
                if self._vad_was_lost:
                    self.vp6_recoveries += 1
                self._vad_was_lost = False
                LOG.info(
                    "Initialized native VP6 Core %d microWakeWord (%s, preset=%s, cutoff=%.2f, win=%d, vad_gate=%s, vad_backend=%s, fused=%s, vad_min=%.2f, vad_bypass=%.3f)",
                    self.args.core,
                    self.mww.wake_word,
                    self.mww_settings["preset"],
                    self.mww.probability_cutoff,
                    self.mww.sliding_window_size,
                    bool(self.mww_settings["vad_gate"]) and (self.neural_vad is not None or self.vad is not None),
                    self.vad_backend,
                    self.fused_mww is not None,
                    float(self.mww_settings["vad_min_score"]),
                    float(self.mww_settings["vad_bypass_prob"]),
                )
                return True
            except Exception as exc:
                self.fused_mww = None
                self.neural_vad = None
                self.vad_backend = "dft_vad"
                self.vad = None
                self.mww = None
                LOG.warning("VP6 Core %d microWakeWord init failed (%s)", self.args.core, exc)
                if req_mode == "mww":
                    self._vad_was_lost = True
                    self.mode = "failover_proxy"
                    self.gate_state = STATE_PASSTHROUGH
                    return False

        try:
            self.vad = VP6AudioVAD(core=self.args.core)
            self.mode = "vad_proxy"
            if self._vad_was_lost:
                self.vp6_recoveries += 1
                LOG.info("Recovered VP6 Core %d Audio VAD", self.args.core)
            else:
                LOG.info("Initialized VP6 Core %d Audio VAD", self.args.core)
            self._vad_was_lost = False
            if self.gate_state == STATE_PASSTHROUGH:
                self.gate_state = STATE_IDLE
            return True
        except Exception as exc:
            self._vad_was_lost = True
            self.mode = "failover_proxy"
            self.gate_state = STATE_PASSTHROUGH
            now = time.monotonic()
            if (now - self._last_vad_err_log) >= 30.0:
                self._last_vad_err_log = now
                LOG.warning("VP6 Core %d unavailable (%s) -> fail-open passthrough mode", self.args.core, exc)
            return False

    def _drop_engine_sync(self, reason: str) -> None:
        if self.fused_mww is not None:
            try:
                self.fused_mww.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            self.fused_mww = None
        if self.neural_vad is not None:
            try:
                self.neural_vad.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            self.neural_vad = None
        self.vad_backend = "dft_vad"
        if self.vad is not None:
            try:
                self.vad.close()
            except Exception:
                pass
            self.vad = None
        if self.mww is not None:
            try:
                self.mww.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            self.mww = None
        self._vad_was_lost = True
        self.vp6_errors += 1
        self.mode = "failover_proxy"
        self.gate_state = STATE_PASSTHROUGH
        self._last_vad_err_log = time.monotonic()
        LOG.warning("VP6 Core %d engine error (%s) -> hot-standby failover to %s:%d",
                    self.args.core, reason, self.args.upstream_host, self.args.upstream_port)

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

    @staticmethod
    def _percentile(samples: list[float], pct: float) -> float:
        if not samples:
            return 0.0
        ordered = sorted(samples)
        idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
        return round(ordered[idx], 2)

    def _apply_mww_runtime_config(self, payload: dict[str, object]) -> list[str]:
        """Validate and hot-apply VP6 Core 0 wake/VAD runtime config without restart."""
        changed: list[str] = []

        def _fval(key: str, lo: float, hi: float) -> Optional[float]:
            raw = payload.get(key)
            if raw is None or isinstance(raw, bool):
                return None
            try:
                v = float(raw)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(v):
                return None
            return max(lo, min(hi, v))

        cutoff = _fval("cutoff", 0.10, 0.99)
        if cutoff is not None and abs(cutoff - float(self.mww_settings["cutoff"])) > 1e-6:
            self.mww_settings["cutoff"] = round(cutoff, 4)
            if self.mww is not None:
                self.mww.probability_cutoff = float(self.mww_settings["cutoff"])  # type: ignore[attr-defined]
            changed.append(f"cutoff={self.mww_settings['cutoff']}")

        raw_win = payload.get("window")
        if raw_win is not None and not isinstance(raw_win, bool):
            try:
                win = max(1, min(20, int(raw_win)))
                if win != int(self.mww_settings["window"]):
                    self.mww_settings["window"] = win
                    if self.mww is not None:
                        self.mww.sliding_window_size = win  # type: ignore[attr-defined]
                        prev_q = getattr(self.mww, "_prob_window", None)
                        if prev_q is not None:
                            self.mww._prob_window = deque(prev_q, maxlen=win)  # type: ignore[attr-defined]
                    changed.append(f"window={win}")
            except (TypeError, ValueError):
                pass

        cooldown = _fval("cooldown_s", 0.1, 30.0)
        if cooldown is not None and abs(cooldown - float(self.args.cooldown_s)) > 1e-6:
            self.args.cooldown_s = round(cooldown, 3)
            changed.append(f"cooldown_s={self.args.cooldown_s}")

        vmin = _fval("vad_min_score", 0.0, 0.99)
        if vmin is not None and abs(vmin - float(self.mww_settings["vad_min_score"])) > 1e-6:
            self.mww_settings["vad_min_score"] = round(vmin, 4)
            changed.append(f"vad_min_score={self.mww_settings['vad_min_score']}")

        vbyp = _fval("vad_bypass_prob", 0.0, 1.0)
        if vbyp is not None and abs(vbyp - float(self.mww_settings["vad_bypass_prob"])) > 1e-6:
            self.mww_settings["vad_bypass_prob"] = round(vbyp, 4)
            changed.append(f"vad_bypass_prob={self.mww_settings['vad_bypass_prob']}")

        if isinstance(payload.get("vad_gate"), bool):
            vg = bool(payload["vad_gate"])
            if vg != bool(self.mww_settings["vad_gate"]):
                self.mww_settings["vad_gate"] = vg
                changed.append(f"vad_gate={vg}")

        raw_backend = payload.get("vad_backend")
        if isinstance(raw_backend, str):
            rb = raw_backend.strip().lower()
            if rb in ("neural_vad", "dft_vad"):
                target_b = rb if (rb == "dft_vad" or self.neural_vad is not None) else "dft_vad"
                if target_b != self.vad_backend:
                    self.vad_backend = target_b
                    changed.append(f"vad_backend={target_b}")
        return changed

    def _maybe_reload_mww_config(self, *, force: bool = False) -> bool:
        """Hot-reload vp6-mww-config.json when its mtime advances (checked <= 1 Hz)."""
        now = time.monotonic()
        if not force and (now - self._last_mww_cfg_check) < 1.0:
            return False
        self._last_mww_cfg_check = now
        cfg_path = self.mww_runtime_config_path
        try:
            st = cfg_path.stat()
        except OSError:
            return False
        if not force and st.st_mtime_ns == self._mww_cfg_mtime_ns:
            return False
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            LOG.warning("Ignoring invalid %s (%s)", cfg_path, exc)
            return False
        if not isinstance(data, dict):
            return False
        self._mww_cfg_mtime_ns = st.st_mtime_ns
        self.mww_config_source = "file"
        changed = self._apply_mww_runtime_config(data)
        if changed:
            LOG.info(
                "Hot-reloaded VP6 Core 0 config %s: %s",
                cfg_path, ", ".join(changed),
                extra={"event": "vp6_mww_config_reloaded"},
            )
            return True
        return False

    def _record_vp6_ms(self, vp6_ms: float) -> None:
        self.last_vp6_ms = vp6_ms
        if vp6_ms >= 0.0 and math.isfinite(vp6_ms):
            self._vp6_ms_samples.append(vp6_ms)

    def _snapshot_telemetry(self) -> tuple[str, str, dict[str, float | int | str | bool]]:
        now = time.monotonic()
        voice_on = "ON" if (self.gate_state == STATE_ACTIVE or now < self._detect_active_until) else "OFF"
        fwd_pct = round(100.0 * self.forwarded_chunks / max(1, self.total_chunks), 1)
        vad_gate = bool(
            (self.neural_vad is not None or self.vad is not None)
            and not getattr(self.args, "no_mww_vad_gate", False)
        )
        rate_dt = now - self._last_rate_mono
        if rate_dt >= 1.0:
            self._last_chunks_per_sec = (self.total_chunks - self._last_rate_chunks) / rate_dt
            self._last_rate_mono = now
            self._last_rate_chunks = self.total_chunks
        samples = list(self._vp6_ms_samples)
        attrs: dict[str, float | int | str | bool] = {
            "mode": self.mode,
            "forwarded_applicable": self.mode != "native_mww",
            "forwarded_pct": fwd_pct,
            "speech_score": round(self.last_score, 3),
            "vad_score": round(self.last_vad_score, 3),
            "vad_gate": vad_gate,
            "vad_backend": self.vad_backend,
            "mww_config_source": getattr(self, "mww_config_source", "preset"),
            "mww_cutoff": round(float(getattr(self, "mww_settings", {}).get("cutoff", 0.0)), 4),
            "mww_window": int(getattr(self, "mww_settings", {}).get("window", 0)),
            "mww_cooldown_s": round(float(getattr(self.args, "cooldown_s", 0.0)), 3),
            "vad_min_score": round(float(getattr(self, "mww_settings", {}).get("vad_min_score", 0.0)), 4),
            "vad_bypass_prob": round(float(getattr(self, "mww_settings", {}).get("vad_bypass_prob", 0.0)), 4),
            "graph_fused": self.fused_mww is not None,
            "fused_steps": int(getattr(self.fused_mww, "num_steps", 0)) if self.fused_mww is not None else 0,
            "neural_vad_prob": round(self.last_neural_vad_prob, 4),
            "neural_vad_avg_prob": round(self.last_neural_vad_avg_prob, 4),
            "neural_vad_ms": round(self.last_neural_vad_ms, 2),
            "neural_vad_cycles": self.last_neural_vad_cycles,
            "mww_vp6_ms": round(self.last_mww_ms, 2),
            "mww_vp6_cycles": self.last_mww_cycles,
            "prob": round(self.last_prob, 4),
            "avg_prob": round(self.last_avg_prob, 4),
            "detections": self.detections,
            "vetoed_detections": self.vetoed_detections,
            "vp6_errors": self.vp6_errors,
            "vp6_recoveries": self.vp6_recoveries,
            "rms": round(self.last_rms, 1),
            "vp6_cycles": self.last_cycles,
            "vp6_ms": round(self.last_vp6_ms, 2),
            "vp6_ms_p50": self._percentile(samples, 50.0),
            "vp6_ms_p95": self._percentile(samples, 95.0),
            "vp6_ms_p99": self._percentile(samples, 99.0),
            "vp6_ms_max": round(max(samples), 2) if samples else 0.0,
            "chunks_per_sec": round(self._last_chunks_per_sec, 1),
            "uptime_s": round(max(0.0, now - self._started_mono), 1),
            "last_detection_ts": round(self.last_detection_ts, 3),
            "last_detection_corr_id": self.last_detection_corr_id,
            "last_detection_name": self.last_detection_name,
            "last_detection_prob": round(self.last_detection_prob, 4),
            "last_detection_vad_score": round(self.last_detection_vad_score, 3),
            "last_detection_rms": round(self.last_detection_rms, 1),
            "last_detection_vp6_ms": round(self.last_detection_vp6_ms, 2),
            "last_veto_ts": round(self.last_veto_ts, 3),
            "last_veto_corr_id": self.last_veto_corr_id,
            "last_veto_prob": round(self.last_veto_prob, 4),
            "last_veto_vad_score": round(self.last_veto_vad_score, 3),
            "last_veto_rms": round(self.last_veto_rms, 1),
            "total_chunks": self.total_chunks,
            "forwarded_chunks": self.forwarded_chunks,
        }
        return voice_on, self.gate_state, attrs

    def _publish_snapshot_sync(
        self, client: MQTTLiteClient, voice_on: str, gate_state: str, attrs: dict[str, float | int | str]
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
        self, voice_on: str, gate_state: str, attrs: dict[str, float | int | str]
    ) -> None:
        try:
            async with self._mqtt_publish_lock:
                await asyncio.to_thread(self._publish_snapshot_sync, self.mqtt, voice_on, gate_state, attrs)
        except Exception as exc:
            LOG.debug("MQTT telemetry publish error: %s", exc)
        finally:
            self._mqtt_task_busy = False

    def _write_vad_snapshot(self) -> None:
        uid = os.getuid()
        snap_path = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{uid}")) / "vp6-vad.json"
        payload = {
            "state": self.gate_state,
            "ambient_rms": round(self.last_rms, 1),
            "speech_score": round(self.last_score, 3),
            "vad_score": round(self.last_vad_score, 3),
            "vad_gate": bool(
                (self.neural_vad is not None or self.vad is not None)
                and not getattr(self.args, "no_mww_vad_gate", False)
            ),
            "vad_backend": self.vad_backend,
            "mww_config_source": getattr(self, "mww_config_source", "preset"),
            "mww_cutoff": round(float(getattr(self, "mww_settings", {}).get("cutoff", 0.0)), 4),
            "mww_window": int(getattr(self, "mww_settings", {}).get("window", 0)),
            "mww_cooldown_s": round(float(getattr(self.args, "cooldown_s", 0.0)), 3),
            "vad_min_score": round(float(getattr(self, "mww_settings", {}).get("vad_min_score", 0.0)), 4),
            "vad_bypass_prob": round(float(getattr(self, "mww_settings", {}).get("vad_bypass_prob", 0.0)), 4),
            "graph_fused": self.fused_mww is not None,
            "fused_steps": int(getattr(self.fused_mww, "num_steps", 0)) if self.fused_mww is not None else 0,
            "neural_vad_prob": round(self.last_neural_vad_prob, 4),
            "mode": self.mode,
            "detections": self.detections,
            "vetoed_detections": self.vetoed_detections,
            "vp6_errors": self.vp6_errors,
            "vp6_ms_p95": self._percentile(list(self._vp6_ms_samples), 95.0),
            "last_detection_ts": round(self.last_detection_ts, 3),
            "last_detection_corr_id": self.last_detection_corr_id,
            "last_detection_prob": round(self.last_detection_prob, 4),
            "last_detection_vad_score": round(self.last_detection_vad_score, 3),
            "last_veto_ts": round(self.last_veto_ts, 3),
            "last_veto_corr_id": self.last_veto_corr_id,
            "updated_ts": round(time.time(), 3),
        }
        tmp = snap_path.with_name(f".{snap_path.name}.tmp.{os.getpid()}")
        try:
            snap_path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, snap_path)
        except OSError:
            pass

    def _schedule_telemetry(self, force: bool = False) -> None:
        now = time.monotonic()
        if force or (now - getattr(self, "_last_snap_write", 0.0)) >= 2.0:
            self._last_snap_write = now
            self._write_vad_snapshot()
        voice_on = "ON" if (self.gate_state == STATE_ACTIVE or now < self._detect_active_until) else "OFF"
        if not force and voice_on == self.last_published_voice and (now - self.last_mqtt_pub) < 5.0:
            return
        if self._mqtt_task_busy and not force:
            return
        self.last_published_voice = voice_on
        self.last_mqtt_pub = now
        self._mqtt_task_busy = True
        voice_s, gate_s, attrs = self._snapshot_telemetry()
        task = asyncio.create_task(self._send_telemetry_async(voice_s, gate_s, attrs))
        self._client_tasks.add(task)
        task.add_done_callback(self._client_tasks.discard)

    async def _open_upstream(self) -> tuple[Optional[asyncio.StreamReader], Optional[asyncio.StreamWriter]]:
        retry_delays = (0.5, 1.0, 2.0, 2.0, 3.0)
        last_exc: Optional[OSError] = None
        for attempt, delay in enumerate(retry_delays):
            if self.stop_event.is_set():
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
                return up_r, up_w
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
        LOG.error(
            "Failed connecting to upstream wakeword %s:%d after %d attempts: %s",
            self.args.upstream_host, self.args.upstream_port, len(retry_delays), last_exc,
        )
        return None, None

    async def handle_client(
        self, client_r: asyncio.StreamReader, client_w: asyncio.StreamWriter
    ) -> None:
        peer = client_w.get_extra_info("peername")
        LOG.info("Wyoming client connected: %s (mode=%s)", peer, self.mode)
        self._client_writers.add(client_w)
        cur_task = asyncio.current_task()
        if cur_task is not None:
            self._client_tasks.add(cur_task)
        up_r: Optional[asyncio.StreamReader] = None
        up_w: Optional[asyncio.StreamWriter] = None
        up_task: Optional[asyncio.Task[None]] = None

        async def ensure_upstream() -> bool:
            nonlocal up_r, up_w, up_task
            if up_w is not None:
                return True
            up_r, up_w = await self._open_upstream()
            if up_r is None or up_w is None:
                return False

            async def pump_upstream_to_client() -> None:
                try:
                    while True:
                        assert up_r is not None
                        frame = await _read_wyoming_frame(up_r)
                        if frame is None:
                            break
                        hdr, line, data, payload = frame
                        if hdr.get("type") == "detection":
                            det_data = dict(hdr.get("data") or {})
                            det_corr = str(det_data.get("corr_id") or "") or new_corr_id()
                            det_data["corr_id"] = det_corr
                            self.detections += 1
                            self.last_detection_ts = time.time()
                            self.last_detection_corr_id = det_corr
                            self.last_detection_name = str(det_data.get("name") or "")
                            self._write_vad_snapshot()
                            LOG.info(
                                "Upstream wakeword DETECTION: %s",
                                det_data,
                                extra={"event": "vp6_upstream_detection", "corr_id": det_corr},
                            )
                            client_w.write(_encode_wyoming_frame("detection", det_data))
                            await client_w.drain()
                            self._schedule_telemetry(force=True)
                            continue
                        client_w.write(line + data + payload)
                        await client_w.drain()
                except (asyncio.IncompleteReadError, ConnectionError, OSError):
                    pass

            up_task = asyncio.create_task(pump_upstream_to_client())
            return True

        pcm_accum = bytearray()
        mww_pcm_ring = bytearray()
        mww_ring_max = VP6AudioVAD.WINDOW_SAMPLES * 2
        last_vad_cal_ts = 0.0
        vad_peak_score = 0.0
        vad_peak_until = 0.0
        preroll: deque[bytes] = deque(maxlen=self.args.preroll_chunks)
        priming_until = 0.0
        active_until = 0.0
        state = STATE_NATIVE_MWW if self.mww is not None else (STATE_PASSTHROUGH if self.vad is None else STATE_PRIMING)
        stream_rate = 16000
        stream_width = 2
        stream_channels = 1
        last_detect_names: list[str] = ["alexa"]
        last_detect_frame: Optional[bytes] = None
        last_audio_start_frame: Optional[bytes] = None
        cooldown_until = 0.0
        streaming_native = self.mww is not None

        try:
            while not self.stop_event.is_set():
                frame = await _read_wyoming_frame(client_r)
                if frame is None:
                    break
                hdr, line, data, payload = frame
                ev_type = hdr.get("type")
                raw_frame = line + data + payload
                ev_data = json.loads(data.decode("utf-8")) if data else hdr.get("data", {})

                if ev_type == "describe" and self.mww is not None:
                    mww = self.mww
                    info_payload = {
                        "wake": [
                            {
                                "name": "vp6-microwakeword",
                                "description": "Native MT8183 VP6 Core 0 microWakeWord",
                                "attribution": {"name": "ESPHome microWakeWord", "url": "https://github.com/esphome/micro-wake-word-models"},
                                "installed": True,
                                "version": "2.0.0",
                                "models": [
                                    {
                                        "name": "alexa",
                                        "description": "Alexa (VP6 Core 0 INT8)",
                                        "attribution": {"name": "Kevin Ahrendt", "url": "https://www.kevinahrendt.com/"},
                                        "installed": True,
                                        "languages": ["en"],
                                        "phrase": getattr(mww, "wake_word", "Alexa"),
                                        "version": "2.0.0",
                                    }
                                ],
                            }
                        ]
                    }
                    client_w.write(_encode_wyoming_frame("info", info_payload))
                    await client_w.drain()
                    continue

                if ev_type == "detect":
                    names = list(ev_data.get("names") or []) if isinstance(ev_data, dict) else []
                    last_detect_names = names or ["alexa"]
                    last_detect_frame = raw_frame
                    wants_alexa = (not names) or any(n.lower() == "alexa" for n in names)
                    if self.mww is not None and wants_alexa:
                        streaming_native = True
                        self.mode = "native_mww"
                        self.gate_state = STATE_NATIVE_MWW
                        continue
                    streaming_native = False
                    if up_w is None:
                        if not await ensure_upstream():
                            break
                    assert up_w is not None
                    up_w.write(raw_frame)
                    await up_w.drain()
                    continue

                if ev_type == "audio-start":
                    if isinstance(ev_data, dict):
                        stream_rate = int(ev_data.get("rate", 16000))
                        stream_width = int(ev_data.get("width", 2))
                        stream_channels = int(ev_data.get("channels", 1))
                    last_audio_start_frame = raw_frame
                    pcm_accum.clear()
                    mww_pcm_ring.clear()
                    preroll.clear()
                    vad_peak_score = 0.0
                    vad_peak_until = 0.0
                    now = time.monotonic()
                    if self.mww is not None and streaming_native and stream_rate == 16000 and stream_width == 2 and stream_channels == 1:
                        async with self.vad_lock:
                            if self.mww is not None:
                                await asyncio.to_thread(self.mww.reset)  # type: ignore[attr-defined]
                        state = STATE_NATIVE_MWW
                        self.gate_state = STATE_NATIVE_MWW
                        self._schedule_telemetry(force=True)
                        continue
                    if self.vad is None and up_w is None:
                        if not await ensure_upstream():
                            break
                    if up_w is not None:
                        up_w.write(raw_frame)
                        await up_w.drain()
                    state = STATE_PASSTHROUGH if self.vad is None else STATE_PRIMING
                    priming_until = now + self.args.priming_s
                    active_until = 0.0
                    self.gate_state = state
                    self._schedule_telemetry(force=True)
                    continue

                if ev_type == "audio-stop":
                    pcm_accum.clear()
                    mww_pcm_ring.clear()
                    preroll.clear()
                    vad_peak_score = 0.0
                    vad_peak_until = 0.0
                    if up_w is not None:
                        up_w.write(raw_frame)
                        await up_w.drain()
                    state = STATE_NATIVE_MWW if self.mww is not None else (STATE_PASSTHROUGH if self.vad is None else STATE_IDLE)
                    self.gate_state = state
                    self._schedule_telemetry(force=True)
                    continue

                if ev_type != "audio-chunk":
                    if up_w is None:
                        if not await ensure_upstream():
                            break
                    assert up_w is not None
                    up_w.write(raw_frame)
                    await up_w.drain()
                    continue

                # Handle audio-chunk
                self.total_chunks += 1
                now = time.monotonic()

                # Native VP6 Core 0 microWakeWord path
                if streaming_native and self.mww is not None and stream_rate == 16000 and stream_width == 2 and stream_channels == 1:
                    if self._maybe_reload_mww_config():
                        self._schedule_telemetry(force=True)
                    self.last_rms = _pcm16_rms(payload)
                    mww_pcm_ring.extend(payload)
                    if len(mww_pcm_ring) > mww_ring_max:
                        del mww_pcm_ring[:-mww_ring_max]
                    try:
                        def _step_mww_and_vad(_pcm: bytes = payload):
                            cur_mww = self.mww
                            if cur_mww is None:
                                raise RuntimeError("VP6 microWakeWord unavailable")
                            feats = cur_mww.extract_feature_chunks(_pcm)  # type: ignore[attr-defined]
                            m_res = []
                            n_res = []
                            nvad_err: Optional[str] = None
                            for ch in feats:
                                cur_fused = self.fused_mww
                                cur_nvad = self.neural_vad
                                if (
                                    cur_fused is not None
                                    and cur_nvad is not None
                                    and self.vad_backend == "neural_vad"
                                    and bool(self.mww_settings["vad_gate"])
                                ):
                                    try:
                                        mr, nr = cur_fused.infer_pair(ch)  # type: ignore[attr-defined]
                                        m_res.append(mr)
                                        n_res.append(nr)
                                        continue
                                    except Exception as exc_f:
                                        nvad_err = f"fused:{exc_f}"
                                        try:
                                            cur_fused.close()  # type: ignore[attr-defined]
                                        except Exception:
                                            pass
                                        self.fused_mww = None
                                        try:
                                            cur_nvad.close()  # type: ignore[attr-defined]
                                        except Exception:
                                            pass
                                        self.neural_vad = None
                                        self.vad_backend = "dft_vad"
                                m_res.append(cur_mww.infer_feature_chunk(ch))  # type: ignore[attr-defined]
                                if (
                                    cur_nvad is not None
                                    and self.vad_backend == "neural_vad"
                                    and bool(self.mww_settings["vad_gate"])
                                ):
                                    try:
                                        n_res.append(cur_nvad.infer_feature_chunk(ch))  # type: ignore[attr-defined]
                                    except Exception as exc_nv:
                                        nvad_err = str(exc_nv)
                                        try:
                                            cur_nvad.close()  # type: ignore[attr-defined]
                                        except Exception:
                                            pass
                                        self.neural_vad = None
                                        self.vad_backend = "dft_vad"
                            return m_res, n_res, nvad_err

                        async with self.vad_lock:
                            chunk_res, nvad_res, nvad_err = await asyncio.to_thread(_step_mww_and_vad)
                        if nvad_err is not None:
                            LOG.warning(
                                "VP6 Core %d neural VAD runtime error (%s); fell back to dft_vad",
                                self.args.core, nvad_err,
                            )
                        if chunk_res:
                            last_r = chunk_res[-1]
                            self.last_prob = float(last_r["prob"])
                            self.last_avg_prob = float(last_r["avg_prob"])
                            self.last_score = self.last_avg_prob
                            is_fused = self.fused_mww is not None and bool(nvad_res)
                            if is_fused:
                                last_nv = nvad_res[-1]
                                self.last_neural_vad_prob = float(last_nv["prob"])
                                self.last_neural_vad_avg_prob = float(last_nv["avg_prob"])
                                self.last_mww_cycles = 0
                                self.last_mww_ms = 0.0
                                self.last_neural_vad_cycles = 0
                                self.last_neural_vad_ms = 0.0
                                self.last_cycles = int(last_r["cycles"])
                                self._record_vp6_ms(float(last_r["vp6_ms"]))
                                self.last_vad_score = max(self.last_neural_vad_prob, self.last_neural_vad_avg_prob)
                                if now > vad_peak_until or self.last_vad_score >= vad_peak_score:
                                    vad_peak_score = self.last_vad_score
                                    vad_peak_until = now + 0.45
                            else:
                                self.last_mww_cycles = int(last_r["cycles"])
                                self.last_mww_ms = float(last_r["vp6_ms"])
                                nvad_cyc = 0
                                nvad_ms = 0.0
                                if nvad_res:
                                    last_nv = nvad_res[-1]
                                    self.last_neural_vad_prob = float(last_nv["prob"])
                                    self.last_neural_vad_avg_prob = float(last_nv["avg_prob"])
                                    nvad_cyc = int(last_nv["cycles"])
                                    nvad_ms = float(last_nv["vp6_ms"])
                                    self.last_vad_score = max(self.last_neural_vad_prob, self.last_neural_vad_avg_prob)
                                    if now > vad_peak_until or self.last_vad_score >= vad_peak_score:
                                        vad_peak_score = self.last_vad_score
                                        vad_peak_until = now + 0.45
                                self.last_neural_vad_cycles = nvad_cyc
                                self.last_neural_vad_ms = nvad_ms
                                self.last_cycles = self.last_mww_cycles + nvad_cyc
                                self._record_vp6_ms(self.last_mww_ms + nvad_ms)
                            det_hit = any(r["detected"] for r in chunk_res)
                            using_nvad = self.neural_vad is not None and self.vad_backend == "neural_vad"
                            vad_gate_on = bool(self.mww_settings["vad_gate"]) and (
                                using_nvad or (self.vad is not None and len(mww_pcm_ring) >= mww_ring_max)
                            )
                            if det_hit and now >= cooldown_until:
                                if vad_gate_on:
                                    if not using_nvad:
                                        async with self.vad_lock:
                                            cur_vad = self.vad
                                            if cur_vad is not None:
                                                vad_res = await asyncio.to_thread(cur_vad.evaluate, bytes(mww_pcm_ring))
                                                self.last_vad_score = float(vad_res["score"])
                                    effective_vad = max(
                                        self.last_vad_score,
                                        vad_peak_score if now <= vad_peak_until else 0.0,
                                    )
                                    self.last_vad_score = effective_vad
                                    if should_veto_mww_detection(
                                        self.last_avg_prob,
                                        effective_vad,
                                        min_vad_score=float(self.mww_settings["vad_min_score"]),
                                        bypass_prob=float(self.mww_settings["vad_bypass_prob"]),
                                    ):
                                        self.vetoed_detections += 1
                                        veto_corr = new_corr_id()
                                        self.last_veto_ts = time.time()
                                        self.last_veto_corr_id = veto_corr
                                        self.last_veto_prob = self.last_avg_prob
                                        self.last_veto_vad_score = self.last_vad_score
                                        self.last_veto_rms = self.last_rms
                                        cooldown_until = now + min(0.5, self.args.cooldown_s)
                                        det_name = last_detect_names[0] if last_detect_names else "alexa"
                                        LOG.info(
                                            "VP6 Core %d MWW DETECTION VETOED by %s '%s' "
                                            "(corr_id=%s, avg_prob=%.4f, vad_score=%.3f, rms=%.1f)",
                                            self.args.core, self.vad_backend, det_name, veto_corr, self.last_avg_prob, self.last_vad_score, self.last_rms,
                                            extra={"event": "vp6_detection_vetoed", "corr_id": veto_corr},
                                        )
                                        async with self.vad_lock:
                                            if self.mww is not None:
                                                await asyncio.to_thread(self.mww.reset)  # type: ignore[attr-defined]
                                            if self.neural_vad is not None:
                                                await asyncio.to_thread(self.neural_vad.reset)  # type: ignore[attr-defined]
                                        self._schedule_telemetry(force=True)
                                        continue
                                cooldown_until = now + self.args.cooldown_s
                                self.detections += 1
                                self._detect_active_until = now + self.args.hangover_s
                                ts_ns = time.monotonic_ns()
                                det_name = last_detect_names[0] if last_detect_names else "alexa"
                                det_corr = new_corr_id()
                                self.last_detection_ts = time.time()
                                self.last_detection_corr_id = det_corr
                                self.last_detection_name = det_name
                                self.last_detection_prob = self.last_avg_prob
                                self.last_detection_vad_score = self.last_vad_score
                                self.last_detection_rms = self.last_rms
                                self.last_detection_vp6_ms = self.last_vp6_ms
                                # Flush vp6-vad.json before emitting detection frame so downstream
                                # wyoming_log_wrapper picks up the exact same corr_id with no race.
                                self._write_vad_snapshot()
                                LOG.info(
                                    "VP6 Core %d NATIVE DETECTION '%s' (corr_id=%s, avg_prob=%.4f, vad_backend=%s, vad_score=%.3f, vp6=%.2f ms)",
                                    self.args.core, det_name, det_corr, self.last_avg_prob, self.vad_backend, self.last_vad_score, self.last_vp6_ms,
                                    extra={"event": "vp6_native_detection", "corr_id": det_corr},
                                )
                                client_w.write(_encode_wyoming_frame("detection", {"name": det_name, "timestamp": ts_ns, "corr_id": det_corr}))
                                await client_w.drain()
                                async with self.vad_lock:
                                    if self.mww is not None:
                                        await asyncio.to_thread(self.mww.reset)  # type: ignore[attr-defined]
                                    if self.neural_vad is not None:
                                        await asyncio.to_thread(self.neural_vad.reset)  # type: ignore[attr-defined]
                                self._schedule_telemetry(force=True)
                                continue
                            if (not using_nvad) and vad_gate_on and (now - last_vad_cal_ts) >= 0.12:
                                last_vad_cal_ts = now
                                async with self.vad_lock:
                                    cur_vad = self.vad
                                    if cur_vad is not None:
                                        vad_res = await asyncio.to_thread(cur_vad.evaluate, bytes(mww_pcm_ring))
                                        self.last_vad_score = float(vad_res["score"])
                                if now > vad_peak_until or self.last_vad_score >= vad_peak_score:
                                    vad_peak_score = self.last_vad_score
                                    vad_peak_until = now + 0.45
                        self._schedule_telemetry()
                        continue
                    except Exception as exc:
                        async with self.vad_lock:
                            await asyncio.to_thread(self._drop_engine_sync, str(exc))
                        streaming_native = False
                        if not await ensure_upstream():
                            break
                        assert up_w is not None
                        if last_detect_frame:
                            up_w.write(last_detect_frame)
                        if last_audio_start_frame:
                            up_w.write(last_audio_start_frame)
                        up_w.write(raw_frame)
                        await up_w.drain()
                        self.forwarded_chunks += 1
                        self._schedule_telemetry(force=True)
                        continue

                # Hot-standby / VAD-proxy upstream path
                if up_w is None:
                    if not await ensure_upstream():
                        break
                    assert up_w is not None
                    if last_detect_frame:
                        up_w.write(last_detect_frame)
                    if last_audio_start_frame:
                        up_w.write(last_audio_start_frame)
                assert up_w is not None

                vad = self.vad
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
                        self._record_vp6_ms(float(res["vp6_ms"]))
                        if self.last_score >= self.args.threshold and self.last_rms >= self.args.min_rms:
                            vad_triggered = True
                    except Exception as exc:
                        async with self.vad_lock:
                            await asyncio.to_thread(self._drop_engine_sync, str(exc))
                        state = STATE_PASSTHROUGH
                        pcm_accum.clear()
                        preroll.clear()
                        self.forwarded_chunks += 1
                        up_w.write(raw_frame)
                        await up_w.drain()
                        self._schedule_telemetry(force=True)
                        continue

                if vad_triggered:
                    if state == STATE_IDLE and preroll:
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
        except (asyncio.IncompleteReadError, ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            self._client_writers.discard(client_w)
            if cur_task is not None:
                self._client_tasks.discard(cur_task)
            if up_task is not None:
                up_task.cancel()
                try:
                    await up_task
                except asyncio.CancelledError:
                    pass
            for w in (up_w, client_w):
                if w is not None:
                    try:
                        w.close()
                    except Exception:
                        pass
            self.gate_state = STATE_NATIVE_MWW if self.mww else (STATE_IDLE if self.vad else STATE_PASSTHROUGH)
            if not self.stop_event.is_set():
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

            if self.vad is None and self.mww is None:
                async with self.vad_lock:
                    recovered = await asyncio.to_thread(self._try_init_engine_sync)
                if recovered:
                    self._schedule_telemetry(force=True)

    async def serve(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self.stop_event.set)
            except NotImplementedError:
                pass
        if hasattr(signal, "SIGUSR2"):
            def _toggle_debug() -> None:
                root = logging.getLogger()
                next_level = logging.INFO if root.level <= logging.DEBUG else logging.DEBUG
                root.setLevel(next_level)
                LOG.info(
                    "log level changed via SIGUSR2",
                    extra={
                        "event": "log_level_changed",
                        "fields": {"level": logging.getLevelName(next_level), "reason": "SIGUSR2"},
                    },
                )

            try:
                loop.add_signal_handler(signal.SIGUSR2, _toggle_debug)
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
            await self.stop_event.wait()
        finally:
            LOG.info("Shutting down VP6 VAD proxy cleanly")
            server.close()
            for w in list(self._client_writers):
                try:
                    w.close()
                except Exception:
                    pass
            tasks = [t for t in list(self._client_tasks) if not t.done()]
            for t in tasks:
                t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            try:
                await asyncio.wait_for(server.wait_closed(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
            maint_task.cancel()
            try:
                await maint_task
            except asyncio.CancelledError:
                pass
            async with self.vad_lock:
                if self.fused_mww is not None:
                    self.fused_mww.close()  # type: ignore[attr-defined]
                    self.fused_mww = None
                if self.neural_vad is not None:
                    self.neural_vad.close()  # type: ignore[attr-defined]
                    self.neural_vad = None
                if self.vad is not None:
                    self.vad.close()
                    self.vad = None
                if self.mww is not None:
                    self.mww.close()  # type: ignore[attr-defined]
                    self.mww = None
            async with self._mqtt_publish_lock:
                await asyncio.to_thread(self.mqtt.disconnect, True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MT8183 VP6 Core 0 microWakeWord + Audio VAD Wyoming Proxy")
    p.add_argument("--mode", choices=["auto", "mww", "vad-proxy"], default="auto")
    p.add_argument("--mww-model", default=str(MWW_MODEL_PATH))
    p.add_argument("--mww-config", default=str(MWW_CONFIG_PATH))
    p.add_argument("--mww-fe-lib", default=str(MWW_FE_LIB_PATH))
    p.add_argument(
        "--vad-backend",
        choices=["neural_vad", "dft_vad"],
        default=None,
        help="MWW veto backend (default: neural_vad or VP6_VAD_BACKEND; auto-falls back to dft_vad)",
    )
    p.add_argument("--vad-model", default=str(VAD_MODEL_PATH))
    p.add_argument("--vad-config", default=str(VAD_CONFIG_PATH))
    p.add_argument(
        "--mww-runtime-config",
        default=None,
        help="Hot-reloaded JSON SSOT for Core 0 wake/VAD params (default: ~/.config/kukui-display/vp6-mww-config.json)",
    )
    p.add_argument("--cooldown-s", type=float, default=1.5)
    p.add_argument(
        "--mww-sensitivity",
        choices=sorted(MWW_SENSITIVITY_PRESETS),
        default=None,
        help="Wakeword sensitivity preset (default: balanced or VP6_MWW_SENSITIVITY)",
    )
    p.add_argument("--mww-cutoff", type=float, default=None)
    p.add_argument("--mww-window", type=int, default=None)
    p.add_argument("--mww-vad-min-score", type=float, default=None)
    p.add_argument("--mww-vad-bypass-prob", type=float, default=None)
    p.add_argument("--no-mww-vad-gate", action="store_true")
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
    level = _resolve_log_level(args.debug)
    configure_logging("vp6-vad-proxy", level=level)
    LOG.info(
        "starting vp6-vad-proxy",
        extra={
            "event": "startup",
            "fields": {"level": logging.getLevelName(level), "mode": args.mode},
        },
    )
    proxy = WyomingVADProxyServer(args)
    try:
        asyncio.run(proxy.serve())
    except KeyboardInterrupt:
        pass
    finally:
        if proxy.fused_mww is not None:
            proxy.fused_mww.close()  # type: ignore[attr-defined]
        if proxy.neural_vad is not None:
            proxy.neural_vad.close()  # type: ignore[attr-defined]
        if proxy.vad is not None:
            proxy.vad.close()
        if proxy.mww is not None:
            proxy.mww.close()  # type: ignore[attr-defined]
        proxy.mqtt.close()


if __name__ == "__main__":
    main()
