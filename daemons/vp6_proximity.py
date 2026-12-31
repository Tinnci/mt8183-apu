#!/usr/bin/env python3
"""VP6 Core 1 Persistent-V4L2 + INT8 MobileNetV1 Person-Detection Proximity Daemon.

Maintains a zero-subprocess persistent V4L2 stream from the front ov02a10 sensor
with ALS-driven closed-loop exposure control, executes official INT8 MobileNetV1
person_detect.tflite (Conv2D, DepthwiseConv2D, 1x1 GEMM, Softmax) on MT8183 VP6
Core 1 with persistent IOMMU buffers, drives ha-shell Far/Interactive StandBy via
session D-Bus, and publishes HA MQTT Discovery occupancy/proximity entities.
"""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
import glob
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import time
from typing import Optional
import urllib.error
import urllib.request

try:
    import dbus  # type: ignore[import-not-found]
except ImportError:
    dbus = None

from mtk_apu import (
    APU_GEMM_FLAG_PER_CHANNEL,
    APU_GRAPH_FLAG_TCM_PINGPONG,
    APU_GRAPH_OP_CONV2D_I8,
    APU_GRAPH_OP_DEPTHWISE_CONV2D_I8,
    APU_GRAPH_OP_GEMM_I8,
    ApuConv2dI8Args,
    ApuGemmI8Args,
    ApuGraphStep,
)
from kukui_api_client import KukuiApiClient
from mqtt_lite import MQTTLiteClient, publish_ha_discovery
from vp6_tflite_runner import DEFAULT_MODEL_PATH, VP6PersonDetector

try:
    from structured_log import configure_logging
except ImportError:  # pragma: no cover - standalone fallback
    def configure_logging(service: str, level: int = logging.INFO, use_syslog_prefix=None) -> logging.Logger:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        return logging.getLogger(service)

LOG = logging.getLogger("vp6-proximity")

DEFAULT_VIDEO_DEV = "auto"
CAMERA_NODE_NAMES = ("mtk-cam-p1 main stream",)


def resolve_camera_video_dev(
    video_dev: str = DEFAULT_VIDEO_DEV,
    *,
    sysfs_root: str = "/sys/class/video4linux",
) -> str:
    """Resolve the active camera V4L2 capture node by sysfs name instead of fixed index."""
    if video_dev and video_dev != "auto" and video_dev.startswith("/dev/"):
        name_path = Path(sysfs_root) / Path(video_dev).name / "name"
        try:
            dev_name = name_path.read_text(encoding="utf-8", errors="ignore").strip().lower()
        except OSError:
            dev_name = ""
        # Respect an explicit path when it is already a camera stream node or sysfs is absent.
        if not dev_name or "cam" in dev_name:
            return video_dev

    candidates: list[tuple[int, str]] = []
    for entry in sorted(glob.glob(f"{sysfs_root}/video*")):
        name_file = Path(entry) / "name"
        try:
            name = name_file.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        low = name.lower()
        dev_path = f"/dev/{Path(entry).name}"
        if name in CAMERA_NODE_NAMES or low in CAMERA_NODE_NAMES:
            candidates.append((0, dev_path))
        elif "cam" in low and "main stream" in low:
            candidates.append((1, dev_path))
    if candidates:
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]
    return video_dev if (video_dev and video_dev.startswith("/dev/")) else "/dev/video1"


def resolve_camera_media_dev(
    *,
    model_name: str = "mtk-cam-p1",
    media_sysfs_root: str = "/sys/bus/media/devices",
) -> Optional[str]:
    """Resolve the /dev/media* node matching the camera ISP model."""
    for entry in sorted(glob.glob(f"{media_sysfs_root}/media*")):
        model_file = Path(entry) / "model"
        try:
            model = model_file.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if model == model_name:
            return f"/dev/{Path(entry).name}"
    return None


def _parse_media_ctl_topology(text: str) -> tuple[dict[tuple[str, int], str], dict[tuple[str, int, str, int], bool]]:
    """Extract pad formats and link enable states from `media-ctl -p` output."""
    pad_fmts: dict[tuple[str, int], str] = {}
    links: dict[tuple[str, int, str, int], bool] = {}
    cur_entity: Optional[str] = None
    cur_pad: Optional[int] = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        m_ent = re.match(r"^- entity \d+:\s+(.+?)\s+\(", line)
        if m_ent:
            cur_entity = m_ent.group(1)
            cur_pad = None
            continue
        m_pad = re.match(r"^pad(\d+):", line)
        if m_pad and cur_entity is not None:
            cur_pad = int(m_pad.group(1))
            continue
        if cur_entity is None or cur_pad is None:
            continue
        m_fmt = re.search(r"fmt:([^\s/\]]+/\d+x\d+)", line)
        if m_fmt and (cur_entity, cur_pad) not in pad_fmts:
            pad_fmts[(cur_entity, cur_pad)] = m_fmt.group(1)
        m_link = re.match(r'^->\s+"([^"]+)":(\d+)\s+\[([^\]]*)\]', line)
        if m_link:
            flags = {tok.strip() for tok in m_link.group(3).split(",") if tok.strip()}
            links[(cur_entity, cur_pad, m_link.group(1), int(m_link.group(2)))] = "ENABLED" in flags
    return pad_fmts, links


def ensure_camera_media_pipeline(
    *,
    media_dev: Optional[str] = None,
    sensor_prefix: str = "ov02a10",
    seninf_entity: str = "1a040000.seninf",
    seninf_sink_pad: int = 1,
    seninf_src_pad: int = 4,
    cam_entity: str = "mtk-cam-p1",
    cam_sink_pad: int = 11,
    default_fmt: str = "SRGGB10_1X10/1600x1200",
    run_cmd=None,
) -> dict[str, object]:
    """Align seninf/camisp sink media-bus formats with the front sensor on boot.

    Leaves mtk-cam-p1's output pad untouched so the driver maps 10-bit sink -> 8-bit
    source automatically via mtk_cam_mbus_to_8bit().
    """
    mdev = media_dev or resolve_camera_media_dev(model_name=cam_entity)
    if not mdev:
        return {"ok": False, "changed": False, "reason": "media_dev_not_found"}
    runner = run_cmd or subprocess.run
    try:
        topo_proc = runner(
            ["media-ctl", "-d", mdev, "-p"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "changed": False, "media_dev": mdev, "reason": f"probe_failed:{exc}"}
    if topo_proc.returncode != 0:
        return {"ok": False, "changed": False, "media_dev": mdev, "reason": f"probe_rc:{topo_proc.returncode}"}

    pad_fmts, links = _parse_media_ctl_topology(topo_proc.stdout or "")
    sensor_entity = next((ent for (ent, pad) in pad_fmts if ent.startswith(sensor_prefix) and pad == 0), "")
    target_fmt = pad_fmts.get((sensor_entity, 0), default_fmt) if sensor_entity else default_fmt

    changed = False
    actions: list[str] = []
    if sensor_entity:
        link_key = (sensor_entity, 0, seninf_entity, seninf_sink_pad)
        if links.get(link_key) is False:
            try:
                res = runner(
                    ["media-ctl", "-d", mdev, "-l", f'"{sensor_entity}":0->"{seninf_entity}":{seninf_sink_pad}[1]'],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                return {"ok": False, "changed": changed, "media_dev": mdev, "reason": f"link_failed:{exc}"}
            if res.returncode != 0:
                return {"ok": False, "changed": changed, "media_dev": mdev, "reason": f"link_rc:{res.returncode}"}
            changed = True
            actions.append(f"enable_link:{sensor_entity}:0->{seninf_entity}:{seninf_sink_pad}")

    needs_fmt = (
        pad_fmts.get((seninf_entity, seninf_sink_pad)) != target_fmt
        or pad_fmts.get((seninf_entity, seninf_src_pad)) != target_fmt
        or pad_fmts.get((cam_entity, cam_sink_pad)) != target_fmt
    )
    if needs_fmt:
        spec = (
            f'"{seninf_entity}":{seninf_sink_pad} [fmt:{target_fmt} field:none], '
            f'"{cam_entity}":{cam_sink_pad} [fmt:{target_fmt} field:none]'
        )
        try:
            res = runner(
                ["media-ctl", "-d", mdev, "-V", spec],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return {"ok": False, "changed": changed, "media_dev": mdev, "reason": f"fmt_failed:{exc}"}
        if res.returncode != 0:
            return {"ok": False, "changed": changed, "media_dev": mdev, "reason": f"fmt_rc:{res.returncode}"}
        changed = True
        actions.append(f"set_fmt:{target_fmt}")

    return {"ok": True, "changed": changed, "media_dev": mdev, "target_fmt": target_fmt, "actions": actions}


DEFAULT_SPATIAL_MODEL_PATH = DEFAULT_MODEL_PATH.parent / "vp6_multitask_rgb_model.json"
DEFAULT_CAM_CONFIG_PATH = Path.home() / ".config" / "kukui-display" / "vp6-cam-config.json"
DEFAULT_CAM_RUNTIME_CONFIG: dict[str, object] = {
    "ae_p50_lo": 95.0,
    "ae_p50_hi": 135.0,
    "ae_p98_guard": 253.0,
    "ae_p98_min_p50": 80.0,
    "ae_debounce_frames": 2,
    "ae_gain_min": 16,
    "black_level": 12,
    "gamma_lsc": True,
    "clahe": True,
    "crop_x0": 0,
    "crop_y0": 0,
    "crop_w": 0,
    "crop_h": 0,
    "far_threshold": 0.52,
    "near_threshold": 0.78,
    "static_bg_mad": 5.5,
}
AVAIL_TOPIC = "kukui/vp6_npu/proximity/availability"
LINE_TIME_US = 24.0
SPATIAL_ZONES = ("empty", "near", "mid", "far")
_ZOOM_LUT_CACHE: dict[float, tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]] = {}
_ZOOM_C_FN = None
_ZOOM_C_TRIED = False


def _get_zoom_c_fn():
    global _ZOOM_C_FN, _ZOOM_C_TRIED
    if _ZOOM_C_TRIED:
        return _ZOOM_C_FN
    _ZOOM_C_TRIED = True
    try:
        lib = ctypes.CDLL(str(_find_v4l2_cam_lib()))
        fn = lib.v4l2_cam_center_zoom_u8
        fn.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        _ZOOM_C_FN = fn
    except (OSError, AttributeError):
        _ZOOM_C_FN = None
    return _ZOOM_C_FN


def hflip_gray96(gray96: bytes) -> bytes:
    """Horizontally mirror a 96x96 single-channel grayscale image."""
    if len(gray96) != 96 * 96:
        raise ValueError(f"Expected 9216 bytes, got {len(gray96)}")
    return b"".join(gray96[y * 96 : (y + 1) * 96][::-1] for y in range(96))


def _get_zoom_lut(frac: float) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    cached = _ZOOM_LUT_CACHE.get(frac)
    if cached is not None:
        return cached
    crop = max(8, min(95, int(96 * frac)))
    start = (96 - crop) // 2
    scale = (crop - 1) / 95.0
    rows: list[tuple[int, int, int, int]] = []
    cols: list[tuple[int, int, int, int]] = []
    for i in range(96):
        coord = start + i * scale
        c0 = int(coord)
        c1 = min(95, c0 + 1)
        w = int(round((coord - c0) * 256.0))
        wi = 256 - w
        rows.append((c0 * 96, c1 * 96, w, wi))
        cols.append((c0, c1, w, wi))
    _ZOOM_LUT_CACHE[frac] = (rows, cols)
    return rows, cols


def center_zoom_gray96(gray96: bytes, frac: float = 0.72) -> bytes:
    """Bilinear center-crop zoom from 96*frac square back to 96x96 grayscale."""
    if len(gray96) != 96 * 96:
        raise ValueError(f"Expected 9216 bytes, got {len(gray96)}")
    c_fn = _get_zoom_c_fn()
    if c_fn is not None:
        dst = (ctypes.c_uint8 * (96 * 96))()
        if c_fn(gray96, 96, 96, ctypes.c_float(frac), dst) == 0:
            return bytes(dst)
    row_lut, col_lut = _get_zoom_lut(frac)
    out = bytearray(96 * 96)
    pos = 0
    for r0, r1, wy, wyi in row_lut:
        for c0, c1, wx, wxi in col_lut:
            v0 = gray96[r0 + c0] * wxi + gray96[r0 + c1] * wx
            v1 = gray96[r1 + c0] * wxi + gray96[r1 + c1] * wx
            out[pos] = (v0 * wyi + v1 * wy + 32768) >> 16
            pos += 1
    return bytes(out)


def evaluate_multiview_presence(
    infer_fn,
    gray96: bytes,
    *,
    far_threshold: float = 0.52,
    near_threshold: float = 0.78,
    near_hflip_avg: float = 0.74,
    near_hflip_min: float = 0.62,
    far_hflip_avg: float = 0.56,
    far_hflip_min: float = 0.44,
    zoom_gate_low: float = 0.25,
    zoom_far_threshold: float = 0.72,
    allow_zoom: bool = True,
    enable_multiview: bool = True,
) -> dict[str, object]:
    """Cascaded multi-view TTA: HFlip anti-FP symmetry check + center-zoom FN recovery."""
    r1 = infer_fn(gray96)
    raw_p = float(r1["person_prob"])
    not_p = float(r1.get("not_person_prob", 1.0 - raw_p))
    tot_cyc = int(r1["cycles"])
    tot_ms = float(r1["vp6_ms"])

    if not enable_multiview:
        if raw_p >= near_threshold:
            lbl = "near"
        elif raw_p >= far_threshold:
            lbl = "far"
        else:
            lbl = "empty"
        return {
            "person_prob": raw_p,
            "raw_prob": raw_p,
            "not_person_prob": not_p,
            "hflip_prob": None,
            "zoom_prob": None,
            "min_prob": raw_p,
            "tta_mode": "single",
            "tta_passes": 1,
            "suggested_label": lbl,
            "cycles": tot_cyc,
            "vp6_ms": tot_ms,
        }

    if raw_p >= far_threshold:
        r2 = infer_fn(hflip_gray96(gray96))
        flip_p = float(r2["person_prob"])
        tot_cyc += int(r2["cycles"])
        tot_ms += float(r2["vp6_ms"])
        avg_p = 0.5 * (raw_p + flip_p)
        min_p = min(raw_p, flip_p)
        if avg_p >= near_hflip_avg and min_p >= near_hflip_min:
            lbl = "near"
            eff_p = avg_p
        elif avg_p >= far_hflip_avg and min_p >= far_hflip_min:
            lbl = "far"
            eff_p = avg_p
        else:
            # Asymmetric background false positive rejected by mirror confirmation
            lbl = "empty"
            eff_p = min_p
        return {
            "person_prob": eff_p,
            "raw_prob": raw_p,
            "not_person_prob": 1.0 - eff_p,
            "hflip_prob": flip_p,
            "zoom_prob": None,
            "min_prob": min_p,
            "tta_mode": "hflip",
            "tta_passes": 2,
            "suggested_label": lbl,
            "cycles": tot_cyc,
            "vp6_ms": tot_ms,
        }

    if allow_zoom and raw_p >= zoom_gate_low:
        r2 = infer_fn(center_zoom_gray96(gray96, frac=0.72))
        zoom_p = float(r2["person_prob"])
        tot_cyc += int(r2["cycles"])
        tot_ms += float(r2["vp6_ms"])
        if zoom_p >= zoom_far_threshold:
            # Recover distant/partially occluded human to "far" only (preserves 0% near-wake FPR)
            eff_p = max(raw_p, far_hflip_avg)
            lbl = "far"
        else:
            eff_p = raw_p
            lbl = "empty"
        return {
            "person_prob": eff_p,
            "raw_prob": raw_p,
            "not_person_prob": 1.0 - eff_p,
            "hflip_prob": None,
            "zoom_prob": zoom_p,
            "min_prob": raw_p,
            "tta_mode": "zoom",
            "tta_passes": 2,
            "suggested_label": lbl,
            "cycles": tot_cyc,
            "vp6_ms": tot_ms,
        }

    return {
        "person_prob": raw_p,
        "raw_prob": raw_p,
        "not_person_prob": not_p,
        "hflip_prob": None,
        "zoom_prob": None,
        "min_prob": raw_p,
        "tta_mode": "single",
        "tta_passes": 1,
        "suggested_label": "empty",
        "cycles": tot_cyc,
        "vp6_ms": tot_ms,
    }


def update_bg_ref_gray96(
    bg_ref: Optional[bytes],
    gray96: bytes,
    alpha_num: int = 1,
    alpha_den: int = 16,
) -> bytes:
    """Update the slow-adapting empty-room 96x96 grayscale reference via integer EMA."""
    if bg_ref is None or len(bg_ref) != len(gray96):
        return gray96
    keep = alpha_den - alpha_num
    half = alpha_den // 2
    return bytes(((b * keep + g * alpha_num + half) // alpha_den) for b, g in zip(bg_ref, gray96, strict=True))


def fuse_presence_and_spatial(
    label: str,
    *,
    stable_state: str,
    person_prob: float,
    raw_person_prob: float,
    bg_diff_mad: Optional[float],
    spatial_res: Optional[dict[str, object]],
    static_bg_mad: float = 5.5,
    static_bg_max_prob: float = 0.72,
    spatial_empty_veto_prob: float = 0.25,
    spatial_confirm_prob: float = 0.65,
    spatial_near_max_m: float = 1.05,
    spatial_far_min_m: float = 2.20,
) -> tuple[str, str]:
    """Fuse MobileNetV1 presence, empty-room static-BG MAD, and VP6SpatialDepthNetRGB."""
    if (
        label == "far"
        and stable_state == "empty"
        and raw_person_prob < static_bg_max_prob
        and bg_diff_mad is not None
        and bg_diff_mad < static_bg_mad
        and spatial_res is not None
        and float(spatial_res["prob"]) < spatial_empty_veto_prob
    ):
        return "empty", "static_bg_veto"

    if (
        label == "far"
        and person_prob >= 0.56
        and spatial_res is not None
        and spatial_res["zone"] == "near"
        and float(spatial_res["prob"]) >= spatial_confirm_prob
        and 0.25 <= float(spatial_res["depth_m"]) <= spatial_near_max_m
    ):
        return "near", "spatial_near_promote"

    if (
        label == "near"
        and person_prob < 0.80
        and spatial_res is not None
        and spatial_res["zone"] == "far"
        and float(spatial_res["prob"]) >= spatial_confirm_prob
        and float(spatial_res["depth_m"]) >= spatial_far_min_m
    ):
        return "far", "spatial_far_holdback"

    return label, "none"


def _find_v4l2_cam_lib() -> Path:
    for p in (
        Path(__file__).resolve().parent / "libv4l2_cam.so",
        Path("/opt/mtk-apu/libv4l2_cam.so"),
    ):
        if p.exists():
            return p
    return Path("/opt/mtk-apu/libv4l2_cam.so")


def _find_als_path() -> Optional[Path]:
    for dev in sorted(glob.glob("/sys/bus/iio/devices/iio:device*")):
        p = Path(dev)
        name_f = p / "name"
        lux_f = p / "in_illuminance_input"
        try:
            if name_f.exists() and lux_f.exists() and "cros-ec-light" in name_f.read_text().strip():
                return lux_f
        except OSError:
            continue
    return None


def read_als_lux(als_path: Optional[Path]) -> Optional[float]:
    if als_path is None:
        return None
    try:
        return float(als_path.read_text().strip())
    except (OSError, ValueError):
        return None


def _write_sensor_snapshot(payload: dict[str, object]) -> None:
    uid = os.getuid()
    snap_path = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{uid}")) / "vp6-sensors.json"
    tmp = snap_path.with_name(f".{snap_path.name}.tmp.{os.getpid()}")
    try:
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, snap_path)
    except OSError:
        pass


def read_accel_rotation() -> int:
    """Infer physical screen/camera rotation (0/90/180/270 deg) from cros-ec-accel."""
    for dev in sorted(glob.glob("/sys/bus/iio/devices/iio:device*")):
        p = Path(dev)
        try:
            if not (p / "name").exists() or "accel" not in (p / "name").read_text().strip():
                continue
            ax = int((p / "in_accel_x_raw").read_text().strip())
            ay = int((p / "in_accel_y_raw").read_text().strip())
            if abs(ay) >= abs(ax):
                return 0 if ay >= 0 else 180
            return 90 if ax >= 0 else 270
        except (OSError, ValueError):
            continue
    return 0


def quantize_exposure(exp: int, max_exp: int, mains_hz: int = 50) -> int:
    """Snap exposure to integer half-cycles of mains frequency (50/60 Hz) to eliminate flicker."""
    quantum = (10000.0 / LINE_TIME_US) if mains_hz == 50 else (8333.3333 / LINE_TIME_US)
    if exp >= int(round(quantum)):
        k = max(1, int(round(exp / quantum)))
        exp = int(round(k * quantum))
    return max(4, min(max_exp, exp))


def fit_vblank_for_exposure(exp: int, min_vblank: int = 1200, max_vblank: int = 6000) -> int:
    """Fit VBLANK tightly to exposure (+68 line margin, 64-line steps) to minimize frame period."""
    need = exp - 1200 + 68
    if need <= min_vblank:
        return min_vblank
    aligned = ((need + 63) // 64) * 64
    return max(min_vblank, min(max_vblank, aligned))


def load_cam_runtime_config(path: Path, base: dict[str, object]) -> dict[str, object]:
    """Load and clamp hot-reloadable Core 1 camera/AE/ISP/ROI config."""
    cfg = dict(base)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return cfg

    def _f(key: str, lo: float, hi: float) -> Optional[float]:
        raw = data.get(key)
        if raw is None or isinstance(raw, bool):
            return None
        v = float(raw)
        if not math.isfinite(v):
            return None
        return max(lo, min(hi, v))

    def _i(key: str, lo: int, hi: int) -> Optional[int]:
        raw = data.get(key)
        if raw is None or isinstance(raw, bool):
            return None
        return max(lo, min(hi, int(raw)))

    for key, lo, hi in (
        ("ae_p50_lo", 20.0, 200.0),
        ("ae_p50_hi", 40.0, 240.0),
        ("ae_p98_guard", 200.0, 255.0),
        ("ae_p98_min_p50", 20.0, 220.0),
        ("far_threshold", 0.20, 0.90),
        ("near_threshold", 0.40, 0.98),
        ("static_bg_mad", 1.0, 30.0),
    ):
        fv = _f(key, lo, hi)
        if fv is not None:
            cfg[key] = round(fv, 3)
    if float(cfg["ae_p50_hi"]) <= float(cfg["ae_p50_lo"]) + 10.0:
        cfg["ae_p50_hi"] = min(240.0, float(cfg["ae_p50_lo"]) + 20.0)
    if float(cfg["near_threshold"]) <= float(cfg["far_threshold"]) + 0.05:
        cfg["near_threshold"] = min(0.98, float(cfg["far_threshold"]) + 0.10)

    for key, lo, hi in (
        ("ae_debounce_frames", 1, 10),
        ("ae_gain_min", 16, 128),
        ("black_level", 0, 32),
        ("crop_x0", 0, 1504),
        ("crop_y0", 0, 1104),
        ("crop_w", 0, 1600),
        ("crop_h", 0, 1200),
    ):
        iv = _i(key, lo, hi)
        if iv is not None:
            cfg[key] = iv

    for key in ("gamma_lsc", "clahe"):
        if isinstance(data.get(key), bool):
            cfg[key] = bool(data[key])
    return cfg


def compute_next_ae(
    *,
    p50_luma: float,
    p98_luma: float,
    vblank: int,
    exposure: int,
    gain: int,
    mains_hz: int = 50,
    lo_target: float = 95.0,
    hi_target: float = 135.0,
    p98_guard: float = 253.0,
    p98_min_p50: float = 80.0,
    gain_min: int = 16,
    oob_streak: int = 0,
    debounce_frames: int = 2,
) -> tuple[int, int, int, int]:
    """Compute stabilized exposure-first AE target with highlight guard & debounce.

    Returns (new_vblank, new_exposure, new_gain, new_oob_streak).
    """
    too_dark = p50_luma < lo_target and p98_luma < p98_guard
    too_bright = p50_luma > hi_target or (p98_luma >= p98_guard and p50_luma >= p98_min_p50)
    if not too_dark and not too_bright:
        return vblank, exposure, gain, 0

    next_streak = oob_streak + 1
    if next_streak < max(1, debounce_frames):
        return vblank, exposure, gain, next_streak

    new_vb, new_exp, new_gain = vblank, exposure, gain
    if too_dark:
        if exposure < 4167:
            cand_exp = quantize_exposure(
                max(exposure + 417, int(round(exposure * 1.30))), 6667, mains_hz
            )
            cand_vb = fit_vblank_for_exposure(cand_exp)
            if cand_vb > new_vb or (new_vb - cand_vb) >= 256:
                new_vb = cand_vb
            max_allowed = min(7196, 1200 + new_vb - 4)
            new_exp = min(max_allowed, cand_exp)
        elif exposure < 6667 or gain < 248:
            cand_exp = quantize_exposure(
                max(exposure + 417, int(round(exposure * 1.25))), 6667, mains_hz
            )
            new_vb = max(new_vb, fit_vblank_for_exposure(cand_exp))
            max_allowed = min(7196, 1200 + new_vb - 4)
            new_exp = min(max_allowed, cand_exp)
            new_gain = min(248, max(gain + 16, int(round(gain * 1.25))))
    elif too_bright:
        if gain > gain_min:
            new_gain = max(gain_min, int(round(gain * 0.78)))
        elif exposure > 4:
            max_allowed = min(7196, 1200 + new_vb - 4)
            new_exp = quantize_exposure(int(round(exposure * 0.78)), max_allowed, mains_hz)
            if new_exp == exposure:
                new_exp = max(4, exposure - 104)
            cand_vb = fit_vblank_for_exposure(new_exp)
            if (new_vb - cand_vb) >= 256:
                new_vb = cand_vb
    return new_vb, new_exp, new_gain, 0


def seed_exposure_from_lux(lux: Optional[float], mains_hz: int = 50) -> tuple[int, int, int]:
    """Return initial ov02a10 (vblank, exposure [4..7196], analogue_gain [16..248]) for lux."""
    if lux is None:
        exp, gain = quantize_exposure(1250, 3196, mains_hz), 64
    elif lux < 3.0:
        exp, gain = quantize_exposure(6250, 7196, mains_hz), 160
    elif lux < 15.0:
        exp, gain = quantize_exposure(4167, 7196, mains_hz), 64
    elif lux < 50.0:
        exp, gain = quantize_exposure(2500, 3196, mains_hz), 64
    elif lux < 150.0:
        exp, gain = quantize_exposure(1250, 3196, mains_hz), 48
    elif lux < 400.0:
        exp, gain = quantize_exposure(833, 3196, mains_hz), 32
    else:
        exp, gain = quantize_exposure(417, 3196, mains_hz), 24
    return fit_vblank_for_exposure(exp), exp, gain


class V4L2Cam:
    """Persistent zero-subprocess V4L2 MPLANE + Micro-ISP wrapper around libv4l2_cam.so."""

    def __init__(self, video_dev: str = DEFAULT_VIDEO_DEV, subdev_path: str = "") -> None:
        lib = ctypes.CDLL(str(_find_v4l2_cam_lib()))
        lib.v4l2_cam_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.v4l2_cam_open.restype = ctypes.c_void_p
        lib.v4l2_cam_set_vblank.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.v4l2_cam_set_vblank.restype = ctypes.c_int
        lib.v4l2_cam_set_exposure.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.v4l2_cam_set_exposure.restype = ctypes.c_int
        lib.v4l2_cam_set_isp.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.v4l2_cam_set_isp.restype = ctypes.c_int
        lib.v4l2_cam_set_als_lux.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.v4l2_cam_set_als_lux.restype = ctypes.c_int
        lib.v4l2_cam_get_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.v4l2_cam_get_info.restype = ctypes.c_int
        lib.v4l2_cam_grab_gray.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.v4l2_cam_grab_gray.restype = ctypes.c_int
        lib.v4l2_cam_grab_gray_stats.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.v4l2_cam_grab_gray_stats.restype = ctypes.c_int
        lib.v4l2_cam_grab_rgb_stats.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.v4l2_cam_grab_rgb_stats.restype = ctypes.c_int
        self._has_set_crop = hasattr(lib, "v4l2_cam_set_crop")
        if self._has_set_crop:
            lib.v4l2_cam_set_crop.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
            ]
            lib.v4l2_cam_set_crop.restype = ctypes.c_int
        self._has_neon_mad = hasattr(lib, "v4l2_cam_motion_mad")
        if self._has_neon_mad:
            lib.v4l2_cam_motion_mad.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            lib.v4l2_cam_motion_mad.restype = ctypes.c_float
        lib.v4l2_cam_close.argtypes = [ctypes.c_void_p]

        self._lib = lib
        vdev = resolve_camera_video_dev(video_dev)
        if vdev != video_dev:
            LOG.info("Resolved camera V4L2 device '%s' -> %s", video_dev, vdev)
        self._vdev = vdev
        media_res = ensure_camera_media_pipeline()
        if media_res.get("changed"):
            LOG.info(
                "Aligned camera media pipeline (%s -> %s, actions=%s)",
                media_res.get("media_dev"),
                media_res.get("target_fmt"),
                ",".join(str(a) for a in media_res.get("actions", ())),
            )
        elif not media_res.get("ok"):
            LOG.warning("Camera media pipeline alignment skipped/failed: %s", media_res.get("reason"))
        self._cam = lib.v4l2_cam_open(vdev.encode("utf-8"), subdev_path.encode("utf-8"))
        if not self._cam:
            raise RuntimeError(f"Failed to open persistent V4L2 camera ({vdev})")
        self._buf = (ctypes.c_uint8 * (96 * 96))()
        self._rgb_buf = None
        self._rgb_buf_cap = 0
        self._mean_luma = ctypes.c_float(0.0)
        self._p50_luma = ctypes.c_float(0.0)
        self._p98_luma = ctypes.c_float(0.0)

    def set_vblank(self, vblank: int) -> None:
        if self._cam:
            self._lib.v4l2_cam_set_vblank(self._cam, int(vblank))

    def set_exposure(self, exposure: int, gain: int) -> None:
        if self._cam:
            self._lib.v4l2_cam_set_exposure(self._cam, int(exposure), int(gain))

    def set_isp(self, gamma_lsc: bool = True, clahe: bool = True, black_level: int = 12) -> None:
        if self._cam:
            self._lib.v4l2_cam_set_isp(
                self._cam, 1 if gamma_lsc else 0, 1 if clahe else 0, int(black_level)
            )

    def set_als_lux(self, lux: float) -> None:
        if self._cam:
            self._lib.v4l2_cam_set_als_lux(self._cam, float(lux))

    def set_crop(self, x0: int, y0: int, w: int, h: int) -> bool:
        if self._cam and self._has_set_crop:
            return int(self._lib.v4l2_cam_set_crop(self._cam, int(x0), int(y0), int(w), int(h))) == 0
        return False

    def get_info(self) -> tuple[bool, float, float]:
        if not self._cam:
            return False, 1.18, 1.25
        is10 = ctypes.c_int(0)
        rq8 = ctypes.c_int(302)
        bq8 = ctypes.c_int(320)
        self._lib.v4l2_cam_get_info(
            self._cam, ctypes.byref(is10), ctypes.byref(rq8), ctypes.byref(bq8)
        )
        return bool(is10.value), round(rq8.value / 256.0, 3), round(bq8.value / 256.0, 3)

    def grab_gray96_stats(
        self,
        rotate_deg: int = 0,
        wait_fresh: bool = False,
        rotate_180: Optional[bool] = None,
    ) -> tuple[bytes, float, float, float]:
        rot = (180 if rotate_180 else 0) if rotate_180 is not None else int(rotate_deg)
        rc = self._lib.v4l2_cam_grab_gray_stats(
            self._cam,
            self._buf,
            96,
            96,
            rot,
            1 if wait_fresh else 0,
            ctypes.byref(self._mean_luma),
            ctypes.byref(self._p50_luma),
            ctypes.byref(self._p98_luma),
        )
        if rc < 0:
            raise OSError(-rc, f"v4l2_cam_grab_gray_stats failed ({rc})")
        return (
            bytes(self._buf),
            float(self._mean_luma.value),
            float(self._p50_luma.value),
            float(self._p98_luma.value),
        )

    def grab_gray96(
        self,
        rotate_deg: int = 0,
        wait_fresh: bool = False,
        rotate_180: Optional[bool] = None,
    ) -> tuple[bytes, float]:
        gray, mean_luma, _, _ = self.grab_gray96_stats(
            rotate_deg=rotate_deg, wait_fresh=wait_fresh, rotate_180=rotate_180
        )
        return gray, mean_luma

    def grab_rgb_stats(
        self,
        width: int = 96,
        height: int = 96,
        rotate_deg: int = 0,
        wait_fresh: bool = False,
    ) -> tuple[bytes, float, float, float]:
        need = int(width) * int(height) * 3
        if self._rgb_buf is None or need > self._rgb_buf_cap:
            self._rgb_buf = (ctypes.c_uint8 * need)()
            self._rgb_buf_cap = need
        rc = self._lib.v4l2_cam_grab_rgb_stats(
            self._cam,
            self._rgb_buf,
            int(width),
            int(height),
            int(rotate_deg),
            1 if wait_fresh else 0,
            ctypes.byref(self._mean_luma),
            ctypes.byref(self._p50_luma),
            ctypes.byref(self._p98_luma),
        )
        if rc < 0:
            raise OSError(-rc, f"v4l2_cam_grab_rgb_stats failed ({rc})")
        return (
            bytes(self._rgb_buf[:need]),
            float(self._mean_luma.value),
            float(self._p50_luma.value),
            float(self._p98_luma.value),
        )

    def motion_mad(self, a: bytes, b: bytes) -> float:
        n = min(len(a), len(b))
        if n <= 0:
            return 0.0
        if self._has_neon_mad:
            return float(self._lib.v4l2_cam_motion_mad(a, b, n))
        return sum(abs(x - y) for x, y in zip(a[::4], b[::4], strict=True)) / max(1, (n + 3) // 4)

    def close(self) -> None:
        if self._cam:
            self._lib.v4l2_cam_close(self._cam)
            self._cam = None


class VP6SpatialDepthRunner:
    """Optional Core 1 runner for VP6SpatialDepthNet INT8 multi-task presence + zone + depth."""

    def __init__(self, apu, model_json_path: str, core: int = 1) -> None:
        mp = Path(model_json_path)
        model = json.loads(mp.read_text(encoding="utf-8"))
        cand_weights = mp.with_name(mp.name.replace("_model.json", "_weights.bin"))
        if not cand_weights.exists():
            cand_weights = mp.with_name("vp6_multitask_rgb_weights.bin" if "rgb" in mp.name.lower() else "vp6_multitask_weights.bin")
        weights_bytes = cand_weights.read_bytes()
        self.apu = apu
        self.core = core
        self.out_slot = int(model["out_slot"])
        self.out_scale = float(model["out_scale"])
        self.out_zp = int(model["out_zp"])
        max_act_bytes = max(64, int(model["max_act_bytes"]))
        self.graph_flags = APU_GRAPH_FLAG_TCM_PINGPONG if max_act_bytes <= 65536 else 0
        steps_meta = model["steps"]
        self.in_c = int(steps_meta[0]["in_c"]) if steps_meta else 1
        self.num_steps = len(steps_meta)

        step_sz = ctypes.sizeof(ApuGraphStep)
        steps_arr = (ApuGraphStep * self.num_steps)()
        for i, s in enumerate(steps_meta):
            st = steps_arr[i]
            st.a_bo = 2 + int(s["in_slot"])
            st.b_bo = 1
            st.c_bo = 2 + int(s["out_slot"])
            st.bias_bo = 1
            st.qparams_bo = 1
            st.reserved = 0
            st.a_off = 0
            st.b_off = int(s["flt_off"])
            st.c_off = 0
            st.bias_off = int(s["bias_off"])
            st.qparams_off = int(s["qp_off"])
            if s["op"] == "PW":
                st.op = APU_GRAPH_OP_GEMM_I8
                st.u.gemm = ApuGemmI8Args(
                    m=int(s["in_h"]) * int(s["in_w"]),
                    n=int(s["out_c"]),
                    k=int(s["in_c"]),
                    zp_a=int(s["zp_in"]),
                    zp_b=int(s["zp_filt"]),
                    zp_out=int(s["zp_out"]),
                    mult=int(s["act_min"]),
                    shift=int(s["act_max"]),
                    flags=APU_GEMM_FLAG_PER_CHANNEL,
                    has_bias=1,
                )
            else:
                st.op = APU_GRAPH_OP_CONV2D_I8 if s["op"] == "CONV" else APU_GRAPH_OP_DEPTHWISE_CONV2D_I8
                st.u.conv = ApuConv2dI8Args(
                    in_h=int(s["in_h"]),
                    in_w=int(s["in_w"]),
                    in_c=int(s["in_c"]),
                    out_h=int(s["out_h"]),
                    out_w=int(s["out_w"]),
                    out_c=int(s["out_c"]),
                    kh=int(s["kh"]),
                    kw=int(s["kw"]),
                    stride_h=int(s["stride"]),
                    stride_w=int(s["stride"]),
                    pad_top=int(s["pad_top"]),
                    pad_left=int(s["pad_left"]),
                    zp_in=int(s["zp_in"]),
                    zp_filt=int(s["zp_filt"]),
                    zp_out=int(s["zp_out"]),
                    mult=int(s["act_min"]),
                    shift=int(s["act_max"]),
                    flags=APU_GEMM_FLAG_PER_CHANNEL,
                    has_bias=1,
                )

        self.steps_bo = apu.alloc_bo(self.num_steps * step_sz)
        self.weights_bo = apu.alloc_bo(len(weights_bytes))
        self.act0_bo = apu.alloc_bo(max_act_bytes)
        self.act1_bo = apu.alloc_bo(max_act_bytes)
        self.act_bos = (self.act0_bo, self.act1_bo)
        self.data_bos = [self.weights_bo, self.act0_bo, self.act1_bo]
        self.steps_bo.write(ctypes.string_at(steps_arr, self.num_steps * step_sz))
        self.weights_bo.write(weights_bytes)

    def _infer_u8_bytes(self, u8_bytes: bytes) -> dict[str, object]:
        self.act0_bo.write(bytes((b - 128) & 0xFF for b in u8_bytes))
        cyc = self.apu.exec_graph(
            self.steps_bo, self.num_steps, self.data_bos, flags=self.graph_flags, core=self.core
        )
        q_vals = struct.unpack("<720b", self.act_bos[self.out_slot].read(720))
        sc = self.out_scale
        zp = self.out_zp

        pres = [(q_vals[i * 5 + 0] - zp) * sc for i in range(144)]
        z0 = [(q_vals[i * 5 + 1] - zp) * sc for i in range(144)]
        z1 = [(q_vals[i * 5 + 2] - zp) * sc for i in range(144)]
        z2 = [(q_vals[i * 5 + 3] - zp) * sc for i in range(144)]
        dep = [max(0.25, min(4.6, (q_vals[i * 5 + 4] - zp) * sc)) for i in range(144)]

        s_idx = sorted(range(144), key=lambda k: pres[k], reverse=True)
        pres_logit = 0.6 * (sum(pres[k] for k in s_idx[:8]) / 8.0) + 0.4 * (sum(pres) / 144.0)
        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, pres_logit))))

        if prob < 0.50:
            return {"prob": prob, "zone": "empty", "depth_m": 0.0, "vp6_ms": cyc / 525000.0}

        w_sum = 1e-6
        zl0 = zl1 = zl2 = 0.0
        for i in range(144):
            w = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, pres[i]))))
            w_sum += w
            zl0 += z0[i] * w
            zl1 += z1[i] * w
            zl2 += z2[i] * w
        zs = (zl0 / w_sum, zl1 / w_sum, zl2 / w_sum)
        zid = max(range(3), key=lambda idx: zs[idx]) + 1

        top8_d = sorted(dep[k] for k in s_idx[:8])
        pos = 0.20 * (len(top8_d) - 1)
        lo = int(math.floor(pos))
        hi = min(len(top8_d) - 1, lo + 1)
        frac = pos - lo
        est_d = top8_d[lo] * (1.0 - frac) + top8_d[hi] * frac
        return {"prob": prob, "zone": SPATIAL_ZONES[zid], "depth_m": est_d, "vp6_ms": cyc / 525000.0}

    def infer_gray96(self, gray96: bytes) -> dict[str, object]:
        if self.in_c == 3:
            rgb = bytearray(len(gray96) * 3)
            for idx, b in enumerate(gray96):
                rgb[idx * 3 + 0] = b
                rgb[idx * 3 + 1] = b
                rgb[idx * 3 + 2] = b
            return self._infer_u8_bytes(bytes(rgb))
        return self._infer_u8_bytes(gray96)

    def infer_rgb96(self, rgb96: bytes) -> dict[str, object]:
        return self._infer_u8_bytes(rgb96)

    def close(self) -> None:
        for bo in (self.steps_bo, self.weights_bo, self.act0_bo, self.act1_bo):
            bo.close()


class DisplayStandbyBridge:
    """Routes VP6 display transitions through kukui-display-agent's 5-tier arbiter with D-Bus fallback."""

    def __init__(self, enabled: bool, agent_url: str = "") -> None:
        self.enabled = enabled
        self.agent_url = agent_url.rstrip("/")
        self._api_client = (
            KukuiApiClient(self.agent_url, client_name="vp6-proximity", timeout_s=0.6)
            if self.agent_url
            else None
        )
        self.woke_by_proximity = False
        self._iface = None
        self._cached_active: Optional[bool] = None
        self._cached_active_ts: float = 0.0
        self._last_far_report_ts: float = 0.0

    def _post_arbiter(
        self,
        state: str,
        *,
        confidence: float,
        tta_passes: int,
        reason: str,
        vp6_meta: Optional[dict[str, object]] = None,
    ) -> Optional[dict[str, object]]:
        if self._api_client is None:
            return None
        try:
            _status, _headers, parsed = self._api_client.post_json(
                "/display/state",
                {
                    "source": "VP6_INFERENCE",
                    "state": state,
                    "confidence": round(float(confidence), 4),
                    "tta_passes": int(tta_passes),
                    "reason": reason,
                    "vp6_meta": vp6_meta or {},
                },
            )
            return parsed
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None

    def report_far_presence(
        self,
        *,
        confidence: float,
        tta_passes: int,
        vp6_meta: Optional[dict[str, object]] = None,
    ) -> None:
        if not self.enabled or not self.agent_url:
            return
        now = time.monotonic()
        if (now - self._last_far_report_ts) < 10.0:
            return
        self._last_far_report_ts = now
        self._post_arbiter(
            "STANDBY",
            confidence=confidence,
            tta_passes=tta_passes,
            reason="vp6_far_presence",
            vp6_meta=vp6_meta,
        )

    def _get_dbus_iface(self):
        if dbus is None:
            return None
        if self._iface is not None:
            return self._iface
        if "DBUS_SESSION_BUS_ADDRESS" not in os.environ:
            os.environ["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path=/run/user/{os.getuid()}/bus"
        bus = dbus.SessionBus()
        obj = bus.get_object("org.gnome.ScreenSaver", "/org/gnome/ScreenSaver")
        self._iface = dbus.Interface(obj, "org.gnome.ScreenSaver")
        return self._iface

    def _gdbus(self, *args: str) -> Optional[str]:
        env = os.environ.copy()
        if "DBUS_SESSION_BUS_ADDRESS" not in env:
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path=/run/user/{os.getuid()}/bus"
        try:
            res = subprocess.run(
                ["gdbus", *args],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=2.0,
                check=False,
            )
            if res.returncode == 0:
                return res.stdout.decode("utf-8", "ignore").strip()
            return None
        except (subprocess.SubprocessError, OSError):
            return None

    def is_standby_active(self) -> Optional[bool]:
        if not self.enabled:
            return None
        if dbus is not None:
            try:
                val = bool(self._get_dbus_iface().GetActive())
                self._cached_active = val
                self._cached_active_ts = time.monotonic()
                return val
            except Exception:
                self._iface = None
        out = self._gdbus(
            "call", "--session",
            "--dest", "org.gnome.ScreenSaver",
            "--object-path", "/org/gnome/ScreenSaver",
            "--method", "org.gnome.ScreenSaver.GetActive",
        )
        if out is None:
            return None
        if "true" in out.lower():
            self._cached_active = True
            self._cached_active_ts = time.monotonic()
            return True
        if "false" in out.lower():
            self._cached_active = False
            self._cached_active_ts = time.monotonic()
            return False
        return None

    def refresh_standby_cache(self, max_age_s: float = 5.0) -> Optional[bool]:
        if not self.enabled:
            return None
        if self._cached_active is None or (time.monotonic() - self._cached_active_ts) >= max_age_s:
            return self.is_standby_active()
        return self._cached_active

    def _set_active(self, active: bool, nonblocking: bool = False) -> bool:
        if dbus is not None:
            try:
                iface = self._get_dbus_iface()
                if nonblocking:
                    iface.SetActive(bool(active), ignore_reply=True)
                else:
                    iface.SetActive(bool(active))
                return True
            except Exception:
                self._iface = None
        res = self._gdbus(
            "call", "--session",
            "--dest", "org.gnome.ScreenSaver",
            "--object-path", "/org/gnome/ScreenSaver",
            "--method", "org.gnome.ScreenSaver.SetActive",
            "true" if active else "false",
        )
        return res is not None

    def wake_from_standby(
        self,
        *,
        confidence: float = 1.0,
        tta_passes: int = 1,
        vp6_meta: Optional[dict[str, object]] = None,
    ) -> bool:
        if not self.enabled:
            return False
        now = time.monotonic()
        if self.woke_by_proximity and self._cached_active is False and (now - self._cached_active_ts) < 12.0:
            return False
        if self.agent_url:
            resp = self._post_arbiter(
                "ACTIVE",
                confidence=confidence,
                tta_passes=tta_passes,
                reason="vp6_near_wake",
                vp6_meta=vp6_meta,
            )
            if isinstance(resp, dict) and isinstance(resp.get("decision"), dict):
                dec = resp["decision"]
                accepted = bool(dec.get("accepted"))
                changed = bool(dec.get("changed"))
                if accepted:
                    self._cached_active = False
                    self._cached_active_ts = time.monotonic()
                    if changed:
                        self.woke_by_proximity = True
                        LOG.info("Arbiter woke display via VP6 (conf=%.2f tta=%d)", confidence, tta_passes)
                        return True
                return False
        active = (
            self._cached_active
            if (self._cached_active is not None and (now - self._cached_active_ts) < 12.0)
            else self.is_standby_active()
        )
        if active is True and self._set_active(False, nonblocking=True):
            self.woke_by_proximity = True
            self._cached_active = False
            self._cached_active_ts = time.monotonic()
            LOG.info("Woke ha-shell from Far StandBy (proximity=near)")
            return True
        return False

    def enter_standby_if_woke(
        self,
        *,
        confidence: float = 0.0,
        tta_passes: int = 1,
        vp6_meta: Optional[dict[str, object]] = None,
    ) -> bool:
        if not self.woke_by_proximity:
            return False
        if self.agent_url:
            resp = self._post_arbiter(
                "STANDBY",
                confidence=confidence,
                tta_passes=tta_passes,
                reason="vp6_room_empty",
                vp6_meta=vp6_meta,
            )
            if isinstance(resp, dict) and isinstance(resp.get("decision"), dict):
                dec = resp["decision"]
                if dec.get("accepted"):
                    self._cached_active = True
                    self._cached_active_ts = time.monotonic()
                    self.woke_by_proximity = False
                    if dec.get("changed"):
                        LOG.info("Arbiter returned display to STANDBY after room emptied")
                    return True
                # Rejected (e.g., user physically woke in the meantime) -> clear vp6_woke flag cleanly
                self.woke_by_proximity = False
                return False
        if self.is_standby_active() is False:
            if self._set_active(True, nonblocking=True):
                self._cached_active = True
                self._cached_active_ts = time.monotonic()
                LOG.info("Returned ha-shell to Far StandBy after room emptied")
        self.woke_by_proximity = False
        return True


def run_daemon(args: argparse.Namespace) -> None:
    stop_requested = False

    def _on_signal(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    def _sleep_interruptible(seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while not stop_requested:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            time.sleep(min(0.25, rem))

    near_streak = 0
    far_streak = 0
    empty_since: Optional[float] = time.monotonic()
    last_present_ts = 0.0
    presence_on = False
    stable_state = "empty"
    last_pub_ts = 0.0
    last_snap_ts = 0.0
    last_snap_state: Optional[str] = None
    last_pub_state: Optional[str] = None
    last_pub_presence: Optional[str] = None
    last_pub_attrs: Optional[dict[str, object]] = None

    def _on_mqtt_connect(client: MQTTLiteClient) -> None:
        publish_ha_discovery(
            client,
            "binary_sensor",
            "kukui_vp6_presence",
            {
                "name": "Kukui VP6 Visual Presence",
                "state_topic": "kukui/vp6_npu/proximity/presence",
                "availability_topic": AVAIL_TOPIC,
                "payload_available": "online",
                "payload_not_available": "offline",
                "device_class": "occupancy",
                "payload_on": "ON",
                "payload_off": "OFF",
                "icon": "mdi:account-eye",
            },
        )
        publish_ha_discovery(
            client,
            "sensor",
            "kukui_vp6_proximity",
            {
                "name": "Kukui VP6 Proximity",
                "state_topic": "kukui/vp6_npu/proximity/state",
                "json_attributes_topic": "kukui/vp6_npu/proximity/attrs",
                "availability_topic": AVAIL_TOPIC,
                "payload_available": "online",
                "payload_not_available": "offline",
                "icon": "mdi:radar",
            },
        )
        client.publish(AVAIL_TOPIC, "online", retain=True)
        if last_pub_presence is not None and last_pub_state is not None:
            client.publish("kukui/vp6_npu/proximity/presence", last_pub_presence, retain=True)
            client.publish("kukui/vp6_npu/proximity/state", last_pub_state, retain=True)
            if last_pub_attrs is not None:
                client.publish("kukui/vp6_npu/proximity/attrs", last_pub_attrs, retain=True)
        LOG.info("MQTT connected: published HA discovery and availability=online")

    mqtt = MQTTLiteClient(
        args.mqtt_host,
        args.mqtt_port,
        client_id="kukui-vp6-proximity",
        keepalive=30,
        will_topic=AVAIL_TOPIC,
        will_payload="offline",
        will_retain=True,
        on_connect=_on_mqtt_connect,
    )
    mqtt.ensure_connected()
    display = DisplayStandbyBridge(enabled=not args.no_display_control, agent_url=args.agent_url)
    als_path = _find_als_path()

    det: Optional[VP6PersonDetector] = None
    spatial: Optional[VP6SpatialDepthRunner] = None
    cam: Optional[V4L2Cam] = None
    vp6_was_lost = False
    last_vp6_err_log = 0.0
    cam_fail_streak = 0
    vblank = 2000
    exposure = 1250
    gain = 64
    settle_frames = 1
    prev_gray96: Optional[bytes] = None
    bg_ref_gray96: Optional[bytes] = None
    ae_changed_prev = False
    prob_hist: deque[float] = deque(maxlen=3)
    burst_mode = False
    last_spatial: Optional[dict[str, object]] = None
    last_spatial_ts = 0.0
    fusion_reason = "none"
    last_res: Optional[dict[str, object]] = None
    last_npu_ts = 0.0
    cam_cfg = dict(DEFAULT_CAM_RUNTIME_CONFIG)
    cam_cfg["gamma_lsc"] = not args.no_gamma_lsc
    cam_cfg["clahe"] = not args.no_clahe
    cam_cfg["far_threshold"] = args.far_threshold
    cam_cfg["near_threshold"] = args.near_threshold
    cam_cfg["static_bg_mad"] = args.static_bg_mad
    cam_cfg_path = Path(
        getattr(args, "cam_config", None)
        or os.environ.get("VP6_CAM_CONFIG")
        or DEFAULT_CAM_CONFIG_PATH
    )
    cam_cfg_mtime_ns = -1
    last_cam_cfg_check = 0.0
    cam_config_source = "defaults"
    ae_oob_streak = 0
    if cam_cfg_path.exists():
        try:
            cam_cfg = load_cam_runtime_config(cam_cfg_path, cam_cfg)
            cam_cfg_mtime_ns = cam_cfg_path.stat().st_mtime_ns
            cam_config_source = "file"
            args.far_threshold = float(cam_cfg["far_threshold"])
            args.near_threshold = float(cam_cfg["near_threshold"])
            args.static_bg_mad = float(cam_cfg["static_bg_mad"])
        except (OSError, ValueError) as exc:
            LOG.warning("Ignoring invalid %s (%s)", cam_cfg_path, exc)

    isp_mode = (
        ("rggb_awb+gamma+lsc" if bool(cam_cfg["gamma_lsc"]) else "linear")
        + ("+clahe" if bool(cam_cfg["clahe"]) else "")
    )
    rot_deg = read_accel_rotation() if args.rotate == "auto" else int(args.rotate)
    prev_rot_deg = rot_deg
    if args.no_spatial:
        spatial_model_path = ""
    elif args.spatial_model:
        spatial_model_path = args.spatial_model
    elif DEFAULT_SPATIAL_MODEL_PATH.exists():
        spatial_model_path = str(DEFAULT_SPATIAL_MODEL_PATH)
    else:
        spatial_model_path = ""

    LOG.info(
        "Started VP6 Core %d persistent V4L2 proximity daemon (%s, isp=%s, rot=%d (%s), mains=%dHz, spatial=%s, multiview=%s)",
        args.core, args.video_dev, isp_mode, rot_deg, args.rotate, args.mains_hz, bool(spatial_model_path), not args.no_multiview_tta,
    )

    try:
        while not stop_requested:
            loop_t0 = time.monotonic()
            mqtt.maybe_keepalive()
            if args.rotate == "auto":
                rot_deg = read_accel_rotation()
                if rot_deg != prev_rot_deg:
                    bg_ref_gray96 = None
                    prev_rot_deg = rot_deg

            if det is None:
                try:
                    det = VP6PersonDetector(model_path=args.model, core=args.core)
                    if spatial_model_path and Path(spatial_model_path).exists():
                        spatial = VP6SpatialDepthRunner(det.apu, spatial_model_path, core=args.core)
                        LOG.info(
                            "VP6 Core %d spatial depth model ready (%s, in_c=%d)",
                            args.core, spatial_model_path, spatial.in_c,
                        )
                    if vp6_was_lost:
                        LOG.info("Recovered VP6 Core %d person detector", args.core)
                    else:
                        LOG.info("VP6 Core %d MobileNetV1 person detector ready", args.core)
                    vp6_was_lost = False
                except (OSError, RuntimeError) as exc:
                    vp6_was_lost = True
                    now_err = time.monotonic()
                    if (now_err - last_vp6_err_log) >= 30.0:
                        last_vp6_err_log = now_err
                        LOG.warning("VP6 Core %d unavailable (%s); retrying in 3s", args.core, exc)
                    _sleep_interruptible(3.0)
                    continue

            if cam is None:
                try:
                    cam = V4L2Cam(video_dev=args.video_dev, subdev_path=args.subdev)
                    cam.set_isp(
                        gamma_lsc=bool(cam_cfg["gamma_lsc"]),
                        clahe=bool(cam_cfg["clahe"]),
                        black_level=int(cam_cfg["black_level"]),
                    )
                    cam.set_crop(
                        int(cam_cfg["crop_x0"]),
                        int(cam_cfg["crop_y0"]),
                        int(cam_cfg["crop_w"]),
                        int(cam_cfg["crop_h"]),
                    )
                    lux = read_als_lux(als_path)
                    vblank, exposure, gain = seed_exposure_from_lux(lux, mains_hz=args.mains_hz)
                    cam.set_vblank(vblank)
                    cam.set_exposure(exposure, gain)
                    settle_frames = 2
                    prev_gray96 = None
                    bg_ref_gray96 = None
                    ae_changed_prev = False
                    ae_oob_streak = 0
                    LOG.info(
                        "Opened persistent V4L2 stream (lux=%s, vb=%d, exp=%d, gain=%d, isp=%s, crop=[%d,%d,%d,%d], src=%s)",
                        lux, vblank, exposure, gain, isp_mode,
                        int(cam_cfg["crop_x0"]), int(cam_cfg["crop_y0"]),
                        int(cam_cfg["crop_w"]), int(cam_cfg["crop_h"]),
                        cam_config_source,
                    )
                except (OSError, RuntimeError) as exc:
                    cam_fail_streak += 1
                    if cam_fail_streak == 1 or cam_fail_streak % 20 == 0:
                        LOG.warning("V4L2 camera open failed (%s); retrying in 3s", exc)
                    _sleep_interruptible(3.0)
                    continue

            t_cap0 = time.monotonic()
            try:
                gray96, mean_luma, p50_luma, p98_luma = cam.grab_gray96_stats(
                    rotate_deg=rot_deg, wait_fresh=(settle_frames > 0)
                )
                if settle_frames > 0:
                    settle_frames -= 1
                    # Skip initial startup/severely-clipped pre-AE frame before running NPU
                    if settle_frames > 0:
                        continue
            except OSError as exc:
                cam_fail_streak += 1
                LOG.warning("V4L2 grab failed (%s; streak=%d)", exc, cam_fail_streak)
                if cam_fail_streak >= 3:
                    cam.close()
                    cam = None
                _sleep_interruptible(2.0)
                continue
            cap_ms = (time.monotonic() - t_cap0) * 1000.0
            if cam_fail_streak >= 3:
                LOG.info("V4L2 camera recovered after %d failures", cam_fail_streak)
            cam_fail_streak = 0

            if prev_gray96 is not None:
                motion_mad = cam.motion_mad(gray96, prev_gray96)
            else:
                motion_mad = 0.0
            prev_gray96 = gray96
            ae_guard = ae_changed_prev
            bg_diff_mad = cam.motion_mad(gray96, bg_ref_gray96) if bg_ref_gray96 is not None else None

            now_cfg = time.monotonic()
            if (now_cfg - last_cam_cfg_check) >= 1.0:
                last_cam_cfg_check = now_cfg
                try:
                    st_cfg = cam_cfg_path.stat()
                except OSError:
                    st_cfg = None
                if st_cfg is not None and st_cfg.st_mtime_ns != cam_cfg_mtime_ns:
                    try:
                        prev_cfg = cam_cfg
                        cam_cfg = load_cam_runtime_config(cam_cfg_path, cam_cfg)
                        cam_cfg_mtime_ns = st_cfg.st_mtime_ns
                        cam_config_source = "file"
                        args.far_threshold = float(cam_cfg["far_threshold"])
                        args.near_threshold = float(cam_cfg["near_threshold"])
                        args.static_bg_mad = float(cam_cfg["static_bg_mad"])
                        isp_mode = (
                            ("rggb_awb+gamma+lsc" if bool(cam_cfg["gamma_lsc"]) else "linear")
                            + ("+clahe" if bool(cam_cfg["clahe"]) else "")
                        )
                        cam.set_isp(
                            gamma_lsc=bool(cam_cfg["gamma_lsc"]),
                            clahe=bool(cam_cfg["clahe"]),
                            black_level=int(cam_cfg["black_level"]),
                        )
                        crop_keys = ("crop_x0", "crop_y0", "crop_w", "crop_h")
                        if any(cam_cfg[k] != prev_cfg[k] for k in crop_keys):
                            cam.set_crop(
                                int(cam_cfg["crop_x0"]),
                                int(cam_cfg["crop_y0"]),
                                int(cam_cfg["crop_w"]),
                                int(cam_cfg["crop_h"]),
                            )
                            bg_ref_gray96 = None
                            prev_gray96 = None
                            last_res = None
                            last_spatial = None
                            last_pub_ts = 0.0
                        if cam_cfg["black_level"] != prev_cfg["black_level"]:
                            bg_ref_gray96 = None
                            last_res = None
                            last_pub_ts = 0.0
                        ae_oob_streak = 0
                        LOG.info(
                            "Hot-reloaded %s (ae=[%.0f,%.0f], p98=%.0f, deb=%d, crop=[%d,%d,%d,%d], bl=%d)",
                            cam_cfg_path,
                            float(cam_cfg["ae_p50_lo"]), float(cam_cfg["ae_p50_hi"]),
                            float(cam_cfg["ae_p98_guard"]), int(cam_cfg["ae_debounce_frames"]),
                            int(cam_cfg["crop_x0"]), int(cam_cfg["crop_y0"]),
                            int(cam_cfg["crop_w"]), int(cam_cfg["crop_h"]),
                            int(cam_cfg["black_level"]),
                        )
                    except (OSError, ValueError) as exc:
                        LOG.warning("Ignoring invalid %s (%s)", cam_cfg_path, exc)

            als_lux = read_als_lux(als_path)
            if als_lux is not None:
                cam.set_als_lux(als_lux)
            base_lo = float(cam_cfg["ae_p50_lo"])
            base_hi = float(cam_cfg["ae_p50_hi"])
            lo_target, hi_target = (
                (max(20.0, base_lo - 10.0), min(240.0, base_hi + 15.0))
                if (burst_mode or near_streak == 1 or far_streak == 1)
                else (base_lo, base_hi)
            )
            new_vb, new_exp, new_gain, ae_oob_streak = compute_next_ae(
                p50_luma=p50_luma,
                p98_luma=p98_luma,
                vblank=vblank,
                exposure=exposure,
                gain=gain,
                mains_hz=args.mains_hz,
                lo_target=lo_target,
                hi_target=hi_target,
                p98_guard=float(cam_cfg["ae_p98_guard"]),
                p98_min_p50=float(cam_cfg["ae_p98_min_p50"]),
                gain_min=int(cam_cfg["ae_gain_min"]),
                oob_streak=ae_oob_streak,
                debounce_frames=int(cam_cfg["ae_debounce_frames"]),
            )

            ae_changed_now = (new_vb != vblank or new_exp != exposure or new_gain != gain)
            if ae_changed_now:
                if (
                    abs(new_exp - exposure) > max(1, exposure) * 0.25
                    or abs(new_gain - gain) > max(1, gain) * 0.25
                ):
                    bg_ref_gray96 = None
                if new_vb > vblank:
                    vblank = new_vb
                    cam.set_vblank(vblank)
                if new_exp != exposure or new_gain != gain:
                    exposure, gain = new_exp, new_gain
                    cam.set_exposure(exposure, gain)
                if new_vb < vblank:
                    vblank = new_vb
                    cam.set_vblank(vblank)
                if p50_luma < 35.0 or p50_luma > 220.0:
                    settle_frames = 1
            ae_changed_prev = ae_changed_now

            now = time.monotonic()
            is_dark = p50_luma < args.dark_luma and (als_lux is None or als_lux < 2.0)
            hb_interval = args.idle_heartbeat_interval * (1.5 if is_dark else 1.0)
            run_npu = (
                last_res is None
                or stable_state != "empty"
                or near_streak > 0
                or far_streak > 0
                or burst_mode
                or motion_mad >= args.motion_gate
                or (now - last_npu_ts) >= hb_interval
            )

            if not run_npu:
                display.refresh_standby_cache(max_age_s=5.0)
                if empty_since is not None and (now - empty_since) >= args.standby_hold_s:
                    display.enter_standby_if_woke()
                if last_present_ts > 0.0 and (now - last_present_ts) <= args.occupancy_hold_s:
                    presence_on = True
                else:
                    presence_on = False
                pres_str = "ON" if presence_on else "OFF"
                if (now - last_snap_ts) >= 2.0:
                    last_snap_ts = now
                    is_10bit, _, _ = cam.get_info()
                    _write_sensor_snapshot(
                        {
                            "presence": presence_on,
                            "proximity_zone": stable_state,
                            "person_prob": float(last_pub_attrs["person_prob"]) if last_pub_attrs else 0.0,
                            "als_lux": round(als_lux, 1) if als_lux is not None else None,
                            "p50_luma": round(p50_luma, 1),
                            "motion_mad": round(motion_mad, 2),
                            "bg_diff_mad": round(bg_diff_mad, 2) if bg_diff_mad is not None else None,
                            "depth_m": last_pub_attrs.get("depth_m") if last_pub_attrs else None,
                            "spatial_zone": last_pub_attrs.get("spatial_zone") if last_pub_attrs else None,
                            "spatial_prob": last_pub_attrs.get("spatial_prob") if last_pub_attrs else None,
                            "rotate_deg": rot_deg,
                            "is_10bit": is_10bit,
                            "isp_mode": last_pub_attrs["isp_mode"] if last_pub_attrs else isp_mode,
                            "updated_ts": round(time.time(), 3),
                        }
                    )
                if (now - last_pub_ts) >= 5.0 and last_pub_attrs is not None:
                    pub_attrs = dict(last_pub_attrs)
                    pub_attrs["motion_mad"] = round(motion_mad, 2)
                    pub_attrs["p50_luma"] = round(p50_luma, 1)
                    pub_attrs["capture_ms"] = round(cap_ms, 2)
                    pub_attrs["gain"] = gain
                    pub_attrs["exposure"] = exposure
                    pub_attrs["vblank"] = vblank
                    pub_attrs["crop"] = [
                        int(cam_cfg["crop_x0"]), int(cam_cfg["crop_y0"]),
                        int(cam_cfg["crop_w"]), int(cam_cfg["crop_h"]),
                    ]
                    pub_attrs["ae_p50_target"] = [round(float(cam_cfg["ae_p50_lo"]), 1), round(float(cam_cfg["ae_p50_hi"]), 1)]
                    mqtt.publish("kukui/vp6_npu/proximity/presence", pres_str, retain=True)
                    mqtt.publish("kukui/vp6_npu/proximity/state", stable_state, retain=True)
                    mqtt.publish("kukui/vp6_npu/proximity/attrs", pub_attrs, retain=True)
                    # Do not reset last_pub_ts here so periodic NPU heartbeats can publish fresh scores.
                poll_interval = 0.50 if is_dark else args.motion_poll_interval
                elapsed = time.monotonic() - loop_t0
                sleep_for = max(0.0, poll_interval - elapsed)
                if sleep_for > 0.005:
                    _sleep_interruptible(sleep_for)
                continue

            enable_mv = not args.no_multiview_tta
            allow_zoom = (not is_dark) and (motion_mad >= args.motion_gate or stable_state != "empty")
            try:
                res = evaluate_multiview_presence(
                    det.infer_gray96,
                    gray96,
                    far_threshold=args.far_threshold,
                    near_threshold=args.near_threshold,
                    near_hflip_avg=args.near_hflip_avg,
                    near_hflip_min=args.near_hflip_min,
                    far_hflip_avg=args.far_hflip_avg,
                    far_hflip_min=args.far_hflip_min,
                    zoom_far_threshold=args.zoom_far_threshold,
                    allow_zoom=allow_zoom,
                    enable_multiview=enable_mv,
                )
                last_res = res
                last_npu_ts = now
                cur_spatial: Optional[dict[str, object]] = None
                need_spatial = (
                    spatial is not None
                    and (
                        res["suggested_label"] != "empty"
                        or stable_state != "empty"
                        or near_streak > 0
                        or far_streak > 0
                        or last_spatial is None
                        or (now - last_spatial_ts) >= args.spatial_heartbeat_s
                    )
                )
                if need_spatial and spatial is not None:
                    if spatial.in_c == 3:
                        rgb96, _, _, _ = cam.grab_rgb_stats(96, 96, rotate_deg=rot_deg, wait_fresh=False)
                        cur_spatial = spatial.infer_rgb96(rgb96)
                    else:
                        cur_spatial = spatial.infer_gray96(gray96)
                    last_spatial = cur_spatial
                    last_spatial_ts = now
            except (OSError, RuntimeError) as exc:
                LOG.warning("VP6 Core %d inference error (%s); releasing handle for recovery", args.core, exc)
                if spatial is not None:
                    spatial.close()
                    spatial = None
                det.close()
                det = None
                vp6_was_lost = True
                last_vp6_err_log = time.monotonic()
                _sleep_interruptible(2.0)
                continue

            person_prob = float(res["person_prob"])
            raw_person_prob = float(res["raw_prob"])
            not_person_prob = float(res["not_person_prob"])
            prob_hist.append(person_prob)
            sorted_p = sorted(prob_hist)
            med_prob = sorted_p[len(sorted_p) // 2]
            if enable_mv:
                fast_wake = (
                    not is_dark
                    and not ae_guard
                    and stable_state != "near"
                    and near_streak == 0
                    and res["suggested_label"] == "near"
                    and person_prob >= args.fast_wake_avg
                    and float(res["min_prob"]) >= args.fast_wake_min
                    and motion_mad >= args.fast_wake_motion
                )
            else:
                fast_wake = (
                    not is_dark
                    and not ae_guard
                    and stable_state != "near"
                    and near_streak == 0
                    and person_prob >= args.fast_wake_threshold
                    and motion_mad >= args.fast_wake_motion
                )
            smooth_prob = (
                person_prob
                if fast_wake
                else (
                    max(person_prob, med_prob)
                    if (near_streak == 0 and far_streak == 0 and res["suggested_label"] == "near")
                    else med_prob
                )
            )

            if is_dark:
                label = "empty"
            elif enable_mv and res["tta_mode"] == "hflip" and res["suggested_label"] == "empty":
                # Ghost false positive rejected by HFlip symmetry check
                label = "empty"
            elif enable_mv and res["tta_mode"] == "zoom":
                # Center-zoom recovery can assert "far" presence only, never "near" wake
                label = "far" if res["suggested_label"] == "far" else "empty"
            elif enable_mv:
                if smooth_prob >= args.near_hflip_avg and res["suggested_label"] == "near":
                    label = "near"
                elif smooth_prob >= args.far_threshold or res["suggested_label"] in ("far", "near"):
                    label = "far"
                else:
                    label = "empty"
            elif smooth_prob >= args.near_threshold:
                label = "near"
            elif smooth_prob >= args.far_threshold:
                label = "far"
            else:
                label = "empty"

            if is_dark:
                fusion_reason = "none"
            else:
                label, fusion_reason = fuse_presence_and_spatial(
                    label,
                    stable_state=stable_state,
                    person_prob=person_prob,
                    raw_person_prob=raw_person_prob,
                    bg_diff_mad=bg_diff_mad,
                    spatial_res=cur_spatial,
                    static_bg_mad=args.static_bg_mad,
                )

            now = time.monotonic()
            if label == "near":
                near_streak = 2 if fast_wake else (near_streak + 1)
                far_streak = 0
                empty_since = None
                last_present_ts = now
            elif label == "far":
                near_streak = 0
                far_streak += 1
                empty_since = None
                last_present_ts = now
            else:
                near_streak = 0
                far_streak = 0
                if empty_since is None:
                    empty_since = now

            vp6_meta = {
                "zone": stable_state,
                "spatial_zone": last_spatial["zone"] if last_spatial else None,
                "depth_m": round(float(last_spatial["depth_m"]), 2) if (last_spatial and last_spatial["zone"] != "empty") else None,
            }
            if near_streak >= 2:
                stable_state = "near"
                vp6_meta["zone"] = "near"
                display.wake_from_standby(
                    confidence=smooth_prob,
                    tta_passes=int(res["tta_passes"]),
                    vp6_meta=vp6_meta,
                )
            elif far_streak >= 2:
                stable_state = "far"
                vp6_meta["zone"] = "far"
                display.report_far_presence(
                    confidence=smooth_prob,
                    tta_passes=int(res["tta_passes"]),
                    vp6_meta=vp6_meta,
                )
                display.refresh_standby_cache(max_age_s=5.0)
            elif empty_since is not None and (now - empty_since) >= 2.0:
                stable_state = "empty"
                display.refresh_standby_cache(max_age_s=5.0)

            if (
                not is_dark
                and not ae_guard
                and not ae_changed_now
                and label == "empty"
                and stable_state == "empty"
                and near_streak == 0
                and far_streak == 0
                and raw_person_prob < 0.35
                and motion_mad < 2.0
                and (cur_spatial is None or float(cur_spatial["prob"]) < 0.25)
            ):
                bg_ref_gray96 = update_bg_ref_gray96(bg_ref_gray96, gray96)

            if empty_since is not None and (now - empty_since) >= args.standby_hold_s:
                display.enter_standby_if_woke(
                    confidence=smooth_prob,
                    tta_passes=int(res["tta_passes"]),
                    vp6_meta={"zone": stable_state},
                )

            if last_present_ts > 0.0 and (now - last_present_ts) <= args.occupancy_hold_s:
                presence_on = True
            else:
                presence_on = False

            burst_mode = (
                (near_streak == 1)
                or (far_streak == 1)
                or (stable_state == "empty" and motion_mad >= args.motion_threshold)
            )
            if burst_mode:
                interval = 0.0
            elif stable_state == "empty" and near_streak == 0 and far_streak == 0:
                interval = 0.50 if is_dark else args.motion_poll_interval
            elif is_dark:
                interval = 2.5
            elif stable_state == "empty" and empty_since is not None and (now - empty_since) > 30.0:
                interval = args.idle_interval
            else:
                interval = args.active_interval

            effective_period = max(interval, (time.monotonic() - loop_t0) if burst_mode else interval)
            fps = round(1.0 / effective_period, 2) if effective_period > 0.0 else 0.0
            pres_str = "ON" if presence_on else "OFF"
            is_10bit, awb_r, awb_b = cam.get_info()
            effective_isp_mode = ("mbra10_" if is_10bit else "") + isp_mode
            attrs: dict[str, object] = {
                "person_prob": round(smooth_prob, 3),
                "raw_person_prob": round(raw_person_prob, 3),
                "not_person_prob": round(not_person_prob, 3),
                "tta_mode": res["tta_mode"],
                "tta_passes": res["tta_passes"],
                "hflip_prob": round(float(res["hflip_prob"]), 3) if res["hflip_prob"] is not None else None,
                "zoom_prob": round(float(res["zoom_prob"]), 3) if res["zoom_prob"] is not None else None,
                "mean_luma": round(mean_luma, 1),
                "p50_luma": round(p50_luma, 1),
                "p98_luma": round(p98_luma, 1),
                "als_lux": round(als_lux, 1) if als_lux is not None else None,
                "vblank": vblank,
                "exposure": exposure,
                "gain": gain,
                "is_10bit": is_10bit,
                "awb_r": awb_r,
                "awb_b": awb_b,
                "motion_mad": round(motion_mad, 2),
                "bg_diff_mad": round(bg_diff_mad, 2) if bg_diff_mad is not None else None,
                "ae_guard": ae_guard,
                "ae_oob_streak": ae_oob_streak,
                "ae_p50_target": [round(float(cam_cfg["ae_p50_lo"]), 1), round(float(cam_cfg["ae_p50_hi"]), 1)],
                "cam_config_source": cam_config_source,
                "crop": [
                    int(cam_cfg["crop_x0"]),
                    int(cam_cfg["crop_y0"]),
                    int(cam_cfg["crop_w"]),
                    int(cam_cfg["crop_h"]),
                ],
                "fusion_reason": fusion_reason,
                "burst_mode": burst_mode,
                "isp_mode": effective_isp_mode,
                "rotate_deg": rot_deg,
                "capture_ms": round(cap_ms, 2),
                "vp6_cycles": res["cycles"],
                "vp6_ms": round(float(res["vp6_ms"]), 2),
                "fps": fps,
                "model": "mobilenet_v1_0.25_96_int8",
            }
            if last_spatial is not None:
                attrs["depth_m"] = round(float(last_spatial["depth_m"]), 2) if last_spatial["zone"] != "empty" else None
                attrs["spatial_zone"] = last_spatial["zone"]
                attrs["spatial_prob"] = round(float(last_spatial["prob"]), 3)
                attrs["depth_vp6_ms"] = round(float(last_spatial["vp6_ms"]), 2)

            if stable_state != last_snap_state or (now - last_snap_ts) >= 2.0:
                last_snap_state = stable_state
                last_snap_ts = now
                _write_sensor_snapshot(
                    {
                        "presence": presence_on,
                        "proximity_zone": stable_state,
                        "person_prob": round(smooth_prob, 3),
                        "als_lux": round(als_lux, 1) if als_lux is not None else None,
                        "p50_luma": round(p50_luma, 1),
                        "motion_mad": round(motion_mad, 2),
                        "bg_diff_mad": attrs.get("bg_diff_mad"),
                        "depth_m": attrs.get("depth_m"),
                        "spatial_zone": attrs.get("spatial_zone"),
                        "spatial_prob": attrs.get("spatial_prob"),
                        "rotate_deg": rot_deg,
                        "is_10bit": is_10bit,
                        "isp_mode": effective_isp_mode,
                        "updated_ts": round(time.time(), 3),
                    }
                )

            if (
                stable_state != last_pub_state
                or pres_str != last_pub_presence
                or (now - last_pub_ts) >= 5.0
            ):
                last_pub_state = stable_state
                last_pub_presence = pres_str
                last_pub_attrs = attrs
                last_pub_ts = now
                mqtt.publish("kukui/vp6_npu/proximity/presence", pres_str, retain=True)
                mqtt.publish("kukui/vp6_npu/proximity/state", stable_state, retain=True)
                mqtt.publish("kukui/vp6_npu/proximity/attrs", attrs, retain=True)

            elapsed = time.monotonic() - loop_t0
            sleep_for = max(0.0, interval - elapsed)
            if sleep_for > 0.005:
                _sleep_interruptible(sleep_for)
    except KeyboardInterrupt:
        pass
    finally:
        LOG.info("Shutting down VP6 proximity daemon cleanly")
        if cam is not None:
            cam.close()
        if spatial is not None:
            spatial.close()
        if det is not None:
            det.close()
        mqtt.disconnect(publish_will=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MT8183 VP6 Core 1 Persistent-V4L2 MobileNetV1 Proximity Daemon")
    p.add_argument("--camera", "--video-dev", dest="video_dev", default=DEFAULT_VIDEO_DEV)
    p.add_argument("--subdev", default="")
    p.add_argument("--cam-config", default=None, help="Hot-reloaded JSON SSOT for Core 1 AE/ISP/ROI config")
    p.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    p.add_argument("--spatial-model", default="")
    p.add_argument("--no-spatial", action="store_true")
    p.add_argument("--spatial-heartbeat-s", type=float, default=5.0)
    p.add_argument("--static-bg-mad", type=float, default=5.5)
    p.add_argument("--core", type=int, default=1)
    p.add_argument("--far-threshold", type=float, default=0.52)
    p.add_argument("--near-threshold", type=float, default=0.78)
    p.add_argument("--active-interval", type=float, default=0.5)
    p.add_argument("--idle-interval", type=float, default=1.0)
    p.add_argument("--motion-poll-interval", type=float, default=0.20)
    p.add_argument("--idle-heartbeat-interval", type=float, default=3.0)
    p.add_argument("--motion-gate", type=float, default=3.0)
    p.add_argument("--fast-wake-threshold", type=float, default=0.92)
    p.add_argument("--fast-wake-avg", type=float, default=0.86)
    p.add_argument("--fast-wake-min", type=float, default=0.76)
    p.add_argument("--fast-wake-motion", type=float, default=4.5)
    p.add_argument("--near-hflip-avg", type=float, default=0.74)
    p.add_argument("--near-hflip-min", type=float, default=0.62)
    p.add_argument("--far-hflip-avg", type=float, default=0.56)
    p.add_argument("--far-hflip-min", type=float, default=0.44)
    p.add_argument("--zoom-far-threshold", type=float, default=0.72)
    p.add_argument("--no-multiview-tta", action="store_true")
    p.add_argument("--dark-luma", type=float, default=6.0)
    p.add_argument("--standby-hold-s", type=float, default=20.0)
    p.add_argument("--occupancy-hold-s", type=float, default=60.0)
    p.add_argument("--mains-hz", type=int, choices=[50, 60], default=50)
    p.add_argument("--rotate", choices=["0", "90", "180", "270", "auto"], default="0")
    p.add_argument("--motion-threshold", type=float, default=7.5)
    p.add_argument("--no-clahe", action="store_true")
    p.add_argument("--no-gamma-lsc", action="store_true")
    p.add_argument("--no-display-control", action="store_true")
    p.add_argument("--agent-url", default="http://127.0.0.1:10710")
    p.add_argument("--mqtt-host", default="127.0.0.1")
    p.add_argument("--mqtt-port", type=int, default=1883)
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging("vp6-proximity", level=logging.DEBUG if args.debug else logging.INFO)
    run_daemon(args)


if __name__ == "__main__":
    main()
