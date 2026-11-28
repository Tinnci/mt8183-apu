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
import signal
import struct
import subprocess
import sys
import time
from typing import Optional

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
from mqtt_lite import MQTTLiteClient, publish_ha_discovery
from vp6_tflite_runner import DEFAULT_MODEL_PATH, VP6PersonDetector

LOG = logging.getLogger("vp6-proximity")

DEFAULT_VIDEO_DEV = "/dev/video1"
AVAIL_TOPIC = "kukui/vp6_npu/proximity/availability"
LINE_TIME_US = 24.0
SPATIAL_ZONES = ("empty", "near", "mid", "far")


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
        self._has_neon_mad = hasattr(lib, "v4l2_cam_motion_mad")
        if self._has_neon_mad:
            lib.v4l2_cam_motion_mad.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            lib.v4l2_cam_motion_mad.restype = ctypes.c_float
        lib.v4l2_cam_close.argtypes = [ctypes.c_void_p]

        self._lib = lib
        vdev = video_dev if video_dev.startswith("/dev/") else DEFAULT_VIDEO_DEV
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
        return sum(abs(x - y) for x, y in zip(a[::4], b[::4])) / max(1, (n + 3) // 4)

    def close(self) -> None:
        if self._cam:
            self._lib.v4l2_cam_close(self._cam)
            self._cam = None


class VP6SpatialDepthRunner:
    """Optional Core 1 runner for VP6SpatialDepthNet INT8 multi-task presence + zone + depth."""

    def __init__(self, apu, model_json_path: str, core: int = 1) -> None:
        mp = Path(model_json_path)
        model = json.loads(mp.read_text(encoding="utf-8"))
        weights_bytes = mp.with_name("vp6_multitask_weights.bin").read_bytes()
        self.apu = apu
        self.core = core
        self.out_slot = int(model["out_slot"])
        self.out_scale = float(model["out_scale"])
        self.out_zp = int(model["out_zp"])
        max_act_bytes = max(64, int(model["max_act_bytes"]))
        self.graph_flags = APU_GRAPH_FLAG_TCM_PINGPONG if max_act_bytes <= 65536 else 0
        steps_meta = model["steps"]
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

    def infer_gray96(self, gray96: bytes) -> dict[str, object]:
        self.act0_bo.write(bytes((b - 128) & 0xFF for b in gray96))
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

    def close(self) -> None:
        for bo in (self.steps_bo, self.weights_bo, self.act0_bo, self.act1_bo):
            bo.close()


class DisplayStandbyBridge:
    """Interfaces with ha-shell's org.gnome.ScreenSaver session D-Bus object."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.woke_by_proximity = False
        self._iface = None
        self._cached_active: Optional[bool] = None
        self._cached_active_ts: float = 0.0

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

    def wake_from_standby(self) -> bool:
        if not self.enabled:
            return False
        now = time.monotonic()
        if self.woke_by_proximity and self._cached_active is False and (now - self._cached_active_ts) < 12.0:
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

    def enter_standby_if_woke(self) -> bool:
        if not self.woke_by_proximity:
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
    display = DisplayStandbyBridge(enabled=not args.no_display_control)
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
    prob_hist: deque[float] = deque(maxlen=3)
    burst_mode = False
    last_spatial: Optional[dict[str, object]] = None
    last_res: Optional[dict[str, object]] = None
    last_npu_ts = 0.0
    isp_mode = (
        ("rggb_awb+gamma+lsc" if not args.no_gamma_lsc else "linear")
        + ("+clahe" if not args.no_clahe else "")
    )
    rot_deg = read_accel_rotation() if args.rotate == "auto" else int(args.rotate)

    LOG.info(
        "Started VP6 Core %d persistent V4L2 proximity daemon (%s, isp=%s, rot=%d (%s), mains=%dHz, spatial=%s)",
        args.core, args.video_dev, isp_mode, rot_deg, args.rotate, args.mains_hz, bool(args.spatial_model),
    )

    try:
        while not stop_requested:
            loop_t0 = time.monotonic()
            mqtt.maybe_keepalive()
            if args.rotate == "auto":
                rot_deg = read_accel_rotation()

            if det is None:
                try:
                    det = VP6PersonDetector(model_path=args.model, core=args.core)
                    if args.spatial_model and Path(args.spatial_model).exists():
                        spatial = VP6SpatialDepthRunner(det.apu, args.spatial_model, core=args.core)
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
                        gamma_lsc=not args.no_gamma_lsc,
                        clahe=not args.no_clahe,
                        black_level=12,
                    )
                    lux = read_als_lux(als_path)
                    vblank, exposure, gain = seed_exposure_from_lux(lux, mains_hz=args.mains_hz)
                    cam.set_vblank(vblank)
                    cam.set_exposure(exposure, gain)
                    settle_frames = 2
                    prev_gray96 = None
                    LOG.info(
                        "Opened persistent V4L2 stream (lux=%s, vb=%d, exp=%d, gain=%d, isp=%s)",
                        lux, vblank, exposure, gain, isp_mode,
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

            als_lux = read_als_lux(als_path)
            if als_lux is not None:
                cam.set_als_lux(als_lux)
            lo_target, hi_target = (60.0, 180.0) if (burst_mode or near_streak == 1 or far_streak == 1) else (75.0, 155.0)
            new_vb, new_exp, new_gain = vblank, exposure, gain

            # Exposure-first percentile AE with tight dynamic VBLANK + 50/60 Hz anti-banding
            if p50_luma < lo_target and p98_luma < 245.0:
                if exposure < 4167:
                    cand_exp = quantize_exposure(
                        max(exposure + 417, int(round(exposure * 1.35))), 6667, args.mains_hz
                    )
                    cand_vb = fit_vblank_for_exposure(cand_exp)
                    if cand_vb > new_vb or (new_vb - cand_vb) >= 256:
                        new_vb = cand_vb
                    max_allowed = min(7196, 1200 + new_vb - 4)
                    new_exp = min(max_allowed, cand_exp)
                elif exposure < 6667 or gain < 248:
                    cand_exp = quantize_exposure(
                        max(exposure + 417, int(round(exposure * 1.25))), 6667, args.mains_hz
                    )
                    new_vb = max(new_vb, fit_vblank_for_exposure(cand_exp))
                    max_allowed = min(7196, 1200 + new_vb - 4)
                    new_exp = min(max_allowed, cand_exp)
                    new_gain = min(248, max(gain + 16, int(round(gain * 1.25))))
            elif p50_luma > hi_target or p98_luma >= 248.0:
                if gain > 32:
                    min_g = 32 if p50_luma < 220.0 else 16
                    new_gain = max(min_g, int(round(gain * 0.72)))
                elif exposure > 4 or gain > 16:
                    max_allowed = min(7196, 1200 + new_vb - 4)
                    new_exp = quantize_exposure(int(round(exposure * 0.72)), max_allowed, args.mains_hz)
                    if new_exp == exposure and exposure > 4:
                        new_exp = max(4, exposure - 104)
                    if new_exp <= 417 and gain > 16:
                        new_gain = max(16, int(round(gain * 0.75)))
                    cand_vb = fit_vblank_for_exposure(new_exp)
                    if (new_vb - cand_vb) >= 256:
                        new_vb = cand_vb

            if new_vb != vblank or new_exp != exposure or new_gain != gain:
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
                            "depth_m": last_pub_attrs.get("depth_m") if last_pub_attrs else None,
                            "rotate_deg": rot_deg,
                            "is_10bit": is_10bit,
                            "isp_mode": last_pub_attrs["isp_mode"] if last_pub_attrs else isp_mode,
                            "updated_ts": round(time.time(), 3),
                        }
                    )
                if (now - last_pub_ts) >= 5.0 and last_pub_attrs is not None:
                    last_pub_ts = now
                    pub_attrs = dict(last_pub_attrs)
                    pub_attrs["motion_mad"] = round(motion_mad, 2)
                    pub_attrs["p50_luma"] = round(p50_luma, 1)
                    pub_attrs["capture_ms"] = round(cap_ms, 2)
                    mqtt.publish("kukui/vp6_npu/proximity/presence", pres_str, retain=True)
                    mqtt.publish("kukui/vp6_npu/proximity/state", stable_state, retain=True)
                    mqtt.publish("kukui/vp6_npu/proximity/attrs", pub_attrs, retain=True)
                poll_interval = 0.50 if is_dark else args.motion_poll_interval
                elapsed = time.monotonic() - loop_t0
                sleep_for = max(0.0, poll_interval - elapsed)
                if sleep_for > 0.005:
                    _sleep_interruptible(sleep_for)
                continue

            try:
                res = det.infer_gray96(gray96)
                last_res = res
                last_npu_ts = now
                if spatial is not None:
                    last_spatial = spatial.infer_gray96(gray96)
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
            not_person_prob = float(res["not_person_prob"])
            prob_hist.append(person_prob)
            sorted_p = sorted(prob_hist)
            med_prob = sorted_p[len(sorted_p) // 2]
            fast_wake = (
                not is_dark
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
                    if (near_streak == 0 and far_streak == 0 and person_prob >= args.near_threshold)
                    else med_prob
                )
            )

            if is_dark:
                label = "empty"
            elif smooth_prob >= args.near_threshold:
                label = "near"
            elif smooth_prob >= args.far_threshold:
                label = "far"
            else:
                label = "empty"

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

            if near_streak >= 2:
                stable_state = "near"
                display.wake_from_standby()
            elif far_streak >= 2:
                stable_state = "far"
                display.refresh_standby_cache(max_age_s=5.0)
            elif empty_since is not None and (now - empty_since) >= 2.0:
                stable_state = "empty"
                display.refresh_standby_cache(max_age_s=5.0)

            if empty_since is not None and (now - empty_since) >= args.standby_hold_s:
                display.enter_standby_if_woke()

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
                "raw_person_prob": round(person_prob, 3),
                "not_person_prob": round(not_person_prob, 3),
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
                attrs["depth_m"] = round(float(last_spatial["depth_m"]), 2)
                attrs["spatial_zone"] = last_spatial["zone"]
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
                        "depth_m": attrs.get("depth_m"),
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
    p.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    p.add_argument("--spatial-model", default="")
    p.add_argument("--core", type=int, default=1)
    p.add_argument("--far-threshold", type=float, default=0.52)
    p.add_argument("--near-threshold", type=float, default=0.78)
    p.add_argument("--active-interval", type=float, default=1.0)
    p.add_argument("--idle-interval", type=float, default=1.5)
    p.add_argument("--motion-poll-interval", type=float, default=0.25)
    p.add_argument("--idle-heartbeat-interval", type=float, default=3.0)
    p.add_argument("--motion-gate", type=float, default=3.0)
    p.add_argument("--fast-wake-threshold", type=float, default=0.92)
    p.add_argument("--fast-wake-motion", type=float, default=4.5)
    p.add_argument("--dark-luma", type=float, default=6.0)
    p.add_argument("--standby-hold-s", type=float, default=20.0)
    p.add_argument("--occupancy-hold-s", type=float, default=60.0)
    p.add_argument("--mains-hz", type=int, choices=[50, 60], default=50)
    p.add_argument("--rotate", choices=["0", "90", "180", "270", "auto"], default="0")
    p.add_argument("--motion-threshold", type=float, default=7.5)
    p.add_argument("--no-clahe", action="store_true")
    p.add_argument("--no-gamma-lsc", action="store_true")
    p.add_argument("--no-display-control", action="store_true")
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
    run_daemon(args)


if __name__ == "__main__":
    main()
