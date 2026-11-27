#!/usr/bin/env python3
"""VP6 Core 1 Front-Camera Proximity TinyCNN Daemon for ha-shell & RoomMind.

Captures low-resolution 64x48 RGB888 frames from the front ov02a10 camera,
builds a 32x32x3 [luma_norm, bg_diff, frame_diff] tensor, executes a 3-layer
quantized INT8 CNN + FP32 Softmax on MT8183 VP6 Core 1, drives Apple HomeView
Far/Interactive StandBy via org.gnome.ScreenSaver D-Bus, and publishes HA MQTT
Discovery presence/proximity entities for RoomMind.
"""
from __future__ import annotations

import argparse
import array
import glob
import logging
import os
from pathlib import Path
import signal
import subprocess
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

from mtk_apu import (
    APU_GEMM_FLAG_OUT_I32,
    APU_GEMM_FLAG_RELU,
    APU_VEC_SOFTMAX,
    ApuConv2dI8Args,
    MTKAPU,
)

LOG = logging.getLogger("vp6-proximity")

DEFAULT_CAMERA = "/base/soc/i2c@11008000/sensor-sub@3d"
CLASSES = ("empty", "far", "near")
AVAIL_TOPIC = "kukui/vp6_npu/proximity/availability"


def _build_proximity_weights() -> dict[str, object]:
    """Construct calibrated quantized INT8 TinyCNN + MLP weights for 32x32x3 input."""
    # Conv1: 8 filters of 3x3x3 -> [oc, ky, kx, ic]
    c1_w = [0] * (8 * 3 * 3 * 3)
    c1_b = [0] * 8

    def set_tap(oc: int, ky: int, kx: int, ic: int, val: int) -> None:
        c1_w[((oc * 3 + ky) * 3 + kx) * 3 + ic] = val

    for ky in range(3):
        for kx in range(3):
            set_tap(0, ky, kx, 1, 2)   # +bg_diff box
            set_tap(1, ky, kx, 1, -2)  # -bg_diff box
            set_tap(2, ky, kx, 2, 2)   # +frame_diff box
            set_tap(3, ky, kx, 2, -2)  # -frame_diff box
            hx = -2 if kx == 0 else (2 if kx == 2 else 0)
            vy = -2 if ky == 0 else (2 if ky == 2 else 0)
            set_tap(4, ky, kx, 0, hx)  # horizontal gradient on luma
            set_tap(5, ky, kx, 0, vy)  # vertical gradient on luma
            set_tap(6, ky, kx, 1, 2)
            set_tap(6, ky, kx, 0, hx)  # +fg & horz edge
            set_tap(7, ky, kx, 1, -2)
            set_tap(7, ky, kx, 0, vy)  # -fg & vert edge

    c1_b = [-48, -48, -40, -40, -36, -36, -64, -64]
    c1_cfg = ApuConv2dI8Args(
        in_h=32, in_w=32, in_c=3,
        out_h=16, out_w=16, out_c=8,
        kh=3, kw=3, stride_h=2, stride_w=2, pad_top=1, pad_left=1,
        zp_in=0, zp_filt=0, zp_out=0,
        mult=0x40000000, shift=3,  # / 16
        flags=APU_GEMM_FLAG_RELU, has_bias=1,
    )

    # Conv2: 16 filters of 3x3x8 -> [oc, ky, kx, ic]
    c2_w = [0] * (16 * 3 * 3 * 8)
    c2_b = [0] * 16

    def set_c2(oc: int, ky: int, kx: int, ic: int, val: int) -> None:
        c2_w[((oc * 3 + ky) * 3 + kx) * 8 + ic] = val

    fg_biases = [-60, -140, -240, -360]
    mo_biases = [-56, -120, -200, -300]
    ed_biases = [-48, -110, -180, -260]
    jt_biases = [-72, -140, -220, -320]

    for g in range(4):
        for ky in range(3):
            for kx in range(3):
                # 0..3: foreground density
                set_c2(g, ky, kx, 0, 2)
                set_c2(g, ky, kx, 1, 2)
                # 4..7: motion density
                set_c2(4 + g, ky, kx, 2, 2)
                set_c2(4 + g, ky, kx, 3, 2)
                # 8..11: edge/texture density
                set_c2(8 + g, ky, kx, 4, 2)
                set_c2(8 + g, ky, kx, 5, 2)
                # 12..15: joint fg + edge co-occurrence
                set_c2(12 + g, ky, kx, 0, 1)
                set_c2(12 + g, ky, kx, 1, 1)
                set_c2(12 + g, ky, kx, 6, 2)
                set_c2(12 + g, ky, kx, 7, 2)
        c2_b[g] = fg_biases[g]
        c2_b[4 + g] = mo_biases[g]
        c2_b[8 + g] = ed_biases[g]
        c2_b[12 + g] = jt_biases[g]

    c2_cfg = ApuConv2dI8Args(
        in_h=16, in_w=16, in_c=8,
        out_h=8, out_w=8, out_c=16,
        kh=3, kw=3, stride_h=2, stride_w=2, pad_top=1, pad_left=1,
        zp_in=0, zp_filt=0, zp_out=0,
        mult=0x40000000, shift=2,  # / 8 -> fuller dynamic range for spatial pooling
        flags=APU_GEMM_FLAG_RELU, has_bias=1,
    )

    # FC1: [32 x 16] W3, [16] B3 -> ReLU (shift=3 -> /16)
    # Features [0..15] = global avg of c2[0..15]; [16..31] = center 4x4 avg of c2[0..15]
    fc1_w = [0] * (32 * 16)
    fc1_b = [0] * 16

    # Units 0..3: EMPTY indicators (high when FG & motion are near zero)
    for u in range(4):
        for ch in (0, 1, 4, 5, 12, 13):
            fc1_w[ch * 16 + u] = -20
            fc1_w[(16 + ch) * 16 + u] = -18
        fc1_b[u] = 280

    # Units 4..7: FAR presence indicators (moderate global FG/motion/joint, suppressed by saturated center)
    for u in range(4, 8):
        for ch in (0, 1, 4, 5, 12, 13):
            fc1_w[ch * 16 + u] = 24
        for ch in (18, 19, 30, 31):
            fc1_w[ch * 16 + u] = -44
        fc1_b[u] = -80

    # Units 8..13: NEAR presence indicators (require strong saturated CENTER FG + joint FG*edge)
    for u in range(8, 14):
        for ch in (18, 19, 28, 29, 30, 31):
            fc1_w[ch * 16 + u] = 26
        fc1_b[u] = -400

    # Units 14..15: textureless global-lighting drift suppressor
    for u in (14, 15):
        fc1_w[0 * 16 + u] = 12
        for ch in (8, 9, 12, 13, 24, 28):
            fc1_w[ch * 16 + u] = -20
        fc1_b[u] = -40

    # FC2: [16 x 3] -> [empty, far, near] logits
    fc2_w = [0] * (16 * 3)
    fc2_b = [180, -80, -240]
    for u in range(4):
        fc2_w[u * 3 + 0] = 24
        fc2_w[u * 3 + 1] = -14
        fc2_w[u * 3 + 2] = -24
    for u in range(4, 8):
        fc2_w[u * 3 + 0] = -18
        fc2_w[u * 3 + 1] = 24
        fc2_w[u * 3 + 2] = -14
    for u in range(8, 14):
        fc2_w[u * 3 + 0] = -24
        fc2_w[u * 3 + 1] = -16
        fc2_w[u * 3 + 2] = 26
    for u in (14, 15):
        fc2_w[u * 3 + 0] = 18
        fc2_w[u * 3 + 2] = -18

    return {
        "c1_cfg": c1_cfg,
        "c1_w": array.array("b", c1_w),
        "c1_b": array.array("i", c1_b),
        "c2_cfg": c2_cfg,
        "c2_w": array.array("b", c2_w),
        "c2_b": array.array("i", c2_b),
        "fc1_w": array.array("b", fc1_w),
        "fc1_b": array.array("i", fc1_b),
        "fc2_w": array.array("b", fc2_w),
        "fc2_b": array.array("i", fc2_b),
    }


class VP6ProximityCNN:
    """3-layer Quantized INT8 TinyCNN + FP32 Softmax running on VP6 Core 1."""

    def __init__(self, core: int = 1) -> None:
        self.core = core
        self.apu = MTKAPU()
        if not self.apu.is_online(core):
            self.apu.close()
            raise RuntimeError(f"VP6 core {core} is offline")
        self.w = _build_proximity_weights()
        self.bg_luma: Optional[list[float]] = None
        self.prev_luma: Optional[list[float]] = None

    def close(self) -> None:
        self.apu.close()

    @staticmethod
    def rgb64x48_to_luma32x32(raw: bytes, rotate_180: bool = True) -> list[float]:
        """Downsample 64x48 RGB888 to 32x32 grayscale [0..255]."""
        expected = 64 * 48 * 3
        if len(raw) < expected:
            raise ValueError(f"Expected {expected} bytes RGB888, got {len(raw)}")
        luma = [0.0] * 1024
        for y in range(32):
            sy = min(47, (y * 3) // 2)
            ry = (47 - sy) if rotate_180 else sy
            row_off = ry * 64 * 3
            dst_off = y * 32
            for x in range(32):
                sx = x * 2
                rx = (63 - sx) if rotate_180 else sx
                idx = row_off + rx * 3
                r = raw[idx]
                g = raw[idx + 1]
                b = raw[idx + 2]
                luma[dst_off + x] = 0.299 * r + 0.587 * g + 0.114 * b
        return luma

    def build_tensor(self, luma: list[float]) -> tuple[array.array, dict[str, float]]:
        mean_luma = sum(luma) / 1024.0
        if self.bg_luma is None:
            self.bg_luma = list(luma)
        if self.prev_luma is None:
            self.prev_luma = list(luma)

        bg_mean = sum(self.bg_luma) / 1024.0
        prev_mean = sum(self.prev_luma) / 1024.0

        tensor = array.array("b", [0]) * (32 * 32 * 3)
        fg_sum = 0.0
        center_fg_sum = 0.0
        motion_sum = 0.0

        for y in range(32):
            in_center = 8 <= y < 24
            for x in range(32):
                i = y * 32 + x
                val_zm = luma[i] - mean_luma
                bg_zm = self.bg_luma[i] - bg_mean
                prev_zm = self.prev_luma[i] - prev_mean

                d_norm = max(-127, min(127, int(round(val_zm * 0.5))))
                bg_d = val_zm - bg_zm
                mo_d = val_zm - prev_zm
                d_bg = max(-127, min(127, int(round(bg_d * 0.5))))
                d_mo = max(-127, min(127, int(round(mo_d * 0.5))))

                t = i * 3
                tensor[t + 0] = d_norm
                tensor[t + 1] = d_bg
                tensor[t + 2] = d_mo

                abg = abs(bg_d)
                fg_sum += abg
                motion_sum += abs(mo_d)
                if in_center and 8 <= x < 24:
                    center_fg_sum += abg

        self.prev_luma = list(luma)
        stats = {
            "mean_luma": mean_luma,
            "fg_energy": fg_sum / 1024.0,
            "center_fg": center_fg_sum / 256.0,
            "motion": motion_sum / 1024.0,
        }
        return tensor, stats

    def infer_tensor(self, tensor: array.array) -> dict[str, object]:
        t0 = time.monotonic()
        c1_out, cyc1 = self.apu.conv2d_i8(
            tensor, self.w["c1_w"], self.w["c1_cfg"], self.w["c1_b"], core=self.core
        )
        c2_out, cyc2 = self.apu.conv2d_i8(
            c1_out, self.w["c2_w"], self.w["c2_cfg"], self.w["c2_b"], core=self.core
        )

        # Global 8x8 avg pool + center 4x4 avg pool -> 32 INT8 features
        g_sums = [0] * 16
        c_sums = [0] * 16
        for y in range(8):
            in_ctr = 2 <= y <= 5
            for x in range(8):
                base = (y * 8 + x) * 16
                ctr = in_ctr and (2 <= x <= 5)
                for ch in range(16):
                    v = c2_out[base + ch]
                    g_sums[ch] += v
                    if ctr:
                        c_sums[ch] += v
        pooled = array.array("b", [0]) * 32
        for ch in range(16):
            pooled[ch] = max(-128, min(127, g_sums[ch] // 64))
            pooled[16 + ch] = max(-128, min(127, c_sums[ch] // 16))

        fc1_out, cyc3 = self.apu.gemm_i8(
            pooled, self.w["fc1_w"], 1, 16, 32, bias=self.w["fc1_b"],
            mult=0x40000000, shift=3, flags=APU_GEMM_FLAG_RELU, core=self.core
        )
        logits_i32, cyc4 = self.apu.gemm_i8(
            fc1_out, self.w["fc2_w"], 1, 3, 16, bias=self.w["fc2_b"],
            flags=APU_GEMM_FLAG_OUT_I32, core=self.core
        )
        logits_f32 = array.array("f", (max(-6.0, min(6.0, x / 1024.0)) for x in logits_i32))
        probs, cyc5 = self.apu.vec_op_f32(APU_VEC_SOFTMAX, logits_f32, core=self.core)
        vp6_ms = (time.monotonic() - t0) * 1000.0

        p_list = [float(probs[0]), float(probs[1]), float(probs[2])]
        best_idx = 0
        if p_list[1] > p_list[best_idx]:
            best_idx = 1
        if p_list[2] > p_list[best_idx]:
            best_idx = 2

        return {
            "label": CLASSES[best_idx],
            "probs": p_list,
            "cycles": cyc1 + cyc2 + cyc3 + cyc4 + cyc5,
            "vp6_ms": vp6_ms,
        }

    def update_background(self, luma: list[float], label: str, motion: float) -> None:
        assert self.bg_luma is not None
        if label == "empty":
            alpha = 0.06
        elif motion < 2.5:
            # Very slow adaptation only if a slight room lighting shift persisted
            alpha = 0.001
        else:
            return
        for i in range(1024):
            self.bg_luma[i] += alpha * (luma[i] - self.bg_luma[i])


def capture_ov02a10_64x48(camera_id: str, prefix: str = "/dev/shm/vp6_prox") -> Optional[bytes]:
    pattern = f"{prefix}*.raw"
    for old in glob.glob(pattern):
        try:
            os.unlink(old)
        except OSError:
            pass

    cmd = [
        "cam",
        "-c",
        camera_id,
        "-s",
        "width=64,height=48,pixelformat=RGB888",
        "--capture=1",
        f"-F{prefix}#.raw",
    ]
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=5.0,
            check=False,
        )
        if res.returncode != 0:
            LOG.debug("cam exited %d: %s", res.returncode, res.stderr.decode("utf-8", "ignore").strip())
            return None
        files = sorted(glob.glob(pattern))
        if not files:
            return None
        return Path(files[-1]).read_bytes()
    except (subprocess.SubprocessError, OSError) as exc:
        LOG.debug("cam error: %s", exc)
        return None
    finally:
        for old in glob.glob(pattern):
            try:
                os.unlink(old)
            except OSError:
                pass


class DisplayStandbyBridge:
    """Interfaces with ha-shell's org.gnome.ScreenSaver session D-Bus object."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.woke_by_proximity = False

    def _gdbus(self, *args: str) -> Optional[str]:
        if not self.enabled:
            return None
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
        out = self._gdbus(
            "call", "--session",
            "--dest", "org.gnome.ScreenSaver",
            "--object-path", "/org/gnome/ScreenSaver",
            "--method", "org.gnome.ScreenSaver.GetActive",
        )
        if out is None:
            return None
        if "true" in out.lower():
            return True
        if "false" in out.lower():
            return False
        return None

    def wake_from_standby(self) -> bool:
        active = self.is_standby_active()
        if active is True:
            self._gdbus(
                "call", "--session",
                "--dest", "org.gnome.ScreenSaver",
                "--object-path", "/org/gnome/ScreenSaver",
                "--method", "org.gnome.ScreenSaver.SetActive",
                "false",
            )
            self.woke_by_proximity = True
            LOG.info("Woke ha-shell from Far StandBy (proximity=near)")
            return True
        return False

    def enter_standby_if_woke(self) -> bool:
        if not self.woke_by_proximity:
            return False
        active = self.is_standby_active()
        if active is False:
            self._gdbus(
                "call", "--session",
                "--dest", "org.gnome.ScreenSaver",
                "--object-path", "/org/gnome/ScreenSaver",
                "--method", "org.gnome.ScreenSaver.SetActive",
                "true",
            )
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

    cnn: Optional[VP6ProximityCNN] = None
    vp6_was_lost = False
    last_vp6_err_log = 0.0
    cam_fail_streak = 0

    LOG.info(
        "Started VP6 Core %d proximity daemon on %s (display_control=%s)",
        args.core, args.camera, not args.no_display_control,
    )

    try:
        while not stop_requested:
            loop_t0 = time.monotonic()
            mqtt.maybe_keepalive()

            if cnn is None:
                try:
                    cnn = VP6ProximityCNN(core=args.core)
                    if vp6_was_lost:
                        LOG.info("Recovered VP6 Core %d proximity CNN", args.core)
                    else:
                        LOG.info("VP6 Core %d proximity CNN ready", args.core)
                    vp6_was_lost = False
                except (OSError, RuntimeError) as exc:
                    vp6_was_lost = True
                    now_err = time.monotonic()
                    if (now_err - last_vp6_err_log) >= 30.0:
                        last_vp6_err_log = now_err
                        LOG.warning("VP6 Core %d unavailable (%s); retrying in 3s", args.core, exc)
                    _sleep_interruptible(3.0)
                    continue

            raw = capture_ov02a10_64x48(args.camera)
            if raw is None:
                cam_fail_streak += 1
                if cam_fail_streak == 5 or (cam_fail_streak > 5 and cam_fail_streak % 20 == 0):
                    LOG.warning("Camera capture failed (%d consecutive attempts)", cam_fail_streak)
                _sleep_interruptible(3.0)
                continue
            if cam_fail_streak >= 5:
                LOG.info("Camera capture recovered after %d failures", cam_fail_streak)
            cam_fail_streak = 0

            luma = cnn.rgb64x48_to_luma32x32(raw, rotate_180=True)
            tensor, stats = cnn.build_tensor(luma)
            try:
                res = cnn.infer_tensor(tensor)
            except (OSError, RuntimeError) as exc:
                LOG.warning("VP6 Core %d inference error (%s); releasing handle for recovery", args.core, exc)
                cnn.close()
                cnn = None
                vp6_was_lost = True
                last_vp6_err_log = time.monotonic()
                _sleep_interruptible(2.0)
                continue

            label = str(res["label"])
            probs = res["probs"]
            mean_luma = stats["mean_luma"]
            if mean_luma < args.dark_luma:
                label = "empty"
                probs = [1.0, 0.0, 0.0]

            cnn.update_background(luma, label, stats["motion"])

            now = time.monotonic()
            if label == "near":
                near_streak += 1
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
            elif empty_since is not None and (now - empty_since) >= 2.0:
                stable_state = "empty"

            if empty_since is not None and (now - empty_since) >= args.standby_hold_s:
                display.enter_standby_if_woke()

            if last_present_ts > 0.0 and (now - last_present_ts) <= args.occupancy_hold_s:
                presence_on = True
            else:
                presence_on = False

            # Adaptive cadence: 2 FPS when active, 1 FPS steady empty, 0.5 FPS dark
            if mean_luma < args.dark_luma:
                interval = 2.0
            elif stable_state == "empty" and empty_since is not None and (now - empty_since) > 30.0:
                interval = args.idle_interval
            else:
                interval = args.active_interval

            fps = round(1.0 / interval, 2)
            pres_str = "ON" if presence_on else "OFF"
            attrs: dict[str, object] = {
                "empty_prob": round(probs[0], 3),
                "far_prob": round(probs[1], 3),
                "near_prob": round(probs[2], 3),
                "mean_luma": round(mean_luma, 1),
                "fg_energy": round(stats["fg_energy"], 2),
                "center_fg": round(stats["center_fg"], 2),
                "motion": round(stats["motion"], 2),
                "vp6_cycles": res["cycles"],
                "vp6_ms": round(float(res["vp6_ms"]), 2),
                "fps": fps,
            }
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
            sleep_for = max(0.05, interval - elapsed)
            _sleep_interruptible(sleep_for)
    except KeyboardInterrupt:
        pass
    finally:
        LOG.info("Shutting down VP6 proximity daemon cleanly")
        if cnn is not None:
            cnn.close()
        mqtt.disconnect(publish_will=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MT8183 VP6 Core 1 2-FPS Proximity Daemon")
    p.add_argument("--camera", default=DEFAULT_CAMERA)
    p.add_argument("--core", type=int, default=1)
    p.add_argument("--active-interval", type=float, default=0.5, help="Seconds between active frames (2 FPS)")
    p.add_argument("--idle-interval", type=float, default=1.0, help="Seconds between empty-room frames (1 FPS)")
    p.add_argument("--dark-luma", type=float, default=6.0)
    p.add_argument("--standby-hold-s", type=float, default=20.0)
    p.add_argument("--occupancy-hold-s", type=float, default=60.0)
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
