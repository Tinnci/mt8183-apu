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
import ctypes
import glob
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Optional

try:
    import dbus  # type: ignore[import-not-found]
except ImportError:
    dbus = None

from mqtt_lite import MQTTLiteClient, publish_ha_discovery
from vp6_tflite_runner import DEFAULT_MODEL_PATH, VP6PersonDetector

LOG = logging.getLogger("vp6-proximity")

DEFAULT_VIDEO_DEV = "/dev/video1"
AVAIL_TOPIC = "kukui/vp6_npu/proximity/availability"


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


def seed_exposure_from_lux(lux: Optional[float]) -> tuple[int, int]:
    """Return initial ov02a10 (exposure [4..1386], analogue_gain [16..248]) for lux."""
    if lux is None:
        return 650, 64
    if lux < 3.0:
        return 1350, 224
    if lux < 15.0:
        return 1150, 160
    if lux < 50.0:
        return 850, 96
    if lux < 150.0:
        return 620, 64
    if lux < 400.0:
        return 420, 40
    return 260, 24


class V4L2Cam:
    """Persistent zero-subprocess V4L2 MPLANE capture wrapper around libv4l2_cam.so."""

    def __init__(self, video_dev: str = DEFAULT_VIDEO_DEV, subdev_path: str = "") -> None:
        lib = ctypes.CDLL(str(_find_v4l2_cam_lib()))
        lib.v4l2_cam_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.v4l2_cam_open.restype = ctypes.c_void_p
        lib.v4l2_cam_set_exposure.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.v4l2_cam_set_exposure.restype = ctypes.c_int
        lib.v4l2_cam_grab_gray.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.v4l2_cam_grab_gray.restype = ctypes.c_int
        lib.v4l2_cam_close.argtypes = [ctypes.c_void_p]

        self._lib = lib
        vdev = video_dev if video_dev.startswith("/dev/") else DEFAULT_VIDEO_DEV
        self._cam = lib.v4l2_cam_open(vdev.encode("utf-8"), subdev_path.encode("utf-8"))
        if not self._cam:
            raise RuntimeError(f"Failed to open persistent V4L2 camera ({vdev})")
        self._buf = (ctypes.c_uint8 * (96 * 96))()
        self._mean_luma = ctypes.c_float(0.0)

    def set_exposure(self, exposure: int, gain: int) -> None:
        if self._cam:
            self._lib.v4l2_cam_set_exposure(self._cam, int(exposure), int(gain))

    def grab_gray96(self, rotate_180: bool = True, wait_fresh: bool = False) -> tuple[bytes, float]:
        rc = self._lib.v4l2_cam_grab_gray(
            self._cam,
            self._buf,
            96,
            96,
            1 if rotate_180 else 0,
            1 if wait_fresh else 0,
            ctypes.byref(self._mean_luma),
        )
        if rc < 0:
            raise OSError(-rc, f"v4l2_cam_grab_gray failed ({rc})")
        return bytes(self._buf), float(self._mean_luma.value)

    def close(self) -> None:
        if self._cam:
            self._lib.v4l2_cam_close(self._cam)
            self._cam = None


class DisplayStandbyBridge:
    """Interfaces with ha-shell's org.gnome.ScreenSaver session D-Bus object."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.woke_by_proximity = False
        self._iface = None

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
                return bool(self._get_dbus_iface().GetActive())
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
            return True
        if "false" in out.lower():
            return False
        return None

    def _set_active(self, active: bool) -> bool:
        if dbus is not None:
            try:
                self._get_dbus_iface().SetActive(bool(active))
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
        if self.is_standby_active() is True and self._set_active(False):
            self.woke_by_proximity = True
            LOG.info("Woke ha-shell from Far StandBy (proximity=near)")
            return True
        return False

    def enter_standby_if_woke(self) -> bool:
        if not self.woke_by_proximity:
            return False
        if self.is_standby_active() is False:
            if self._set_active(True):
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
    als_path = _find_als_path()

    det: Optional[VP6PersonDetector] = None
    cam: Optional[V4L2Cam] = None
    vp6_was_lost = False
    last_vp6_err_log = 0.0
    cam_fail_streak = 0
    exposure = 650
    gain = 64
    settle_frames = 2

    LOG.info(
        "Started VP6 Core %d persistent V4L2 MobileNetV1 proximity daemon (%s, display=%s, als=%s)",
        args.core, args.video_dev, not args.no_display_control, als_path is not None,
    )

    try:
        while not stop_requested:
            loop_t0 = time.monotonic()
            mqtt.maybe_keepalive()

            if det is None:
                try:
                    det = VP6PersonDetector(model_path=args.model, core=args.core)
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
                    lux = read_als_lux(als_path)
                    exposure, gain = seed_exposure_from_lux(lux)
                    cam.set_exposure(exposure, gain)
                    settle_frames = 2
                    LOG.info("Opened persistent V4L2 stream (lux=%s, exp=%d, gain=%d)", lux, exposure, gain)
                except (OSError, RuntimeError) as exc:
                    cam_fail_streak += 1
                    if cam_fail_streak == 1 or cam_fail_streak % 20 == 0:
                        LOG.warning("V4L2 camera open failed (%s); retrying in 3s", exc)
                    _sleep_interruptible(3.0)
                    continue

            t_cap0 = time.monotonic()
            try:
                gray96, mean_luma = cam.grab_gray96(rotate_180=True, wait_fresh=(settle_frames > 0))
                if settle_frames > 0:
                    settle_frames -= 1
                    # Skip stale pre-exposure startup frames before running NPU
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

            als_lux = read_als_lux(als_path)
            # Deadband P-controller keeps mean_luma near 115 without blowout
            if mean_luma < 75.0 and (exposure < 1386 or gain < 248):
                new_exp = min(1386, max(4, int(round(exposure * 1.25))))
                new_gain = min(248, int(round(gain * 1.2))) if exposure >= 1300 else gain
                if new_exp != exposure or new_gain != gain:
                    exposure, gain = new_exp, new_gain
                    cam.set_exposure(exposure, gain)
                    settle_frames = 2
            elif mean_luma > 160.0 and (exposure > 20 or gain > 16):
                new_gain = max(16, int(round(gain * 0.8))) if gain > 32 else gain
                new_exp = max(16, int(round(exposure * 0.8))) if new_gain == gain else exposure
                if new_exp != exposure or new_gain != gain:
                    exposure, gain = new_exp, new_gain
                    cam.set_exposure(exposure, gain)
                    settle_frames = 2

            try:
                res = det.infer_gray96(gray96)
            except (OSError, RuntimeError) as exc:
                LOG.warning("VP6 Core %d inference error (%s); releasing handle for recovery", args.core, exc)
                det.close()
                det = None
                vp6_was_lost = True
                last_vp6_err_log = time.monotonic()
                _sleep_interruptible(2.0)
                continue

            person_prob = float(res["person_prob"])
            not_person_prob = float(res["not_person_prob"])

            if mean_luma < args.dark_luma and (als_lux is None or als_lux < 2.0):
                label = "empty"
            elif person_prob >= args.near_threshold:
                label = "near"
            elif person_prob >= args.far_threshold:
                label = "far"
            else:
                label = "empty"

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

            if mean_luma < args.dark_luma and (als_lux is None or als_lux < 2.0):
                interval = 2.5
            elif stable_state == "empty" and empty_since is not None and (now - empty_since) > 30.0:
                interval = args.idle_interval
            else:
                interval = args.active_interval

            fps = round(1.0 / interval, 2)
            pres_str = "ON" if presence_on else "OFF"
            attrs: dict[str, object] = {
                "person_prob": round(person_prob, 3),
                "not_person_prob": round(not_person_prob, 3),
                "mean_luma": round(mean_luma, 1),
                "als_lux": round(als_lux, 1) if als_lux is not None else None,
                "exposure": exposure,
                "gain": gain,
                "capture_ms": round(cap_ms, 2),
                "vp6_cycles": res["cycles"],
                "vp6_ms": round(float(res["vp6_ms"]), 2),
                "fps": fps,
                "model": "mobilenet_v1_0.25_96_int8",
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
        if cam is not None:
            cam.close()
        if det is not None:
            det.close()
        mqtt.disconnect(publish_will=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MT8183 VP6 Core 1 Persistent-V4L2 MobileNetV1 Proximity Daemon")
    p.add_argument("--camera", "--video-dev", dest="video_dev", default=DEFAULT_VIDEO_DEV)
    p.add_argument("--subdev", default="")
    p.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    p.add_argument("--core", type=int, default=1)
    p.add_argument("--far-threshold", type=float, default=0.52)
    p.add_argument("--near-threshold", type=float, default=0.78)
    p.add_argument("--active-interval", type=float, default=1.0)
    p.add_argument("--idle-interval", type=float, default=1.5)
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
