#!/usr/bin/env python3
"""5-Tier Physical-First Display State Arbiter, passive evdev monitor, and async MQTT bridge.

Canonical display states:
  - ACTIVE  : screen unlocked, panel powered ON
  - STANDBY : lock-screen ambient clock/cards visible, panel powered ON
  - OFF     : lock-screen engaged, DSI panel powered OFF

Priority hierarchy (higher tier always preempts lower tier):
  5. PHYSICAL       (touchscreen tap, keyboard, hardware power button)
  4. LOCAL_VOICE    (offline wake word / voice pipeline UI cue)
  3. REMOTE_HA      (Home Assistant UI / REST / MQTT command)
  2. VP6_INFERENCE  (local NPU person/spatial inference -- probabilistic)
  1. IDLE_TIMEOUT   (automated idle/lights-off screen blanking)

All operational state lives in RAM (and optional tmpfs snapshot).
"""
from __future__ import annotations

import asyncio
import contextlib
import glob
import json
import logging
import os
import struct
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Awaitable, Callable, ClassVar, Optional
import uuid

try:
    from structured_log import new_corr_id
except ImportError:  # pragma: no cover - standalone fallback
    def new_corr_id() -> str:
        return uuid.uuid4().hex[:8]

LOG = logging.getLogger("display_arbiter")

VALID_STATES = ("ACTIVE", "STANDBY", "OFF")

# Linux ARM64 struct input_event: (tv_sec: i64, tv_usec: i64, type: u16, code: u16, value: i32)
INPUT_EVENT_FMT = "<qqHHi"
INPUT_EVENT_SIZE = struct.calcsize(INPUT_EVENT_FMT)
EV_KEY = 1
EV_ABS = 3
KEY_POWER = 116
ABS_TOUCH_CODES = frozenset({47, 53, 54, 57})

DEFAULT_AVAIL_TOPIC = "kukui/display/availability"
DEFAULT_CMD_TOPIC = "kukui/display/command"
DEFAULT_STATE_TOPIC = "kukui/display/state"
DEFAULT_LOCKED_TOPIC = "kukui/display/locked"
DEFAULT_SCREEN_ON_TOPIC = "kukui/display/screen_on"
DEFAULT_ARBITER_TOPIC = "kukui/display/arbiter"
DEFAULT_ATTRS_TOPIC = "kukui/display/attrs"


class ControlTier(IntEnum):
    IDLE_TIMEOUT = 1
    VP6_INFERENCE = 2
    REMOTE_HA = 3
    LOCAL_VOICE = 4
    PHYSICAL = 5


SOURCE_MAP: dict[str, ControlTier] = {
    "IDLE_TIMEOUT": ControlTier.IDLE_TIMEOUT,
    "VP6_INFERENCE": ControlTier.VP6_INFERENCE,
    "REMOTE_HA": ControlTier.REMOTE_HA,
    "LOCAL_VOICE": ControlTier.LOCAL_VOICE,
    "PHYSICAL": ControlTier.PHYSICAL,
}


def resolve_tier(source: str | ControlTier) -> ControlTier:
    if isinstance(source, ControlTier):
        return source
    key = str(source).strip().upper()
    if key in SOURCE_MAP:
        return SOURCE_MAP[key]
    raise ValueError(f"Unknown control source: {source!r}")


@dataclass
class ArbiterDecision:
    accepted: bool
    changed: bool
    prev_state: str
    new_state: str
    owner: str
    reason: str
    hold_remaining_s: float


class DisplayArbiter:
    """In-RAM 5-tier physical-first display arbiter with probabilistic VP6 gating."""

    DEFAULT_LEASES_S: ClassVar[dict[ControlTier, float]] = {
        ControlTier.PHYSICAL: 120.0,
        ControlTier.LOCAL_VOICE: 30.0,
        ControlTier.REMOTE_HA: 300.0,
        ControlTier.VP6_INFERENCE: 0.0,
        ControlTier.IDLE_TIMEOUT: 0.0,
    }

    def __init__(
        self,
        initial_state: str = "STANDBY",
        *,
        leases_s: dict[ControlTier, float] | None = None,
        runtime_snapshot_path: Path | None = None,
    ) -> None:
        if initial_state not in VALID_STATES:
            raise ValueError(f"Invalid initial state: {initial_state!r}")
        now = time.monotonic()
        self.state: str = initial_state
        self.owner_tier: ControlTier = ControlTier.IDLE_TIMEOUT
        self.owner_source: str = ControlTier.IDLE_TIMEOUT.name
        self.hold_until: float = 0.0
        self.last_reason: str = "boot_init"
        self.last_transition_ts: float = now
        self.last_physical_ts: float = 0.0
        self.vp6_woke: bool = False
        self.leases_s: dict[ControlTier, float] = dict(self.DEFAULT_LEASES_S)
        if leases_s:
            self.leases_s.update(leases_s)
        self.runtime_snapshot_path = runtime_snapshot_path
        self.last_vp6: dict[str, Any] = {
            "zone": "empty",
            "confidence": 0.0,
            "tta_passes": 0,
            "spatial_zone": None,
            "depth_m": None,
            "ts": 0.0,
        }
        self.last_rejected: Optional[dict[str, Any]] = None
        self.history: deque[dict[str, Any]] = deque(maxlen=32)

    def _record_transition(
        self,
        prev: str,
        new: str,
        tier: ControlTier,
        reason: str,
        corr_id: str,
        now: float,
    ) -> None:
        self.last_transition_ts = now
        self.history.append({
            "prev": prev,
            "new": new,
            "source": tier.name,
            "reason": reason,
            "corr_id": corr_id,
            "ts": round(now, 3),
        })
        LOG.info(
            "display %s -> %s via %s (%s)",
            prev,
            new,
            tier.name,
            reason,
            extra={
                "event": "arbiter_transition",
                "corr_id": corr_id,
                "fields": {
                    "prev": prev,
                    "new": new,
                    "source": tier.name,
                    "tier": int(tier),
                    "reason": reason,
                },
            },
        )

    def _record_reject(
        self,
        source_name: str,
        target: str,
        reason: str,
        now: float,
        corr_id: str = "",
    ) -> ArbiterDecision:
        self.last_rejected = {
            "source": source_name,
            "target": target,
            "reason": reason,
            "corr_id": corr_id or new_corr_id(),
            "ts": round(now, 3),
        }
        LOG.debug(
            "rejected %s -> %s (%s)",
            source_name,
            target,
            reason,
            extra={
                "event": "arbiter_reject",
                "corr_id": self.last_rejected["corr_id"],
                "fields": {"source": source_name, "target": target, "reason": reason},
            },
        )
        return ArbiterDecision(
            accepted=False,
            changed=False,
            prev_state=self.state,
            new_state=self.state,
            owner=self.owner_source,
            reason=reason,
            hold_remaining_s=max(0.0, self.hold_until - now),
        )

    def _record_vp6(self, confidence: float, tta_passes: int, vp6_meta: dict[str, Any] | None, now: float) -> None:
        meta = vp6_meta or {}
        self.last_vp6 = {
            "zone": meta.get("zone", self.last_vp6.get("zone", "empty")),
            "confidence": round(float(confidence), 4),
            "tta_passes": int(tta_passes),
            "spatial_zone": meta.get("spatial_zone"),
            "depth_m": meta.get("depth_m"),
            "ts": round(now, 3),
        }

    def _vp6_confirmed_present(self, now: float, max_age_s: float = 60.0) -> bool:
        ts = float(self.last_vp6.get("ts") or 0.0)
        if ts <= 0.0 or (now - ts) > max_age_s:
            return False
        if self.last_vp6.get("zone") == "empty":
            return False
        conf = float(self.last_vp6.get("confidence") or 0.0)
        tta = int(self.last_vp6.get("tta_passes") or 0)
        return conf >= 0.74 or (tta >= 2 and conf >= 0.68)

    def submit(
        self,
        source: str | ControlTier,
        target_state: str,
        *,
        reason: str = "",
        confidence: float = 1.0,
        tta_passes: int = 1,
        force: bool = False,
        vp6_meta: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> ArbiterDecision:
        t = time.monotonic() if now is None else float(now)
        corr_id = new_corr_id()
        tier = resolve_tier(source)
        target = str(target_state).strip().upper()
        if target not in VALID_STATES:
            raise ValueError(f"Invalid target state: {target_state!r}")

        if tier == ControlTier.VP6_INFERENCE:
            self._record_vp6(confidence, tta_passes, vp6_meta, t)

        # Clear expired lease before evaluating
        active_lease = t < self.hold_until
        if not active_lease:
            self.owner_tier = ControlTier.IDLE_TIMEOUT
            self.owner_source = ControlTier.IDLE_TIMEOUT.name

        # Rule 1: PHYSICAL ALWAYS wins, clearing any lower-tier lease immediately.
        if tier == ControlTier.PHYSICAL:
            prev = self.state
            self.state = target
            self.owner_tier = ControlTier.PHYSICAL
            self.owner_source = ControlTier.PHYSICAL.name
            self.hold_until = t + self.leases_s[ControlTier.PHYSICAL]
            self.last_physical_ts = t
            self.vp6_woke = False
            self.last_reason = reason or "physical_input"
            if prev != self.state:
                self._record_transition(prev, self.state, tier, self.last_reason, corr_id, t)
            return ArbiterDecision(
                accepted=True,
                changed=(prev != self.state),
                prev_state=prev,
                new_state=self.state,
                owner=self.owner_source,
                reason=self.last_reason,
                hold_remaining_s=max(0.0, self.hold_until - t),
            )

        # Rule 2: Active higher-tier lease blocks lower tiers unless forced by REMOTE_HA+.
        if active_lease and tier < self.owner_tier:
            can_force = force and tier >= ControlTier.REMOTE_HA
            if not can_force:
                return self._record_reject(
                    tier.name,
                    target,
                    f"blocked_by_{self.owner_source}_lease({max(0.0, self.hold_until - t):.1f}s)",
                    t,
                    corr_id,
                )

        # Rule 3: Probabilistic VP6 inference constraints
        if tier == ControlTier.VP6_INFERENCE:
            if target == "OFF":
                return self._record_reject(tier.name, target, "vp6_cannot_power_off", t, corr_id)
            if target in ("ACTIVE", "STANDBY"):
                if target == "ACTIVE":
                    ok_conf = confidence >= 0.74 or (tta_passes >= 2 and confidence >= 0.68)
                    if not ok_conf:
                        return self._record_reject(
                            tier.name,
                            target,
                            f"vp6_low_confidence({confidence:.2f},tta={tta_passes})",
                            t,
                            corr_id,
                        )
                elif target == "STANDBY":
                    if self.state == "ACTIVE":
                        if not self.vp6_woke:
                            return self._record_reject(tier.name, target, "vp6_cannot_lock_non_vp6_active", t, corr_id)
                    else:
                        if confidence < 0.72 and tta_passes < 2:
                            return self._record_reject(
                                tier.name,
                                target,
                                f"vp6_low_confidence({confidence:.2f},tta={tta_passes})",
                                t,
                                corr_id,
                            )

        # Rule 6: IDLE_TIMEOUT respects recently confirmed VP6 presence (STANDBY instead of OFF)
        effective_target = target
        effective_reason = reason or tier.name.lower()
        if tier == ControlTier.IDLE_TIMEOUT and effective_target == "OFF":
            if self._vp6_confirmed_present(t, max_age_s=60.0):
                effective_target = "STANDBY"
                effective_reason = f"{effective_reason}_deferred_to_standby_by_vp6"

        prev = self.state
        self.state = effective_target
        self.owner_tier = tier
        self.owner_source = tier.name
        lease = self.leases_s.get(tier, 0.0)
        self.hold_until = (t + lease) if lease > 0.0 else t

        if tier == ControlTier.VP6_INFERENCE:
            if effective_target == "ACTIVE" and prev != "ACTIVE":
                self.vp6_woke = True
            elif effective_target != "ACTIVE":
                self.vp6_woke = False
        else:
            self.vp6_woke = False

        self.last_reason = effective_reason
        if prev != self.state:
            self._record_transition(prev, self.state, tier, self.last_reason, corr_id, t)

        return ArbiterDecision(
            accepted=True,
            changed=(prev != self.state),
            prev_state=prev,
            new_state=self.state,
            owner=self.owner_source,
            reason=self.last_reason,
            hold_remaining_s=max(0.0, self.hold_until - t),
        )

    def sync_observed_screen_active(self, awake: bool, *, now: float | None = None) -> None:
        """Align cached state cleanly when ScreenSaver changes outside arbiter (no NAND I/O)."""
        t = time.monotonic() if now is None else float(now)
        if awake and self.state != "ACTIVE":
            self.state = "ACTIVE"
            self.last_transition_ts = t
        elif (not awake) and self.state == "ACTIVE":
            self.state = "STANDBY"
            self.vp6_woke = False
            self.last_transition_ts = t

    def snapshot(self, *, now: float | None = None, input_devices: list[str] | None = None) -> dict[str, Any]:
        t = time.monotonic() if now is None else float(now)
        hold_rem = max(0.0, self.hold_until - t)
        owner = self.owner_source if hold_rem > 0.0 or self.owner_tier <= ControlTier.VP6_INFERENCE else ControlTier.IDLE_TIMEOUT.name
        return {
            "state": self.state,
            "locked": self.state != "ACTIVE",
            "screen_on": self.state != "OFF",
            "owner": owner,
            "owner_tier": int(self.owner_tier if owner == self.owner_source else ControlTier.IDLE_TIMEOUT),
            "hold_remaining_s": round(hold_rem, 1),
            "vp6_woke": self.vp6_woke,
            "last_reason": self.last_reason,
            "last_physical_age_s": round(t - self.last_physical_ts, 1) if self.last_physical_ts > 0.0 else None,
            "last_vp6": dict(self.last_vp6),
            "last_rejected": dict(self.last_rejected) if self.last_rejected else None,
            "input_devices": list(input_devices or []),
            "history": list(self.history)[-8:],
        }

    def write_tmpfs_snapshot(self, *, now: float | None = None, input_devices: list[str] | None = None) -> None:
        """Write snapshot strictly if runtime_snapshot_path is set (must point to tmpfs)."""
        if self.runtime_snapshot_path is None:
            return
        self.runtime_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.snapshot(now=now, input_devices=input_devices), ensure_ascii=False, indent=2)
        fd, tmp = tempfile.mkstemp(dir=self.runtime_snapshot_path.parent, prefix="arbiter-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, self.runtime_snapshot_path)
        finally:
            if os.path.exists(tmp):
                with contextlib.suppress(OSError):
                    os.unlink(tmp)


def discover_physical_input_devices() -> list[tuple[str, str]]:
    """Return readable (dev_path, name) pairs for touchscreen, buttons, and keyboard."""
    found: list[tuple[str, str]] = []
    for sys_path in sorted(glob.glob("/sys/class/input/event*")):
        ev_name = os.path.basename(sys_path)
        dev_path = f"/dev/input/{ev_name}"
        name_file = Path(sys_path) / "device" / "name"
        if not name_file.is_file():
            continue
        try:
            dev_name = name_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        low = dev_name.lower()
        if "wifi-wakeup" in low or "tablet mode switch" in low:
            continue
        if not any(k in low for k in ("hid-over-i2c", "cros_ec_buttons", "keyd", "touch", "keyboard")):
            continue
        if os.access(dev_path, os.R_OK):
            found.append((dev_path, dev_name))
    return found


class PhysicalInputMonitor:
    """Passive non-blocking evdev listener triggering Tier-5 PHYSICAL arbiter events."""

    def __init__(self, debounce_s: float = 0.5, power_debounce_s: float = 0.08) -> None:
        self.debounce_s = debounce_s
        self.power_debounce_s = power_debounce_s
        self._fds: dict[int, tuple[str, str]] = {}
        self._last_trigger_ts: float = 0.0
        self._last_power_ts: float = 0.0
        self.attached_names: list[str] = []

    def _detach_all(self, loop: asyncio.AbstractEventLoop) -> None:
        for fd in list(self._fds):
            with contextlib.suppress(Exception):
                loop.remove_reader(fd)
            with contextlib.suppress(OSError):
                os.close(fd)
        self._fds.clear()
        self.attached_names = []
        self._bg_tasks: set[asyncio.Task[None]] = set()

    def _on_readable(
        self,
        fd: int,
        loop: asyncio.AbstractEventLoop,
        callback: Callable[[str, bool], Awaitable[None]],
    ) -> None:
        try:
            data = os.read(fd, INPUT_EVENT_SIZE * 32)
        except BlockingIOError:
            return
        except OSError:
            with contextlib.suppress(Exception):
                loop.remove_reader(fd)
            with contextlib.suppress(OSError):
                os.close(fd)
            self._fds.pop(fd, None)
            return

        if not data:
            return
        dev_path, dev_name = self._fds.get(fd, ("", ""))
        now = time.monotonic()
        saw_power = False
        saw_activity = False

        n_ev = len(data) // INPUT_EVENT_SIZE
        for idx in range(n_ev):
            _, _, ev_type, ev_code, ev_val = struct.unpack_from(INPUT_EVENT_FMT, data, idx * INPUT_EVENT_SIZE)
            if ev_type == EV_KEY and ev_val == 1:
                if ev_code == KEY_POWER:
                    saw_power = True
                else:
                    saw_activity = True
            elif ev_type == EV_ABS and ev_code in ABS_TOUCH_CODES and ev_val >= 0:
                saw_activity = True

        if saw_power and (now - self._last_power_ts) >= self.power_debounce_s:
            self._last_power_ts = now
            self._last_trigger_ts = now
            t = asyncio.create_task(callback(f"power_button:{dev_name}", True))
            self._bg_tasks.add(t)
            t.add_done_callback(self._bg_tasks.discard)
        elif saw_activity and (now - self._last_trigger_ts) >= self.debounce_s:
            self._last_trigger_ts = now
            reason = "touch" if "27c6" in dev_name.lower() or "touch" in dev_name.lower() else "key_or_button"
            t = asyncio.create_task(callback(f"{reason}:{dev_name}", False))
            self._bg_tasks.add(t)
            t.add_done_callback(self._bg_tasks.discard)

    async def run(self, callback: Callable[[str, bool], Awaitable[None]]) -> None:
        loop = asyncio.get_running_loop()
        try:
            while True:
                if not self._fds:
                    for dev_path, dev_name in discover_physical_input_devices():
                        try:
                            fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
                        except OSError as exc:
                            LOG.debug("Skipping %s (%s): %s", dev_path, dev_name, exc)
                            continue
                        self._fds[fd] = (dev_path, dev_name)
                        loop.add_reader(fd, self._on_readable, fd, loop, callback)
                    self.attached_names = [f"{p}:{n}" for p, n in self._fds.values()]
                    if self.attached_names:
                        LOG.info("PhysicalInputMonitor attached %d devices: %s", len(self.attached_names), self.attached_names)
                await asyncio.sleep(10.0)
        finally:
            self._detach_all(loop)


def _encode_rem_len(length: int) -> bytes:
    out = bytearray()
    n = length
    while True:
        byte = n & 0x7F
        n >>= 7
        if n > 0:
            byte |= 0x80
        out.append(byte)
        if n == 0:
            break
    return bytes(out)


def _mqtt_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("!H", len(b)) + b


class AsyncMQTTDisplayBridge:
    """Zero-dependency asyncio MQTT 3.1.1 bridge for Home Assistant lock-screen & arbiter entities."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 1883,
        client_id: str = "kukui-display-arbiter",
        *,
        on_command: Optional[Callable[[str, bool, str], Awaitable[None]]] = None,
        get_snapshot: Optional[Callable[[], dict[str, Any]]] = None,
    ) -> None:
        self.host = host
        self.port = port
        self.client_id = client_id
        self.on_command = on_command
        self.get_snapshot = get_snapshot
        self._writer: Optional[asyncio.StreamWriter] = None
        self._connected = False
        self._pkt_id = 1
        self._send_lock = asyncio.Lock()
        self._last_pub_state: Optional[str] = None
        self._last_pub_locked: Optional[str] = None
        self._last_pub_screen: Optional[str] = None
        self._last_pub_owner: Optional[str] = None
        self._last_pub_ts: float = 0.0

    def _next_pkt_id(self) -> int:
        pid = self._pkt_id
        self._pkt_id = (self._pkt_id % 65534) + 1
        return pid

    async def _send_raw(self, data: bytes) -> bool:
        if not self._writer or self._writer.is_closing():
            return False
        async with self._send_lock:
            try:
                self._writer.write(data)
                await asyncio.wait_for(self._writer.drain(), timeout=2.0)
                return True
            except Exception:
                self._connected = False
                return False

    async def publish(self, topic: str, payload: str | dict[str, Any], *, retain: bool = True) -> bool:
        if not self._connected:
            return False
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8") if isinstance(payload, dict) else str(payload).encode("utf-8")
        var = _mqtt_str(topic) + body
        hdr = bytes([0x30 | (0x01 if retain else 0x00)]) + _encode_rem_len(len(var))
        return await self._send_raw(hdr + var)

    async def _publish_discovery(self) -> None:
        dev = {
            "identifiers": ["mt8183_kukui_display"],
            "name": "Kukui Display Arbiter",
            "model": "MT8183 Tablet",
            "manufacturer": "MediaTek",
        }
        items = [
            ("select", "kukui_display_mode", {
                "name": "Kukui Display Mode",
                "unique_id": "kukui_display_mode",
                "options": list(VALID_STATES),
                "state_topic": DEFAULT_STATE_TOPIC,
                "command_topic": DEFAULT_CMD_TOPIC,
                "json_attributes_topic": DEFAULT_ATTRS_TOPIC,
                "availability_topic": DEFAULT_AVAIL_TOPIC,
                "icon": "mdi:monitor-lock",
                "device": dev,
            }),
            ("binary_sensor", "kukui_display_locked", {
                "name": "Kukui Display Locked",
                "unique_id": "kukui_display_locked",
                "state_topic": DEFAULT_LOCKED_TOPIC,
                "payload_on": "ON",
                "payload_off": "OFF",
                "availability_topic": DEFAULT_AVAIL_TOPIC,
                "icon": "mdi:lock",
                "device": dev,
            }),
            ("binary_sensor", "kukui_display_screen_on", {
                "name": "Kukui Display Screen On",
                "unique_id": "kukui_display_screen_on",
                "state_topic": DEFAULT_SCREEN_ON_TOPIC,
                "device_class": "power",
                "payload_on": "ON",
                "payload_off": "OFF",
                "availability_topic": DEFAULT_AVAIL_TOPIC,
                "icon": "mdi:monitor",
                "device": dev,
            }),
            ("sensor", "kukui_display_arbiter", {
                "name": "Kukui Display Arbiter Owner",
                "unique_id": "kukui_display_arbiter",
                "state_topic": DEFAULT_ARBITER_TOPIC,
                "json_attributes_topic": DEFAULT_ATTRS_TOPIC,
                "availability_topic": DEFAULT_AVAIL_TOPIC,
                "icon": "mdi:shield-crown",
                "device": dev,
            }),
        ]
        for comp, obj_id, cfg in items:
            await self.publish(f"homeassistant/{comp}/{obj_id}/config", cfg, retain=True)
        await self.publish(DEFAULT_AVAIL_TOPIC, "online", retain=True)

    async def publish_arbiter_state(self, snapshot: dict[str, Any], *, force: bool = False) -> None:
        if not self._connected:
            return
        now = time.monotonic()
        st = str(snapshot["state"])
        locked = "ON" if snapshot["locked"] else "OFF"
        screen_on = "ON" if snapshot["screen_on"] else "OFF"
        owner = str(snapshot["owner"])
        if (
            not force
            and st == self._last_pub_state
            and locked == self._last_pub_locked
            and screen_on == self._last_pub_screen
            and owner == self._last_pub_owner
            and (now - self._last_pub_ts) < 15.0
        ):
            return
        self._last_pub_state = st
        self._last_pub_locked = locked
        self._last_pub_screen = screen_on
        self._last_pub_owner = owner
        self._last_pub_ts = now
        await self.publish(DEFAULT_AVAIL_TOPIC, "online", retain=True)
        await self.publish(DEFAULT_STATE_TOPIC, st, retain=True)
        await self.publish(DEFAULT_LOCKED_TOPIC, locked, retain=True)
        await self.publish(DEFAULT_SCREEN_ON_TOPIC, screen_on, retain=True)
        await self.publish(DEFAULT_ARBITER_TOPIC, owner, retain=True)
        await self.publish(DEFAULT_ATTRS_TOPIC, snapshot, retain=True)

    async def _read_packet(self, reader: asyncio.StreamReader) -> tuple[int, bytes]:
        b0 = await reader.readexactly(1)
        pkt_type = (b0[0] >> 4) & 0x0F
        mult = 1
        rem_len = 0
        while True:
            b = (await reader.readexactly(1))[0]
            rem_len += (b & 0x7F) * mult
            if (b & 0x80) == 0:
                break
            mult *= 128
        body = await reader.readexactly(rem_len) if rem_len > 0 else b""
        return pkt_type, body

    async def _handle_publish_pkt(self, flags: int, body: bytes) -> None:
        if len(body) < 2:
            return
        tlen = struct.unpack("!H", body[:2])[0]
        if len(body) < 2 + tlen:
            return
        topic = body[2 : 2 + tlen].decode("utf-8", "replace")
        pos = 2 + tlen
        qos = (flags >> 1) & 0x03
        if qos > 0:
            if len(body) < pos + 2:
                return
            pos += 2
        payload_str = body[pos:].decode("utf-8", "replace").strip()
        if topic != DEFAULT_CMD_TOPIC or not self.on_command:
            return
        target = payload_str.upper()
        force = False
        reason = "ha_mqtt_command"
        if payload_str.startswith("{"):
            try:
                obj = json.loads(payload_str)
                target = str(obj.get("state") or "").strip().upper()
                force = bool(obj.get("force", False))
                reason = str(obj.get("reason") or reason)
            except json.JSONDecodeError:
                return
        if target in VALID_STATES:
            await self.on_command(target, force, reason)

    async def run(self) -> None:
        while True:
            reader: Optional[asyncio.StreamReader] = None
            writer: Optional[asyncio.StreamWriter] = None
            try:
                reader, writer = await asyncio.wait_for(asyncio.open_connection(self.host, self.port), timeout=5.0)
                self._writer = writer

                # CONNECT with LWT
                flags = 0x02 | 0x04 | 0x20  # CleanSession | WillFlag | WillRetain
                var = _mqtt_str("MQTT") + bytes([0x04, flags]) + struct.pack("!H", 30)
                pay = _mqtt_str(self.client_id) + _mqtt_str(DEFAULT_AVAIL_TOPIC) + _mqtt_str("offline")
                writer.write(b"\x10" + _encode_rem_len(len(var) + len(pay)) + var + pay)
                await writer.drain()

                pkt_type, body = await asyncio.wait_for(self._read_packet(reader), timeout=5.0)
                if pkt_type != 2 or len(body) < 2 or body[1] != 0:
                    raise RuntimeError(f"MQTT CONNACK failed: pkt={pkt_type} body={body!r}")

                # SUBSCRIBE to kukui/display/command
                pid = self._next_pkt_id()
                sub_var = struct.pack("!H", pid) + _mqtt_str(DEFAULT_CMD_TOPIC) + b"\x00"
                writer.write(b"\x82" + _encode_rem_len(len(sub_var)) + sub_var)
                await writer.drain()

                self._connected = True
                await self._publish_discovery()
                if self.get_snapshot is not None:
                    await self.publish_arbiter_state(self.get_snapshot(), force=True)

                async def _keepalive() -> None:
                    while self._connected:
                        await asyncio.sleep(20.0)
                        if not self._connected:
                            break
                        ok = await self._send_raw(b"\xc0\x00")
                        if not ok:
                            break

                ka_task = asyncio.create_task(_keepalive())
                try:
                    while True:
                        b0 = await asyncio.wait_for(reader.readexactly(1), timeout=45.0)
                        pkt = (b0[0] >> 4) & 0x0F
                        pflags = b0[0] & 0x0F
                        mult = 1
                        rem = 0
                        while True:
                            bx = (await reader.readexactly(1))[0]
                            rem += (bx & 0x7F) * mult
                            if (bx & 0x80) == 0:
                                break
                            mult *= 128
                        pbody = await reader.readexactly(rem) if rem > 0 else b""
                        if pkt == 3:
                            await self._handle_publish_pkt(pflags, pbody)
                finally:
                    ka_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await ka_task
            except asyncio.CancelledError:
                if self._connected:
                    await self.publish(DEFAULT_AVAIL_TOPIC, "offline", retain=True)
                raise
            except Exception as exc:
                LOG.debug("AsyncMQTTDisplayBridge reconnecting after error: %s", exc)
            finally:
                self._connected = False
                if writer is not None:
                    writer.close()
                    with contextlib.suppress(Exception):
                        await writer.wait_closed()
                self._writer = None
            await asyncio.sleep(5.0)
