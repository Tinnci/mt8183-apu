"""Persistent dbus_next session D-Bus display/brightness controller with gdbus fallback."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import contextlib
import logging
from typing import Any

from dbus_next import BusType, Message, MessageType, Variant
from dbus_next.aio import MessageBus

LOG = logging.getLogger("hardware_control")

RunCmd = Callable[..., Awaitable[tuple[int, str]]]


class DisplayHardwareController:
    """Controls GNOME ScreenSaver / GSD brightness via persistent session D-Bus + wlr-randr."""

    def __init__(self, run_cmd: RunCmd) -> None:
        self._run = run_cmd
        self.session_bus: MessageBus | None = None
        self._bus_lock = asyncio.Lock()

    @property
    def session_bus_connected(self) -> bool:
        return self.session_bus is not None and bool(self.session_bus.connected)

    async def close(self) -> None:
        bus = self.session_bus
        self.session_bus = None
        if bus is not None:
            with contextlib.suppress(Exception):
                bus.disconnect()

    async def _get_session_bus(self) -> MessageBus | None:
        async with self._bus_lock:
            if self.session_bus is not None and self.session_bus.connected:
                return self.session_bus
            self.session_bus = None
            try:
                self.session_bus = await MessageBus(bus_type=BusType.SESSION).connect()
                LOG.debug("connected persistent session D-Bus", extra={"event": "session_dbus_connected"})
                return self.session_bus
            except Exception as err:
                LOG.debug("session D-Bus connect unavailable (%s)", type(err).__name__)
                self.session_bus = None
                return None

    async def _dbus_call(
        self,
        destination: str,
        path: str,
        interface: str,
        member: str,
        signature: str = "",
        body: list[Any] | None = None,
    ) -> Message | None:
        for attempt in range(2):
            bus = await self._get_session_bus()
            if bus is None:
                return None
            try:
                reply = await asyncio.wait_for(
                    bus.call(
                        Message(
                            destination=destination,
                            path=path,
                            interface=interface,
                            member=member,
                            signature=signature,
                            body=body or [],
                        )
                    ),
                    timeout=1.5,
                )
                if reply is not None and reply.message_type == MessageType.METHOD_RETURN:
                    return reply
                return None
            except Exception:
                await self.close()
                if attempt == 0:
                    continue
                return None
        return None

    async def sync_gsd_brightness(self, value: int) -> bool:
        reply = await self._dbus_call(
            "org.gnome.SettingsDaemon.Power",
            "/org/gnome/SettingsDaemon/Power",
            "org.freedesktop.DBus.Properties",
            "Set",
            "ssv",
            [
                "org.gnome.SettingsDaemon.Power.Screen",
                "Brightness",
                Variant("i", int(value)),
            ],
        )
        if reply is not None:
            return True
        code, _ = await self._run(
            "gdbus",
            "call",
            "--session",
            "--dest",
            "org.gnome.SettingsDaemon.Power",
            "--object-path",
            "/org/gnome/SettingsDaemon/Power",
            "--method",
            "org.freedesktop.DBus.Properties.Set",
            "org.gnome.SettingsDaemon.Power.Screen",
            "Brightness",
            f"<int32 {value}>",
        )
        return code == 0

    async def screen_awake(self) -> bool:
        reply = await self._dbus_call(
            "org.gnome.ScreenSaver",
            "/org/gnome/ScreenSaver",
            "org.gnome.ScreenSaver",
            "GetActive",
        )
        if reply is not None and reply.body:
            return not bool(reply.body[0])
        code, output = await self._run(
            "gdbus",
            "call",
            "--session",
            "--dest",
            "org.gnome.ScreenSaver",
            "--object-path",
            "/org/gnome/ScreenSaver",
            "--method",
            "org.gnome.ScreenSaver.GetActive",
        )
        return code == 0 and "false" in output.lower()

    async def set_screensaver_active(self, active: bool) -> bool:
        reply = await self._dbus_call(
            "org.gnome.ScreenSaver",
            "/org/gnome/ScreenSaver",
            "org.gnome.ScreenSaver",
            "SetActive",
            "b",
            [bool(active)],
        )
        if reply is not None:
            return True
        code, _ = await self._run(
            "gdbus",
            "call",
            "--session",
            "--dest",
            "org.gnome.ScreenSaver",
            "--object-path",
            "/org/gnome/ScreenSaver",
            "--method",
            "org.gnome.ScreenSaver.SetActive",
            "true" if active else "false",
        )
        return code == 0

    async def apply_hardware_state(self, state: str, *, brightness_target: int | None = None) -> None:
        if state == "ACTIVE":
            if brightness_target is not None:
                await self.sync_gsd_brightness(brightness_target)
            await self.set_screensaver_active(False)
            await self._run("wlr-randr", "--output", "DSI-1", "--on")
        elif state == "STANDBY":
            await self.set_screensaver_active(True)
            await self._run("wlr-randr", "--output", "DSI-1", "--on")
        elif state == "OFF":
            await self.set_screensaver_active(True)
            await self._run("wlr-randr", "--output", "DSI-1", "--off")
