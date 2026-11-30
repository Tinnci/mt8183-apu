"""Project an observed RoomMind comfort entity onto the lock screen."""

from __future__ import annotations

import math
import time
from typing import Any

try:
    from .lock_screen_view_model import LockScreenRow
except ImportError:  # pragma: no cover - installed agent uses flat modules.
    try:
        from lock_screen_view_model import LockScreenRow
    except ImportError:  # pragma: no cover - standalone unit tests.
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class LockScreenRow:
            status: str
            summary: str
            detail: str = ""


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _format_remaining_duration(seconds_left: float, *, english: bool) -> str:
    minutes = max(1, round(seconds_left / 60.0))
    if minutes >= 60:
        hours = minutes / 60.0
        val = f"{hours:.1f}".rstrip("0").rstrip(".")
        return f" ({val}h)" if english else f" ({val}h)"
    return f" ({minutes}m)" if english else f" ({minutes}m)"


def _derive_room_switch_entity_id(comfort_entity_id: str) -> str:
    if comfort_entity_id.startswith("climate.roommind_") and comfort_entity_id.endswith("_comfort"):
        area_id = comfort_entity_id.removeprefix("climate.roommind_").removesuffix("_comfort")
        return f"switch.roommind_{area_id}_climate_control"
    return ""


def room_environment(
    states: dict[str, str],
    attributes: dict[str, dict[str, Any]],
    *,
    entity_id: str,
    temperature_unit: str,
    lang: str,
) -> tuple[LockScreenRow | None, str]:
    """Use the collected HA snapshot; never substitute a target for a reading."""
    if not entity_id:
        return None, "neutral"
    english = lang == "en"
    unknown = "Room temperature unavailable" if english else "室温待观测"
    detail_unknown = "Device activity unconfirmed" if english else "设备动作待观测"
    paused_detail = "Climate paused" if english else "温控已暂停"

    raw_state = states.get(entity_id)
    room = attributes.get(entity_id, {})
    ctrl_switch = _derive_room_switch_entity_id(entity_id)
    explicitly_paused = (
        room.get("climate_control_enabled") is False
        or (ctrl_switch and states.get(ctrl_switch) == "off")
        or states.get("switch.roommind_climate_control") == "off"
    )
    if raw_state in {None, "unavailable", "unknown"}:
        if raw_state == "unavailable" and explicitly_paused:
            return LockScreenRow("warning", unknown, paused_detail), "neutral"
        return LockScreenRow("warning", unknown, detail_unknown), "neutral"

    temperature = _number(room.get("current_temperature"))
    heat = _number(room.get("heat_target"))
    cool = _number(room.get("cool_target"))
    if temperature_unit == "°F" and temperature is not None:
        temperature = (temperature - 32) / 1.8
    elif temperature_unit != "°C":
        temperature = None
    if room.get("target_temperature_unit") != "°C" or heat is None or cool is None or heat > cool:
        heat = cool = None

    # Airflow requires observed physical evidence, with explicit soft-estimate labeling.
    actions = {
        "heating": "Heating observed" if english else "观测到制热",
        "cooling": "Cooling observed" if english else "观测到制冷",
        "fan": "Airflow observed" if english else "观测到送风",
        "idle": "Idle observed" if english else "观测到待机",
    }
    est_actions = {
        "heating": "Est. heating" if english else "推测制热",
        "cooling": "Est. cooling" if english else "推测制冷",
    }
    if room.get("observation_status") == "observed":
        activity = actions.get(room.get("hvac_action"), detail_unknown)
    elif room.get("estimated_hvac_action") in est_actions:
        activity = est_actions[room["estimated_hvac_action"]]
    else:
        activity = detail_unknown

    override_temp = _number(room.get("override_temperature"))
    if room.get("override_active") is True and override_temp is not None:
        until = _number(room.get("override_until"))
        dur_suffix = ""
        if until is not None:
            rem = until - time.time()
            if rem > 60:
                dur_suffix = _format_remaining_duration(rem, english=english)
        target = (
            f"Manual {override_temp:g} °C{dur_suffix}"
            if english
            else f"手动 {override_temp:g} °C{dur_suffix}"
        )
    elif heat is not None and cool is not None:
        target = f"Comfort {heat:g}–{cool:g} °C" if english else f"舒适区 {heat:g}–{cool:g} °C"
    else:
        target = "Comfort target unavailable" if english else "舒适目标待确认"

    parts = [target, activity]
    sleep_phase = str(room.get("sleep_phase") or "")
    if sleep_phase == "pre_warm":
        parts.append("Pre-warming" if english else "预热被窝")
    elif sleep_phase == "sleep":
        parts.append("Sleep mode" if english else "睡眠模式")

    summary = (
        (f"Room {temperature:.1f} °C" if english else f"室内 {temperature:.1f} °C")
        if temperature is not None
        else unknown
    )
    palette = "neutral"
    # Perceived-temperature targets are not comparable with an air measurement.
    if (
        temperature is not None
        and room.get("control_target") == "air_temperature"
    ):
        if room.get("override_active") is True and override_temp is not None:
            palette = (
                "cool"
                if temperature < override_temp - 0.5
                else "warm"
                if temperature > override_temp + 0.5
                else "balanced"
            )
        elif heat is not None and cool is not None:
            palette = "cool" if temperature < heat else "warm" if temperature > cool else "balanced"
    return LockScreenRow("ok" if temperature is not None else "warning", summary, " · ".join(parts)), palette
