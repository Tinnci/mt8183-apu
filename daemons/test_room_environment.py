#!/usr/bin/env python3
"""Unit tests for lock-screen RoomMind projection in room_environment.py."""

import time
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from room_environment import room_environment


class RoomEnvironmentTests(unittest.TestCase):
    def test_paused_roommind_shows_paused_detail(self):
        row, palette = room_environment(
            {
                "climate.roommind_wo_shi_comfort": "unavailable",
                "switch.roommind_wo_shi_climate_control": "off",
            },
            {"climate.roommind_wo_shi_comfort": {}},
            entity_id="climate.roommind_wo_shi_comfort",
            temperature_unit="°C",
            lang="zh",
        )
        self.assertEqual(row.status, "warning")
        self.assertEqual(row.detail, "温控已暂停")
        self.assertEqual(palette, "neutral")

    def test_manual_override_estimated_heating_and_sleep_badge(self):
        row, palette = room_environment(
            {"climate.roommind_wo_shi_comfort": "auto"},
            {
                "climate.roommind_wo_shi_comfort": {
                    "current_temperature": 22.4,
                    "heat_target": 23.0,
                    "cool_target": 25.0,
                    "target_temperature_unit": "°C",
                    "control_target": "air_temperature",
                    "override_active": True,
                    "override_temperature": 24.5,
                    "override_until": time.time() + 7200,
                    "observation_status": "unknown",
                    "estimated_hvac_action": "heating",
                    "sleep_phase": "pre_warm",
                }
            },
            entity_id="climate.roommind_wo_shi_comfort",
            temperature_unit="°C",
            lang="zh",
        )
        self.assertEqual(row.status, "ok")
        self.assertIn("室内 22.4 °C", row.summary)
        self.assertIn("手动 24.5 °C (2h)", row.detail)
        self.assertIn("推测制热", row.detail)
        self.assertIn("预热被窝", row.detail)
        self.assertEqual(palette, "cool")

    def test_hard_observed_cooling_uses_observed_label(self):
        row, palette = room_environment(
            {"climate.roommind_wo_shi_comfort": "auto"},
            {
                "climate.roommind_wo_shi_comfort": {
                    "current_temperature": 26.5,
                    "heat_target": 23.0,
                    "cool_target": 25.0,
                    "target_temperature_unit": "°C",
                    "control_target": "air_temperature",
                    "observation_status": "observed",
                    "hvac_action": "cooling",
                    "estimated_hvac_action": "heating",
                    "sleep_phase": "sleep",
                }
            },
            entity_id="climate.roommind_wo_shi_comfort",
            temperature_unit="°C",
            lang="en",
        )
        self.assertIn("Comfort 23–25 °C", row.detail)
        self.assertIn("Cooling observed", row.detail)
        self.assertNotIn("Est. heating", row.detail)
        self.assertIn("Sleep mode", row.detail)
        self.assertEqual(palette, "warm")


if __name__ == "__main__":
    unittest.main(verbosity=2)
    print("ALL ROOM ENVIRONMENT TESTS PASSED!")
