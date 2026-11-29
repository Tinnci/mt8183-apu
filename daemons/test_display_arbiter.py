#!/usr/bin/env python3
"""Unit tests for the 5-Tier Physical-First DisplayArbiter and MQTT/evdev helpers."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from display_arbiter import ControlTier, DisplayArbiter


def test_physical_overrides_remote_off() -> None:
    arb = DisplayArbiter("STANDBY")
    t = 1000.0
    d1 = arb.submit("REMOTE_HA", "OFF", reason="ha_turn_off", now=t)
    assert d1.accepted and d1.changed and d1.new_state == "OFF"
    assert d1.owner == "REMOTE_HA"

    # Immediate physical touch overrides REMOTE_HA OFF without force!
    d2 = arb.submit("PHYSICAL", "ACTIVE", reason="touch", now=t + 2.0)
    assert d2.accepted and d2.changed and d2.new_state == "ACTIVE"
    assert d2.owner == "PHYSICAL" and d2.hold_remaining_s == 120.0


def test_remote_ha_lease_blocks_vp6_until_expiry() -> None:
    arb = DisplayArbiter("STANDBY")
    t = 2000.0
    d1 = arb.submit("REMOTE_HA", "OFF", reason="sleep_button", now=t)
    assert d1.accepted and d1.new_state == "OFF"

    # High-confidence VP6 arrival while HA lease active -> REJECTED!
    d2 = arb.submit("VP6_INFERENCE", "ACTIVE", confidence=0.95, tta_passes=2, now=t + 30.0)
    assert not d2.accepted and d2.new_state == "OFF"
    assert "REMOTE_HA" in d2.reason

    # After 300s HA lease expires, high-confidence 2-pass VP6 can wake to STANDBY/ACTIVE
    d3 = arb.submit("VP6_INFERENCE", "ACTIVE", confidence=0.90, tta_passes=2, now=t + 301.0)
    assert d3.accepted and d3.changed and d3.new_state == "ACTIVE"
    assert arb.vp6_woke is True


def test_physical_hold_blocks_non_force_remote_ha() -> None:
    arb = DisplayArbiter("STANDBY")
    t = 3000.0
    arb.submit("PHYSICAL", "ACTIVE", reason="touch", now=t)

    # Non-forced REMOTE_HA OFF rejected during 120s physical lease
    d2 = arb.submit("REMOTE_HA", "OFF", reason="scene_off", force=False, now=t + 15.0)
    assert not d2.accepted and d2.new_state == "ACTIVE"
    assert "PHYSICAL" in d2.reason

    # Explicit force=True from REMOTE_HA allowed
    d3 = arb.submit("REMOTE_HA", "OFF", reason="explicit_force", force=True, now=t + 16.0)
    assert d3.accepted and d3.new_state == "OFF" and d3.owner == "REMOTE_HA"


def test_vp6_probabilistic_guards_and_asymmetry() -> None:
    arb = DisplayArbiter("STANDBY")
    t = 4000.0

    # Low-confidence single-pass VP6 rejected
    d1 = arb.submit("VP6_INFERENCE", "ACTIVE", confidence=0.55, tta_passes=1, vp6_meta={"zone": "near"}, now=t)
    assert not d1.accepted and d1.new_state == "STANDBY"
    assert arb.last_vp6["confidence"] == 0.55

    # VP6 can NEVER power panel OFF directly
    d2 = arb.submit("VP6_INFERENCE", "OFF", confidence=0.99, tta_passes=2, now=t + 1.0)
    assert not d2.accepted and d2.new_state == "STANDBY"

    # Physical wake -> VP6 empty cannot lock screen!
    arb.submit("PHYSICAL", "ACTIVE", reason="touch", now=t + 5.0)
    d3 = arb.submit("VP6_INFERENCE", "STANDBY", confidence=0.10, tta_passes=1, now=t + 200.0)
    assert not d3.accepted and d3.new_state == "ACTIVE"
    assert d3.reason == "vp6_cannot_lock_non_vp6_active"

    # VP6-woke screen CAN return to STANDBY once room empties
    arb2 = DisplayArbiter("STANDBY")
    arb2.submit("VP6_INFERENCE", "ACTIVE", confidence=0.92, tta_passes=2, vp6_meta={"zone": "near"}, now=t)
    d4 = arb2.submit("VP6_INFERENCE", "STANDBY", confidence=0.12, tta_passes=1, vp6_meta={"zone": "empty"}, now=t + 10.0)
    assert d4.accepted and d4.changed and d4.new_state == "STANDBY"


def test_local_voice_tier4_and_tmpfs_snapshot() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        snap_path = Path(tmpdir) / "display-arbiter.json"
        arb = DisplayArbiter("OFF", runtime_snapshot_path=snap_path)
        t = 5000.0
        arb.submit("REMOTE_HA", "OFF", reason="remote", now=t)
        d_voice = arb.submit("LOCAL_VOICE", "ACTIVE", reason="wake_word", now=t + 5.0)
        assert d_voice.accepted and d_voice.new_state == "ACTIVE" and d_voice.owner == "LOCAL_VOICE"

        # REMOTE_HA (tier 3) cannot override active LOCAL_VOICE (tier 4) without force
        d_ha_rej = arb.submit("REMOTE_HA", "OFF", reason="auto_off", now=t + 10.0)
        assert not d_ha_rej.accepted

        # PHYSICAL (tier 5) overrides LOCAL_VOICE immediately
        d_phys = arb.submit("PHYSICAL", "STANDBY", reason="power_button", now=t + 12.0)
        assert d_phys.accepted and d_phys.new_state == "STANDBY" and d_phys.owner == "PHYSICAL"

        # IDLE_TIMEOUT OFF defers to STANDBY when VP6 recently saw someone
        arb.submit("VP6_INFERENCE", "STANDBY", confidence=0.80, tta_passes=2, vp6_meta={"zone": "far"}, now=t + 200.0)
        d_idle = arb.submit("IDLE_TIMEOUT", "OFF", reason="all_lights_off", now=t + 220.0)
        assert d_idle.accepted and d_idle.new_state == "STANDBY"
        assert "deferred_to_standby_by_vp6" in d_idle.reason

        arb.write_tmpfs_snapshot(now=t + 220.0, input_devices=["/dev/input/event3:touch"])
        txt = snap_path.read_text(encoding="utf-8")
        assert '"state": "STANDBY"' in txt and '"owner": "IDLE_TIMEOUT"' in txt


def main() -> None:
    test_physical_overrides_remote_off()
    test_remote_ha_lease_blocks_vp6_until_expiry()
    test_physical_hold_blocks_non_force_remote_ha()
    test_vp6_probabilistic_guards_and_asymmetry()
    test_local_voice_tier4_and_tmpfs_snapshot()
    print("ALL DISPLAY ARBITER TESTS PASSED!")


if __name__ == "__main__":
    main()
