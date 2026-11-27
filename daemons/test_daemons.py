#!/usr/bin/env python3
"""Verification tests for VP6 Core 0 Audio VAD and VP6 Core 1 Proximity TinyCNN."""
from __future__ import annotations

import array
import math
import random
import time

from vp6_proximity import VP6ProximityCNN, capture_ov02a10_64x48, DEFAULT_CAMERA
from vp6_vad_proxy import VP6AudioVAD


def _synth_pcm(duration_s: float, sample_fn) -> bytes:
    n = int(16000 * duration_s)
    arr = array.array("h", (max(-32767, min(32767, int(sample_fn(i / 16000.0)))) for i in range(n)))
    return arr.tobytes()


def test_vad_core0() -> None:
    print("=== Testing VP6 Core 0 Audio VAD ===")
    vad = VP6AudioVAD(core=0)
    try:
        # 1. Calibrate background floor with quiet room noise
        rng = random.Random(42)
        for _ in range(8):
            quiet = _synth_pcm(0.16, lambda t: rng.gauss(0.0, 25.0))
            res = vad.evaluate(quiet)
        assert res["score"] < 0.35, f"Quiet room score too high: {res}"
        print(f"  [PASS] Quiet noise: score={res['score']:.3f} rms={res['rms']:.1f} cycles={res['cycles']} ({res['vp6_ms']:.2f} ms)")

        # 2. Steady 80 Hz AC/fan rumble
        for _ in range(12):
            hum = _synth_pcm(0.16, lambda t: 600.0 * math.sin(2.0 * math.pi * 80.0 * t) + rng.gauss(0.0, 15.0))
            res_hum = vad.evaluate(hum)
        assert res_hum["score"] < 0.45, f"80 Hz AC hum false trigger: {res_hum}"
        print(f"  [PASS] 80 Hz AC hum rejected: score={res_hum['score']:.3f} rms={res_hum['rms']:.1f}")

        # 3. High-frequency hiss (~5.2 kHz)
        hiss = _synth_pcm(0.16, lambda t: 700.0 * math.sin(2.0 * math.pi * 5200.0 * t))
        res_hiss = vad.evaluate(hiss)
        assert res_hiss["score"] < 0.45, f"5.2 kHz hiss false trigger: {res_hiss}"
        print(f"  [PASS] 5.2 kHz hiss rejected: score={res_hiss['score']:.3f} rms={res_hiss['rms']:.1f}")

        # 4. Human speech-formant burst (300 Hz + 950 Hz + 2100 Hz modulated)
        speech = _synth_pcm(
            0.16,
            lambda t: (
                1800.0 * math.sin(2.0 * math.pi * 300.0 * t)
                + 1400.0 * math.sin(2.0 * math.pi * 950.0 * t)
                + 900.0 * math.sin(2.0 * math.pi * 2100.0 * t)
            ),
        )
        res_sp = vad.evaluate(speech)
        assert res_sp["score"] >= 0.70, f"Speech burst missed: {res_sp}"
        print(
            f"  [PASS] Speech formants detected: score={res_sp['score']:.3f} "
            f"rms={res_sp['rms']:.1f} cycles={res_sp['cycles']} ({res_sp['vp6_ms']:.2f} ms)"
        )
    finally:
        vad.close()


def _synth_room_bg() -> list[float]:
    return [90.0 + 10.0 * math.sin(0.25 * x) + 6.0 * math.cos(0.3 * y) for y in range(32) for x in range(32)]


def test_proximity_core1() -> None:
    print("=== Testing VP6 Core 1 Proximity TinyCNN ===")
    cnn = VP6ProximityCNN(core=1)
    try:
        bg = _synth_room_bg()
        cnn.bg_luma = list(bg)
        cnn.prev_luma = list(bg)

        # 1. Empty room
        t_empty, st_empty = cnn.build_tensor(bg)
        r_empty = cnn.infer_tensor(t_empty)
        assert r_empty["label"] == "empty", f"Expected empty, got {r_empty}"
        assert abs(sum(r_empty["probs"]) - 1.0) < 1e-3
        print(f"  [PASS] Synthetic EMPTY: label={r_empty['label']} probs={[round(p, 3) for p in r_empty['probs']]} cycles={r_empty['cycles']} ({r_empty['vp6_ms']:.2f} ms)")

        # 2. Far person (small textured silhouette off to one side)
        far_frame = list(bg)
        for y in range(10, 22):
            for x in range(2, 9):
                tex = 40.0 if ((x + y) % 2 == 0) else -25.0
                far_frame[y * 32 + x] = max(0.0, min(255.0, bg[y * 32 + x] + 55.0 + tex))
        t_far, _ = cnn.build_tensor(far_frame)
        r_far = cnn.infer_tensor(t_far)
        assert r_far["label"] == "far", f"Expected far, got {r_far}"
        print(f"  [PASS] Synthetic FAR: label={r_far['label']} probs={[round(p, 3) for p in r_far['probs']]} ({r_far['vp6_ms']:.2f} ms)")

        # 3. Near person (large centered textured silhouette)
        near_frame = list(bg)
        for y in range(4, 30):
            for x in range(7, 25):
                tex = 50.0 if ((x * 3 + y * 5) % 4 < 2) else -35.0
                near_frame[y * 32 + x] = max(0.0, min(255.0, 175.0 + tex))
        t_near, _ = cnn.build_tensor(near_frame)
        r_near = cnn.infer_tensor(t_near)
        assert r_near["label"] == "near", f"Expected near, got {r_near}"
        print(f"  [PASS] Synthetic NEAR: label={r_near['label']} probs={[round(p, 3) for p in r_near['probs']]} ({r_near['vp6_ms']:.2f} ms)")

        # 4. Live ov02a10 capture -> VP6 Core 1 inference
        t0 = time.monotonic()
        raw = capture_ov02a10_64x48(DEFAULT_CAMERA)
        cap_ms = (time.monotonic() - t0) * 1000.0
        assert raw is not None and len(raw) >= 64 * 48 * 3, "Failed to capture live ov02a10 frame"
        luma = cnn.rgb64x48_to_luma32x32(raw, rotate_180=True)
        cnn.bg_luma = None
        cnn.prev_luma = None
        t_live, st_live = cnn.build_tensor(luma)
        r_live = cnn.infer_tensor(t_live)
        assert abs(sum(r_live["probs"]) - 1.0) < 1e-3
        print(
            f"  [PASS] Live ov02a10 -> VP6 Core 1: label={r_live['label']} "
            f"probs={[round(p, 3) for p in r_live['probs']]} luma={st_live['mean_luma']:.1f} "
            f"cam={cap_ms:.1f} ms vp6={r_live['vp6_ms']:.2f} ms"
        )
    finally:
        cnn.close()


if __name__ == "__main__":
    test_vad_core0()
    test_proximity_core1()
    print("ALL DAEMON VP6 TESTS PASSED!")
