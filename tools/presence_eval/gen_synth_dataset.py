#!/usr/bin/env python3
"""Generate synthetic edge-case benchmarks and 2.5D indoor presence + metric depth datasets.

Outputs into <out_dir>:
  - edge_real/: real-photo perturbation edge cases grounded in person.bmp / no_person.bmp
  - train/, val/, test_depth/: procedural 2.5D indoor RGB->Bayer->gray96 + metric depth frames
  - README.md: dataset schema & usage guide
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from tflite_int8_sim import (
    read_bmp_gray96,
    rgb_to_bggr_bayer,
    v4l2_downsample_current,
    v4l2_downsample_fixed,
)

MODELS_DIR = Path(__file__).resolve().parents[2] / "daemons" / "models"
OUT_DEFAULT = Path(__file__).resolve().parents[2] / "datasets" / "presence_synth"

ZONE_MAP = {"empty": 0, "near": 1, "mid": 2, "far": 3}


def _add_sensor_noise(rng: np.random.Generator, arr: np.ndarray, shot_scale: float, read_sigma: float) -> np.ndarray:
    f = arr.astype(np.float32)
    sigma = np.sqrt(np.maximum(f, 1.0)) * shot_scale + read_sigma
    noisy = f + rng.normal(0.0, 1.0, size=f.shape).astype(np.float32) * sigma
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def _resize_gray(arr: np.ndarray, w: int, h: int, resample=Image.Resampling.BILINEAR) -> np.ndarray:
    return np.asarray(Image.fromarray(arr, mode="L").resize((w, h), resample), dtype=np.uint8)


def _motion_blur_horiz(arr: np.ndarray, ksize: int) -> np.ndarray:
    f = arr.astype(np.float32)
    acc = np.zeros_like(f)
    pad = ksize // 2
    padded = np.pad(f, ((0, 0), (pad, pad)), mode="edge")
    for k in range(ksize):
        acc += padded[:, k : k + f.shape[1]]
    return np.clip(np.rint(acc / float(ksize)), 0, 255).astype(np.uint8)


def _soft_mask_person(src: np.ndarray) -> np.ndarray:
    """Heuristic foreground mask around center of person.bmp for compositing distance scales."""
    h, w = src.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - w * 0.5) / (w * 0.36)
    dy = (yy - h * 0.54) / (h * 0.44)
    ell = np.clip(1.25 - np.sqrt(dx * dx + dy * dy), 0.0, 1.0)
    return ell


def generate_edge_real_suite(out_dir: Path, rng: np.random.Generator) -> list[dict[str, object]]:
    """Build 14 realistic edge-case scenarios grounded in real person.bmp / no_person.bmp."""
    pos_base = read_bmp_gray96(MODELS_DIR / "person.bmp")
    neg_base = read_bmp_gray96(MODELS_DIR / "no_person.bmp")
    edge_dir = out_dir / "edge_real"
    img_dir = edge_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []

    def _emit(scenario: str, idx: int, img96: np.ndarray, label: int, variant: str = "std") -> None:
        sid = f"{scenario}_{idx:02d}"
        rel = f"images/{sid}.png"
        Image.fromarray(img96, mode="L").save(img_dir / f"{sid}.png")
        records.append({
            "id": sid,
            "scenario": scenario,
            "variant": variant,
            "person_present": int(label),
            "mean_luma": round(float(img96.mean()), 2),
            "image_path": rel,
        })

    # 1. Baseline clean (slightly shifted/jittered +-2px)
    for i in range(16):
        dx = int(rng.integers(-3, 4))
        dy = int(rng.integers(-3, 4))
        src = pos_base if i < 10 else neg_base
        lbl = 1 if i < 10 else 0
        arr = np.roll(src, shift=(dy, dx), axis=(0, 1))
        _emit("01_baseline_clean", i, arr, lbl)

    # 2. Low light luma 12..32 + ov02a10 high analog gain (224..248) read/shot noise
    for i in range(20):
        src = pos_base if i < 15 else neg_base
        lbl = 1 if i < 15 else 0
        target_luma = float(rng.uniform(12.0, 32.0))
        scale = target_luma / max(1.0, float(src.mean()))
        dark = np.clip(src.astype(np.float32) * scale, 0, 255)
        noisy = _add_sensor_noise(rng, dark, shot_scale=0.65, read_sigma=float(rng.uniform(3.5, 6.5)))
        _emit("02_low_light_high_gain", i, noisy, lbl)

    # 3. Extreme dark near dark_luma=6.0 threshold (5..11)
    for i in range(20):
        src = pos_base if i < 15 else neg_base
        lbl = 1 if i < 15 else 0
        target_luma = float(rng.uniform(5.0, 11.0))
        scale = target_luma / max(1.0, float(src.mean()))
        dark = np.clip(src.astype(np.float32) * scale + rng.uniform(0.0, 1.5), 0, 255)
        noisy = _add_sensor_noise(rng, dark, shot_scale=0.45, read_sigma=2.5)
        _emit("03_extreme_dark_luma_5_11", i, noisy, lbl)

    # 4. Harsh backlight silhouette (bright background, crushed dark subject)
    for i in range(20):
        mask = _soft_mask_person(pos_base)
        bg = np.clip(neg_base.astype(np.float32) * 1.4 + float(rng.uniform(85.0, 140.0)), 140, 250)
        fg = np.clip(pos_base.astype(np.float32) * float(rng.uniform(0.18, 0.42)), 5, 110)
        comp = bg * (1.0 - mask) + fg * mask
        # Add bloom halo around bright edges
        comp = np.clip(comp + rng.normal(0, 2.0, comp.shape), 0, 255).astype(np.uint8)
        _emit("04_harsh_backlight", i, comp, 1)

    # 5. Overexposed / blown highlights (mean_luma 180..235)
    for i in range(20):
        src = pos_base if i < 15 else neg_base
        lbl = 1 if i < 15 else 0
        gain = float(rng.uniform(1.65, 2.35))
        lift = float(rng.uniform(25.0, 75.0))
        over = np.clip(src.astype(np.float32) * gain + lift, 0, 255).astype(np.uint8)
        _emit("05_overexposed", i, over, lbl)

    # 6. Warm 2700K ov02a10 Bayer A/B: current parity bug vs fixed 2x2 quad average (paired!)
    for i in range(20):
        src = pos_base if i < 15 else neg_base
        lbl = 1 if i < 15 else 0
        # Upsample to 480x360 (preserves 4:3 geometry and forces odd/even parity stride in v4l2_cam.c)
        rgb = np.repeat(src[:, :, None], 3, axis=2)
        rgb_big = np.asarray(Image.fromarray(rgb, mode="RGB").resize((480, 360), Image.Resampling.BILINEAR))
        r_gain = float(rng.uniform(1.45, 1.95))
        g_gain = 1.0
        b_gain = float(rng.uniform(0.55, 0.85))
        bayer = rgb_to_bggr_bayer(rgb_big, channel_gains=(r_gain, g_gain, b_gain))
        bayer = _add_sensor_noise(rng, bayer, shot_scale=0.22, read_sigma=1.5)
        cur = v4l2_downsample_current(bayer, 96, 96)
        fix = v4l2_downsample_fixed(bayer, 96, 96, center_crop_square=True)
        _emit("06a_bayer_bug_current", i, cur, lbl, variant="v4l2_current")
        _emit("06b_bayer_fixed_quad", i, fix, lbl, variant="v4l2_fixed")

    # 7. Aspect 4:3 -> 1:1 horizontal squash vs 1:1 crop
    for i in range(20):
        # Pad/extend 96x96 to 128x96 simulating wider 4:3 FOV then squash to 96x96
        bg = np.asarray(Image.fromarray(neg_base, mode="L").resize((128, 96), Image.Resampling.BILINEAR)).copy()
        xoff = int(rng.integers(6, 26))
        mask = _soft_mask_person(pos_base)
        patch = bg[:, xoff : xoff + 96].astype(np.float32) * (1.0 - mask) + pos_base.astype(np.float32) * mask
        bg[:, xoff : xoff + 96] = np.clip(patch, 0, 255).astype(np.uint8)
        squashed = _resize_gray(bg, 96, 96)
        _emit("07_aspect_squash_4_3", i, squashed, 1)

    # 8. Distant person (scale 0.35..0.58 embedded into room backdrop, ~2.2-3.5 m)
    for i in range(20):
        sc = float(rng.uniform(0.34, 0.58))
        sw, sh = max(16, int(round(96 * sc))), max(16, int(round(96 * sc)))
        p_sm = _resize_gray(pos_base, sw, sh)
        m_sm = np.asarray(
            Image.fromarray((_soft_mask_person(pos_base) * 255).astype(np.uint8), mode="L").resize((sw, sh)),
            dtype=np.float32,
        ) / 255.0
        comp = neg_base.astype(np.float32).copy()
        px = int(rng.integers(4, 96 - sw - 3))
        py = int(rng.integers(10, 96 - sh - 2))
        comp[py : py + sh, px : px + sw] = (
            comp[py : py + sh, px : px + sw] * (1.0 - m_sm) + p_sm.astype(np.float32) * m_sm
        )
        _emit("08_distant_person_far", i, np.clip(comp, 0, 255).astype(np.uint8), 1)

    # 9. Off-center / edge-of-frame clip (passing by or sitting beside tablet)
    for i in range(20):
        comp = neg_base.astype(np.float32).copy()
        side = i % 3
        if side == 0:
            shift_x = int(rng.integers(28, 48))
            comp[:, shift_x:] = pos_base[:, : 96 - shift_x]
        elif side == 1:
            shift_x = int(rng.integers(28, 48))
            comp[:, : 96 - shift_x] = pos_base[:, shift_x:]
        else:
            shift_y = int(rng.integers(26, 44))
            comp[shift_y:, :] = pos_base[: 96 - shift_y, :]
        _emit("09_off_center_edge_clip", i, np.clip(comp, 0, 255).astype(np.uint8), 1)

    # 10. Partial lower occlusion (blanket / desk / chair covering bottom 42-68%)
    for i in range(20):
        occ_y = int(rng.integers(32, 56))
        comp = pos_base.astype(np.float32).copy()
        tone = float(rng.uniform(45.0, 175.0))
        grad = np.linspace(tone, tone * 0.78, 96 - occ_y)[:, None]
        tex = rng.normal(0.0, 4.0, (96 - occ_y, 96))
        comp[occ_y:, :] = np.clip(grad + tex, 10, 240)
        _emit("10_partial_occlusion_lower", i, comp.astype(np.uint8), 1)

    # 11. Extreme close-up zoom (1.7x..2.6x simulating 25-45 cm approach)
    for i in range(20):
        zf = float(rng.uniform(1.7, 2.6))
        cw = max(24, int(round(96 / zf)))
        x0 = int(rng.integers(max(1, (96 - cw) // 2 - 10), max(2, (96 - cw) // 2 + 10)))
        y0 = int(rng.integers(max(1, (96 - cw) // 2 - 12), max(2, (96 - cw) // 2 + 6)))
        x0 = min(x0, 96 - cw)
        y0 = min(y0, 96 - cw)
        crop = _resize_gray(pos_base[y0 : y0 + cw, x0 : x0 + cw], 96, 96)
        _emit("11_extreme_closeup", i, crop, 1)

    # 12. Walking motion blur (directional horizontal blur kernel 5..11px)
    for i in range(20):
        k = int(rng.choice([5, 7, 9, 11]))
        blurred = _motion_blur_horiz(pos_base, k)
        _emit("12_motion_blur", i, blurred, 1)

    # 13. Rotation / head tilt 15..35 deg (lying on bed / reclining)
    for i in range(20):
        ang = float(rng.choice([-1.0, 1.0]) * rng.uniform(15.0, 36.0))
        rot = np.asarray(
            Image.fromarray(pos_base, mode="L").rotate(ang, resample=Image.Resampling.BILINEAR, fillcolor=int(neg_base.mean())),
            dtype=np.uint8,
        )
        _emit("13_rotation_tilt", i, rot, 1)

    # 14. Hard negatives (empty room with lamp blobs, geometric silhouettes, curtains, high contrast)
    for i in range(24):
        arr = neg_base.astype(np.float32).copy()
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
        dr = ImageDraw.Draw(im)
        kind = i % 4
        if kind == 0:  # lamp shade / bright oval + stand
            cx = int(rng.integers(24, 72))
            dr.rectangle([cx - 2, 42, cx + 2, 95], fill=int(rng.integers(60, 110)))
            dr.polygon([cx - 14, 42, cx + 14, 42, cx + 9, 20, cx - 9, 20], fill=int(rng.integers(190, 245)))
        elif kind == 1:  # vertical curtain folds / high-contrast stripes
            for x in range(int(rng.integers(0, 18)), 96, int(rng.integers(14, 22))):
                dr.rectangle([x, 0, x + 5, 96], fill=int(rng.integers(35, 95)))
        elif kind == 2:  # chair back / monitor / round pillow silhouette
            cx = int(rng.integers(26, 70))
            dr.rounded_rectangle([cx - 16, 36, cx + 16, 92], radius=8, fill=int(rng.integers(55, 115)))
            dr.ellipse([cx - 11, 18, cx + 11, 38], fill=int(rng.integers(90, 160)))  # coat-on-chair hard neg!
        else:  # strong directional sunbeam + shadow
            grad = np.linspace(210, 40, 96)[None, :]
            arr2 = np.clip(arr * 0.55 + grad * 0.45, 0, 255).astype(np.uint8)
            im = Image.fromarray(arr2, mode="L")
        out_arr = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=0.6)), dtype=np.uint8)
        _emit("14_hard_negative_empty", i, out_arr, 0)

    with (edge_dir / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return records


def _resize_float_bilinear(arr: np.ndarray, dw: int, dh: int) -> np.ndarray:
    """Pure NumPy contiguous bilinear resize for float32 metric depth maps."""
    sh, sw = arr.shape
    ys = np.linspace(0.0, sh - 1.0, dh, dtype=np.float32)
    xs = np.linspace(0.0, sw - 1.0, dw, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    v00 = arr[y0[:, None], x0[None, :]]
    v01 = arr[y0[:, None], x1[None, :]]
    v10 = arr[y1[:, None], x0[None, :]]
    v11 = arr[y1[:, None], x1[None, :]]
    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _draw_25d_scene(
    rng: np.random.Generator,
    pose: str,
    lighting: str,
    bayer_bug: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Render a 192x144 (4:3) indoor RGB + metric depth_m frame, then simulate ov02a10 -> 96x96 gray."""
    W, H = 192, 144
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    depth = np.full((H, W), 4.2, dtype=np.float32)

    # Room walls + floor/ceiling depth gradient (back wall ~3.4..4.4m, bottom desk/bed surface ~0.8..2.2m)
    wall_d = float(rng.uniform(3.2, 4.4))
    yy = np.linspace(0.0, 1.0, H)[:, None]
    xx = np.linspace(-1.0, 1.0, W)[None, :]

    # Corner crease & room depth profile
    corner_x = float(rng.uniform(-0.4, 0.4))
    depth[:, :] = wall_d - 0.35 * np.abs(xx - corner_x)
    # Floor / bed foreground ramp below horizon
    horizon = float(rng.uniform(0.56, 0.72))
    fg_mask = yy > horizon
    fg_depth = np.clip(1.0 / np.maximum(0.22, (yy - horizon) * 2.1 + 0.25), 0.55, wall_d)
    depth = np.where(fg_mask, np.minimum(depth, fg_depth), depth)

    # Base room albedo & lighting mood
    if lighting == "daylight":
        base_col = np.array([155.0, 162.0, 168.0], dtype=np.float32)
        gains = (1.15, 1.0, 0.95)
    elif lighting == "warm_lamp":
        base_col = np.array([138.0, 108.0, 82.0], dtype=np.float32)
        gains = (1.72, 1.0, 0.68)
    elif lighting == "screen_glow":
        base_col = np.array([58.0, 74.0, 96.0], dtype=np.float32)
        gains = (1.15, 1.0, 1.15)
    elif lighting == "backlit":
        base_col = np.array([185.0, 195.0, 210.0], dtype=np.float32)
        gains = (1.10, 1.0, 1.02)
    else:  # dim_night
        base_col = np.array([34.0, 32.0, 38.0], dtype=np.float32)
        gains = (1.45, 1.0, 0.80)

    rgb[:, :] = base_col[None, None, :] * (0.85 + 0.15 * (1.0 - yy)[:, :, None])
    rgb += rng.normal(0.0, 2.5, size=rgb.shape).astype(np.float32)

    # Room props (window, picture frame, lamp, headboard/desk)
    img_pil = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    dr = ImageDraw.Draw(img_pil)

    if lighting == "backlit" or rng.random() < 0.45:
        wx = int(rng.integers(12, W - 72))
        wy = int(rng.integers(6, 28))
        ww = int(rng.integers(42, 68))
        wh = int(rng.integers(46, 70))
        win_val = (248, 250, 255) if lighting == "backlit" else (195, 208, 220)
        dr.rectangle([wx, wy, wx + ww, wy + wh], fill=win_val)
        depth[wy : wy + wh, wx : wx + ww] = wall_d + 0.1

    if rng.random() < 0.60:  # wall art / shelf
        fx = int(rng.integers(16, W - 54))
        fy = int(rng.integers(14, 48))
        dr.rectangle([fx, fy, fx + 34, fy + 26], fill=(92, 86, 82), outline=(210, 204, 196))

    if rng.random() < 0.45:  # bedside lamp
        lx = int(rng.integers(18, W - 18))
        ly = int(rng.integers(58, 92))
        l_d = float(rng.uniform(1.3, 2.4))
        dr.polygon([lx - 11, ly + 14, lx + 11, ly + 14, lx + 7, ly, lx - 7, ly], fill=(242, 225, 185))
        dr.rectangle([lx - 2, ly + 14, lx + 2, H - 1], fill=(120, 108, 95))
        depth[ly : H, max(0, lx - 11) : min(W, lx + 11)] = np.minimum(
            depth[ly : H, max(0, lx - 11) : min(W, lx + 11)], l_d
        )

    # Render person if not empty
    person_present = pose != "empty"
    min_person_depth = 0.0
    bbox_norm = [0.0, 0.0, 0.0, 0.0]

    if person_present:
        if pose == "standing_near":
            z_m = float(rng.uniform(0.38, 0.82))
            cx = float(rng.uniform(0.34, 0.66)) * W
            cy = float(rng.uniform(0.46, 0.62)) * H
            tilt = float(rng.uniform(-8, 8))
        elif pose == "seated_desk":
            z_m = float(rng.uniform(0.68, 1.32))
            cx = float(rng.uniform(0.28, 0.72)) * W
            cy = float(rng.uniform(0.48, 0.64)) * H
            tilt = float(rng.uniform(-12, 12))
        elif pose == "walking_mid":
            z_m = float(rng.uniform(1.25, 2.25))
            cx = float(rng.uniform(0.24, 0.76)) * W
            cy = float(rng.uniform(0.44, 0.60)) * H
            tilt = float(rng.uniform(-10, 10))
        elif pose == "far_room":
            z_m = float(rng.uniform(2.35, 3.85))
            cx = float(rng.uniform(0.20, 0.80)) * W
            cy = float(rng.uniform(0.42, 0.58)) * H
            tilt = float(rng.uniform(-8, 8))
        elif pose == "lying_bed_occluded":
            z_m = float(rng.uniform(0.95, 2.25))
            cx = float(rng.uniform(0.28, 0.72)) * W
            cy = float(rng.uniform(0.56, 0.74)) * H
            tilt = float(rng.choice([-1, 1]) * rng.uniform(18, 42))
        else:  # passing_edge
            z_m = float(rng.uniform(0.65, 2.05))
            cx = float(rng.choice([0.07, 0.93])) * W
            cy = float(rng.uniform(0.46, 0.62)) * H
            tilt = float(rng.uniform(-14, 14))

        # Perspective projected head & shoulder pixel sizes: head ~ 0.22m tall at focal ~ 155px (192x144)
        focal = 155.0
        head_rx = np.clip((0.088 * focal) / z_m, 4.5, 44.0)
        head_ry = np.clip((0.115 * focal) / z_m, 6.0, 56.0)
        sh_rx = head_rx * float(rng.uniform(2.15, 2.75))
        sh_ry = head_ry * float(rng.uniform(2.2, 3.0))

        # Lighting brightness factor for foreground subject
        if lighting == "backlit":
            fg_scale = float(rng.uniform(0.32, 0.55))
        elif lighting == "dim_night":
            fg_scale = float(rng.uniform(0.42, 0.65))
        elif lighting == "screen_glow":
            fg_scale = float(rng.uniform(0.82, 1.12))
        else:
            fg_scale = float(rng.uniform(0.78, 1.10))

        skin = np.array([rng.uniform(165, 222), rng.uniform(128, 185), rng.uniform(106, 162)]) * fg_scale
        hair = np.array([rng.uniform(24, 92), rng.uniform(20, 76), rng.uniform(18, 68)]) * fg_scale
        shirt = np.array([rng.uniform(35, 210), rng.uniform(35, 210), rng.uniform(35, 210)]) * fg_scale

        # Build rotated body mask coordinates on (H, W)
        gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
        rad = np.deg2rad(tilt)
        ca, sa = float(np.cos(rad)), float(np.sin(rad))
        lx = (gx - cx) * ca + (gy - cy) * sa
        ly = -(gx - cx) * sa + (gy - cy) * ca

        # Torso + rounded shoulders ellipse centered below head
        tx = lx / sh_rx
        ty = (ly - head_ry * 2.15) / sh_ry
        torso_d2 = tx * tx + ty * ty
        torso_mask = torso_d2 <= 1.0

        # Neck
        neck_mask = (np.abs(lx) <= head_rx * 0.42) & (ly >= head_ry * 0.5) & (ly <= head_ry * 1.4)

        # Head + hair cap
        hx = lx / head_rx
        hy = ly / head_ry
        head_d2 = hx * hx + hy * hy
        head_mask = head_d2 <= 1.0
        hair_mask = head_mask & ((hy < -0.28) | ((np.abs(hx) > 0.76) & (hy < 0.25)))

        # Cylindrical 3D surface shading & depth variation across body
        p_rgb = np.asarray(img_pil, dtype=np.float32).copy()
        shade_t = np.clip(0.75 + 0.35 * (1.0 - np.minimum(1.0, torso_d2)) - 0.15 * tx, 0.35, 1.2)
        shade_h = np.clip(0.72 + 0.40 * (1.0 - np.minimum(1.0, head_d2)) - 0.18 * hx, 0.35, 1.25)

        p_rgb[torso_mask] = shirt[None, :] * shade_t[torso_mask, None]
        p_rgb[neck_mask] = skin * 0.88
        p_rgb[head_mask] = skin[None, :] * shade_h[head_mask, None]
        p_rgb[hair_mask] = hair[None, :] * shade_h[hair_mask, None]

        # Subtle facial features (eyes/mouth shadow blobs so high-res / close-up looks realistic)
        if head_rx >= 7.0:
            eye_y = -head_ry * 0.08
            eye_dx = head_rx * 0.34
            eye_r = max(1.3, head_rx * 0.14)
            for sgn in (-1.0, 1.0):
                em = ((lx - sgn * eye_dx) ** 2 + (ly - eye_y) ** 2) <= (eye_r ** 2)
                p_rgb[em] *= 0.45

        person_mask = torso_mask | neck_mask | head_mask
        # Metric depth across human body (face/nose closest ~z_m - 0.06m, shoulders ~z_m)
        person_depth = np.where(
            head_mask,
            z_m - 0.09 * np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, head_d2))),
            z_m + 0.05 * np.minimum(1.0, torso_d2),
        )

        # Optional blanket/desk occlusion for lying_bed_occluded
        if pose == "lying_bed_occluded":
            blanket_y = int(np.clip(cy + head_ry * 0.65, 24, H - 12))
            person_mask[blanket_y:, :] = False
            b_col = np.array([rng.uniform(70, 185), rng.uniform(70, 185), rng.uniform(80, 195)]) * fg_scale
            p_rgb[blanket_y:, :] = b_col[None, None, :] * np.linspace(1.0, 0.72, H - blanket_y)[:, None, None]
            depth[blanket_y:, :] = np.minimum(depth[blanket_y:, :], z_m + 0.15)

        # Soft 1px alpha feather on edges
        img_pil = Image.fromarray(np.clip(p_rgb, 0, 255).astype(np.uint8), mode="RGB").filter(
            ImageFilter.GaussianBlur(radius=0.65)
        )
        depth[person_mask] = np.minimum(depth[person_mask], person_depth[person_mask])

        ys, xs = np.where(person_mask)
        if xs.size > 0:
            min_person_depth = float(depth[person_mask].min())
            bbox_norm = [
                round(float(xs.min()) / W, 4),
                round(float(ys.min()) / H, 4),
                round(float(xs.max() - xs.min()) / W, 4),
                round(float(ys.max() - ys.min()) / H, 4),
            ]
        else:
            person_present = False
            pose = "empty"

    rgb_final = np.asarray(img_pil, dtype=np.uint8)
    # Apply ov02a10 Bayer sensor + noise -> 96x96 grayscale
    bayer = rgb_to_bggr_bayer(rgb_final, channel_gains=gains)
    read_sig = 4.2 if lighting == "dim_night" else 1.8
    bayer = _add_sensor_noise(rng, bayer, shot_scale=0.25 if lighting != "dim_night" else 0.55, read_sigma=read_sig)
    if bayer_bug:
        gray96 = v4l2_downsample_current(bayer, 96, 96)
    else:
        gray96 = v4l2_downsample_fixed(bayer, 96, 96, center_crop_square=True)

    # Center-crop & resize metric depth to match fixed 96x96 square frame
    side = min(H, W)
    side -= side % 2
    y0 = ((H - side) // 2) & ~1
    x0 = ((W - side) // 2) & ~1
    depth_sq = np.ascontiguousarray(depth[y0 : y0 + side, x0 : x0 + side], dtype=np.float32)
    depth96 = _resize_float_bilinear(depth_sq, 96, 96)

    if lighting == "screen_glow" or rng.random() < 0.18:
        # Subtle motion blur on walking/passing
        if pose in ("walking_mid", "passing_edge") and rng.random() < 0.45:
            gray96 = _motion_blur_horiz(gray96, 5)

    if not person_present:
        zone = "empty"
    elif min_person_depth < 0.85:
        zone = "near"
    elif min_person_depth < 2.0:
        zone = "mid"
    else:
        zone = "far"

    meta = {
        "scenario": pose,
        "lighting": lighting,
        "bayer_mode": "v4l2_current" if bayer_bug else "v4l2_fixed_quad",
        "person_present": int(person_present),
        "zone": zone,
        "min_person_depth_m": round(min_person_depth, 3),
        "mean_depth_m": round(float(depth96.mean()), 3),
        "mean_luma": round(float(gray96.mean()), 2),
        "bbox_norm": bbox_norm,
    }
    return gray96, depth96, meta


def generate_25d_split(
    out_dir: Path,
    split_name: str,
    n_samples: int,
    rng: np.random.Generator,
    include_bayer_bug_fraction: float = 0.0,
) -> list[dict[str, object]]:
    split_dir = out_dir / split_name
    img_dir = split_dir / "images"
    dep_dir = split_dir / "depth_mm"
    img_dir.mkdir(parents=True, exist_ok=True)
    dep_dir.mkdir(parents=True, exist_ok=True)

    poses = [
        ("standing_near", 0.14),
        ("seated_desk", 0.16),
        ("walking_mid", 0.14),
        ("far_room", 0.14),
        ("lying_bed_occluded", 0.08),
        ("passing_edge", 0.06),
        ("empty", 0.28),
    ]
    pose_names = [p[0] for p in poses]
    pose_probs = [p[1] for p in poses]
    lightings = ["daylight", "warm_lamp", "screen_glow", "dim_night", "backlit"]
    light_probs = [0.28, 0.26, 0.16, 0.16, 0.14]

    imgs_np = np.empty((n_samples, 96, 96), dtype=np.uint8)
    present_np = np.empty(n_samples, dtype=np.uint8)
    zone_np = np.empty(n_samples, dtype=np.uint8)
    min_d_np = np.empty(n_samples, dtype=np.float32)
    mean_d_np = np.empty(n_samples, dtype=np.float32)
    coarse_d_np = np.empty((n_samples, 12, 12), dtype=np.float32)

    records: list[dict[str, object]] = []
    for i in range(n_samples):
        pose = str(rng.choice(pose_names, p=pose_probs))
        lighting = str(rng.choice(lightings, p=light_probs))
        bug = bool(rng.random() < include_bayer_bug_fraction)
        gray96, depth96, meta = _draw_25d_scene(rng, pose, lighting, bayer_bug=bug)

        sid = f"{split_name}_{i:04d}"
        Image.fromarray(gray96, mode="L").save(img_dir / f"{sid}.png")
        depth_mm = np.clip(np.rint(depth96 * 1000.0), 0, 65535).astype(np.uint16)
        Image.fromarray(depth_mm).save(dep_dir / f"{sid}.png")

        coarse12 = depth96.reshape(12, 8, 12, 8).min(axis=(1, 3))
        imgs_np[i] = gray96
        present_np[i] = int(meta["person_present"])
        zone_np[i] = ZONE_MAP[str(meta["zone"])]
        min_d_np[i] = float(meta["min_person_depth_m"])
        mean_d_np[i] = float(meta["mean_depth_m"])
        coarse_d_np[i] = coarse12

        rec = {
            "id": sid,
            "split": split_name,
            **meta,
            "image_path": f"images/{sid}.png",
            "depth_path": f"depth_mm/{sid}.png",
        }
        records.append(rec)

    with (split_dir / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    np.savez_compressed(
        split_dir / "depth_targets.npz",
        images=imgs_np,
        person_present=present_np,
        zone_id=zone_np,
        min_person_depth_m=min_d_np,
        mean_depth_m=mean_d_np,
        coarse_depth_12x12=coarse_d_np,
    )
    return records


def write_dataset_readme(out_dir: Path, counts: dict[str, int]) -> None:
    text = f"""# `presence_synth` — Presence Edge-Case & Metric Depth Dataset (Mac)

Generated deterministically (`seed=42`) by `tools/presence_eval/gen_synth_dataset.py` to test and train models for **MT8183 VP6 Core 1** (`96×96` uint8 grayscale front camera `ov02a10`).

## Splits & Counts

- `edge_real/` (**{counts['edge_real']} samples**): Real-photo perturbation suite grounded in `daemons/models/person.bmp` & `no_person.bmp` across 14 failure modes (low-light, extreme dark, harsh backlight, overexposed, `v4l2_cam.c` warm-LED Bayer parity bug A/B, 4:3 squash, distant 2.2–3.5 m, edge clip, blanket/desk occlusion, extreme closeup, motion blur, bed tilt, hard negatives).
- `train/` (**{counts['train']} samples**): Procedural 2.5D indoor rooms + articulated multi-pose human figures + metric depth (`0.38–4.4 m`), clean 2×2 Bayer quad demosaicing.
- `val/` (**{counts['val']} samples**): Validation split matching `train/`.
- `test_depth/` (**{counts['test_depth']} samples**): Held-out multi-distance / multi-lighting evaluation split.

## Files per 2.5D Split (`train/`, `val/`, `test_depth/`)

- `images/<id>.png`: `96×96` `uint8` grayscale image (`ov02a10` Bayer noise + optional warm LED gain / blur).
- `depth_mm/<id>.png`: `96×96` `uint16` metric depth in millimeters (`0..65535`).
- `manifest.jsonl`: Per-sample JSON lines (`id`, `scenario`, `lighting`, `person_present`, `zone`, `min_person_depth_m`, `mean_depth_m`, `mean_luma`, `bbox_norm`, `image_path`, `depth_path`).
- `depth_targets.npz`: Ready-to-train NumPy arrays:
  - `images`: `(N, 96, 96)` `uint8`
  - `person_present`: `(N,)` `uint8` (`0` = empty, `1` = person present)
  - `zone_id`: `(N,)` `uint8` (`0=empty`, `1=near <0.85m`, `2=mid 0.85–2.0m`, `3=far >2.0m`)
  - `min_person_depth_m`: `(N,)` `float32` (`0.0` when empty)
  - `mean_depth_m`: `(N,)` `float32`
  - `coarse_depth_12x12`: `(N, 12, 12)` `float32` (ideal for a lightweight VP6 MobileNetV1 auxiliary depth head!)

## Quick PyTorch / TFLite Load Snippet

```python
import numpy as np
data = np.load("datasets/presence_synth/train/depth_targets.npz")
x = data["images"]               # (600, 96, 96) uint8
y_pres = data["person_present"]  # (600,)
y_zone = data["zone_id"]         # (600,) 4-class near/mid/far/empty
y_d12 = data["coarse_depth_12x12"]  # (600, 12, 12) metric depth in meters
```

> **Sim-to-Real Note:** Pair these 900 synthetic 2.5D frames with real anonymized `1600×1200` frames from `ov02a10` pseudo-labeled on your Mac (Apple M6) using **Depth Anything V2 Small** for domain-adapted INT8 QAT fine-tuning before deploying to VP6 Core 1.
"""
    (out_dir / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-count", type=int, default=600)
    p.add_argument("--val-count", type=int, default=150)
    p.add_argument("--test-count", type=int, default=150)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    r_edge = generate_edge_real_suite(args.out_dir, rng)
    r_train = generate_25d_split(args.out_dir, "train", args.train_count, rng, include_bayer_bug_fraction=0.0)
    r_val = generate_25d_split(args.out_dir, "val", args.val_count, rng, include_bayer_bug_fraction=0.0)
    r_test = generate_25d_split(args.out_dir, "test_depth", args.test_count, rng, include_bayer_bug_fraction=0.0)

    counts = {
        "edge_real": len(r_edge),
        "train": len(r_train),
        "val": len(r_val),
        "test_depth": len(r_test),
    }
    write_dataset_readme(args.out_dir, counts)
    print(f"Generated dataset at {args.out_dir}: {counts}")


if __name__ == "__main__":
    main()
