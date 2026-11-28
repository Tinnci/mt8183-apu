#!/usr/bin/env python3
"""Train & quantize RGB VP6SpatialDepthNetRGB (96x96x3 -> 12x12x5 INT8) on Apple Silicon MPS.

Combines real 10-bit ov02a10 bedroom RGB backgrounds with color+depth composited humans,
trains on MPS, quantizes strictly per-channel INT8 for VP6 EXEC_GRAPH, and evaluates both
synthetic+real held-out accuracy and real empty-room false-positive rate.
"""
from __future__ import annotations

import array
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from tflite_int8_sim import _requant_i32_to_i8_vec

DATASET_DIR = Path(__file__).resolve().parents[2] / "datasets" / "presence_synth"
ZONE_NAMES = ("empty", "near", "mid", "far")


def _quantize_multiplier(real_mult: float) -> tuple[int, int]:
    if real_mult <= 0.0:
        return 0, 0
    m, exp = math.frexp(real_mult)
    q = int(round(m * (1 << 31)))
    if q == (1 << 31):
        q >>= 1
        exp += 1
    return q, -exp


def _load_real_bgs() -> np.ndarray:
    raw = (DATASET_DIR / "real_bg_rgb96.raw").read_bytes()
    n = len(raw) // (96 * 96 * 3)
    return np.frombuffer(raw[: n * 96 * 96 * 3], dtype=np.uint8).reshape(n, 96, 96, 3).copy()


def _synth_bg_and_depth(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float32)
    wall_col = rng.uniform([110, 108, 102], [195, 190, 182], size=3)
    bg = np.broadcast_to(wall_col[None, None, :], (96, 96, 3)).copy()
    bg *= (1.0 - 0.14 * np.abs(xx - 48.0) / 48.0)[:, :, None]
    floor_y = rng.integers(58, 72)
    bg[floor_y:, :, :] *= rng.uniform(0.65, 0.85)
    depth = np.where(yy < floor_y, rng.uniform(3.4, 4.4), 1.6 + 2.4 * ((96.0 - yy) / max(1.0, 96.0 - floor_y)))
    # Optional bright window or lamp distractor
    if rng.random() < 0.5:
        wx0 = int(rng.integers(5, 65))
        wy0 = int(rng.integers(5, 35))
        ww, wh = int(rng.integers(14, 28)), int(rng.integers(16, 32))
        bg[wy0 : min(96, wy0 + wh), wx0 : min(96, wx0 + ww)] = rng.uniform(190, 245, size=3)
    return np.clip(bg, 0, 255).astype(np.uint8), depth.astype(np.float32)


def _sample_real_bg(real_bgs: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    img = real_bgs[int(rng.integers(0, len(real_bgs)))].copy()
    if rng.random() < 0.5:
        img = img[:, ::-1, :].copy()
    # Slight random scale/shift jitter
    if rng.random() < 0.7:
        crop = int(rng.integers(80, 95))
        x0 = int(rng.integers(0, 96 - crop + 1))
        y0 = int(rng.integers(0, 96 - crop + 1))
        pil = Image.fromarray(img[y0 : y0 + crop, x0 : x0 + crop], mode="RGB")
        img = np.asarray(pil.resize((96, 96), Image.Resampling.BILINEAR), dtype=np.uint8)
    gain = float(rng.uniform(0.75, 1.25))
    bias = float(rng.uniform(-16.0, 16.0))
    img = np.clip(img.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    yy = np.mgrid[0:96, 0:96][0].astype(np.float32)
    depth = np.clip(3.9 - 1.2 * (yy / 95.0), 2.4, 4.3).astype(np.float32)
    return img, depth


def _composite_person(
    bg: np.ndarray, depth: np.ndarray, dist_m: float, rng: np.random.Generator, low_light: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    img = bg.astype(np.float32).copy()
    dep = depth.copy()
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float32)

    scale = np.clip(1.05 / max(0.35, dist_m), 0.25, 2.2)
    h_rad = 10.5 * scale
    cx = float(rng.uniform(16.0, 80.0))
    cy = float(rng.uniform(22.0, 62.0))
    # Edge-case half-out-of-frame cropping occasionally
    if rng.random() < 0.22:
        cx = float(rng.choice([rng.uniform(4.0, 14.0), rng.uniform(82.0, 92.0)]))

    skin = rng.uniform([165, 118, 92], [232, 184, 150])
    shirt = rng.uniform([35, 35, 45], [220, 210, 200])
    hair = rng.uniform([22, 18, 16], [68, 48, 36])

    # Torso ellipse
    t_rx, t_ry = h_rad * 1.45, h_rad * 2.25
    t_cy = cy + h_rad * 2.35
    torso_m = (((xx - cx) / max(2.0, t_rx)) ** 2 + ((yy - t_cy) / max(2.0, t_ry)) ** 2) <= 1.0
    if torso_m.any():
        shade = np.clip(0.82 + 0.28 * (1.0 - np.abs(xx - cx) / max(2.0, t_rx)), 0.5, 1.15)
        img[torso_m] = np.clip(shirt[None, :] * shade[torso_m][:, None], 0, 255)
        dep[torso_m] = np.minimum(dep[torso_m], dist_m + 0.04)

    # Head oval + hair
    h_cy = cy
    head_r2 = ((xx - cx) / max(2.0, h_rad * 0.88)) ** 2 + ((yy - h_cy) / max(2.0, h_rad)) ** 2
    head_m = head_r2 <= 1.0
    if head_m.any():
        shade = np.clip(0.80 + 0.26 * (1.0 - np.sqrt(np.maximum(0.0, head_r2))), 0.55, 1.12)
        img[head_m] = np.clip(skin[None, :] * shade[head_m][:, None], 0, 255)
        hair_m = head_m & (yy < (h_cy - h_rad * 0.25))
        img[hair_m] = hair
        dep[head_m] = np.minimum(dep[head_m], dist_m)

    if low_light:
        img *= float(rng.uniform(0.35, 0.60))

    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="RGB")
    if rng.random() < 0.45:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.8))))
    out = np.asarray(pil, dtype=np.float32)
    noise = float(rng.uniform(0.5, 4.5))
    out = np.clip(out + rng.normal(0.0, noise, out.shape), 0, 255).astype(np.uint8)
    return out, dep.astype(np.float32)


def generate_split(n: int, seed: int, real_bgs: np.ndarray) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    imgs = np.empty((n, 96, 96, 3), dtype=np.uint8)
    pres = np.zeros(n, dtype=np.uint8)
    zones = np.zeros(n, dtype=np.uint8)
    min_d = np.zeros(n, dtype=np.float32)
    c12 = np.empty((n, 12, 12), dtype=np.float32)

    for i in range(n):
        use_real = (rng.random() < 0.60)
        bg, dep = _sample_real_bg(real_bgs, rng) if use_real else _synth_bg_and_depth(rng)
        if rng.random() < 0.42:
            img = bg
            pres[i] = 0
            zones[i] = 0
            min_d[i] = 0.0
        else:
            z_pick = int(rng.choice([1, 2, 3], p=[0.38, 0.34, 0.28]))
            if z_pick == 1:
                dm = float(rng.uniform(0.38, 0.96))
            elif z_pick == 2:
                dm = float(rng.uniform(1.02, 1.96))
            else:
                dm = float(rng.uniform(2.04, 3.55))
            img, dep = _composite_person(bg, dep, dm, rng, low_light=(rng.random() < 0.20))
            pres[i] = 1
            zones[i] = z_pick
            min_d[i] = dm

        imgs[i] = img
        # Downsample 96x96 depth -> 12x12 coarse grid (min foreground / mean per 8x8 cell)
        c12[i] = dep.reshape(12, 8, 12, 8).min(axis=(1, 3))
    return {"images": imgs, "present": pres, "zone": zones, "min_d": min_d, "c12": c12}


class RGBPresenceDataset(Dataset):
    def __init__(self, split: dict[str, np.ndarray], augment: bool = False, seed: int = 42) -> None:
        self.images = split["images"]
        self.present = split["present"]
        self.zone = split["zone"]
        self.c12 = split["c12"]
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        img = self.images[idx].astype(np.float32)
        dep = self.c12[idx].astype(np.float32).copy()
        if self.augment and self.rng.random() < 0.5:
            img = img[:, ::-1, :].copy()
            dep = dep[:, ::-1].copy()
        q_in = np.clip(np.rint(img) - 128.0, -128.0, 127.0) / 128.0
        x = torch.from_numpy(np.transpose(q_in, (2, 0, 1)).astype(np.float32))
        return (
            x,
            torch.tensor(int(self.present[idx]), dtype=torch.float32),
            torch.tensor(int(self.zone[idx]), dtype=torch.long),
            torch.from_numpy(dep),
        )


class DSBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False)
        self.bn1 = nn.BatchNorm2d(in_c)
        self.pw = nn.Conv2d(in_c, out_c, 1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu6(self.bn2(self.pw(F.relu6(self.bn1(self.dw(x))))))


class VP6SpatialDepthNetRGB(nn.Module):
    """96x96x3 -> 12x12x5 multi-task network (100% VP6 EXEC_GRAPH native)."""

    def __init__(self) -> None:
        super().__init__()
        self.stem_conv = nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(16)
        self.b1 = DSBlock(16, 32, stride=2)
        self.b2 = DSBlock(32, 32, stride=1)
        self.b3 = DSBlock(32, 64, stride=2)
        self.b4 = DSBlock(64, 64, stride=1)
        self.b5 = DSBlock(64, 64, stride=1)
        self.head = nn.Conv2d(64, 5, 1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu6(self.stem_bn(self.stem_conv(x)))
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        x = self.b5(x)
        return self.head(x)


def _fold_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().copy()
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    scale = gamma / np.sqrt(var + bn.eps)
    b = beta - mean * scale
    if conv.bias is not None:
        b = b + conv.bias.detach().cpu().numpy() * scale
    return (w * scale[:, None, None, None]).astype(np.float32), b.astype(np.float32)


def _decode_preds(out_12x12x5: np.ndarray) -> tuple[float, int, float, np.ndarray]:
    pres_map = out_12x12x5[:, :, 0]
    zone_map = out_12x12x5[:, :, 1:4]
    dep_grid = np.clip(out_12x12x5[:, :, 4], 0.25, 4.6)

    flat_p = np.sort(pres_map.reshape(-1))[::-1]
    pres_logit = float(0.6 * flat_p[:8].mean() + 0.4 * flat_p.mean())
    pres_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, pres_logit))))
    if pres_prob < 0.50:
        return pres_prob, 0, 0.0, dep_grid

    w_cells = 1.0 / (1.0 + np.exp(-np.clip(pres_map, -12.0, 12.0)))
    z_logits = (zone_map * w_cells[:, :, None]).sum(axis=(0, 1)) / (float(w_cells.sum()) + 1e-6)
    zone_id = int(np.argmax(z_logits)) + 1
    top_k_idx = np.argsort(pres_map.reshape(-1))[-8:]
    est_min_d = float(np.percentile(dep_grid.reshape(-1)[top_k_idx], 20))
    return pres_prob, zone_id, est_min_d, dep_grid


def export_and_eval(
    model: VP6SpatialDepthNetRGB,
    val_ds: RGBPresenceDataset,
    test_split: dict[str, np.ndarray],
    real_bgs: np.ndarray,
) -> dict[str, object]:
    model_cpu = model.to("cpu").eval()
    layers_raw: list[tuple[str, str, np.ndarray, np.ndarray, bool, int]] = []
    w0, b0 = _fold_bn(model_cpu.stem_conv, model_cpu.stem_bn)
    layers_raw.append(("stem", "CONV", w0, b0, True, 2))
    for idx, blk in enumerate([model_cpu.b1, model_cpu.b2, model_cpu.b3, model_cpu.b4, model_cpu.b5], start=1):
        stride = blk.dw.stride[0]
        wd, bd = _fold_bn(blk.dw, blk.bn1)
        wp, bp = _fold_bn(blk.pw, blk.bn2)
        layers_raw.append((f"b{idx}_dw", "DW", wd, bd, True, stride))
        layers_raw.append((f"b{idx}_pw", "PW", wp, bp, True, 1))
    layers_raw.append((
        "head", "PW",
        model_cpu.head.weight.detach().cpu().numpy().astype(np.float32),
        model_cpu.head.bias.detach().cpu().numpy().astype(np.float32),
        False, 1,
    ))

    val_outs = []
    with torch.no_grad():
        for i in range(len(val_ds)):
            x, _, _, _ = val_ds[i]
            val_outs.append(model_cpu(x.unsqueeze(0)).squeeze(0).numpy())
    head_max = max(6.0, float(np.percentile(np.abs(np.stack(val_outs, 0)), 99.8)) * 1.12)

    in_scale, in_zp = 1.0 / 128.0, 0
    weights_blob = bytearray()
    steps_meta, sim_steps = [], []

    def _append_aligned(data: bytes) -> int:
        while len(weights_blob) & 3:
            weights_blob.append(0)
        off = len(weights_blob)
        weights_blob.extend(data)
        return off

    cur_h, cur_w, cur_slot = 96, 96, 0
    out_scale, out_zp = 1.0, 0

    for lname, ltype, w_nchw, bias_f, is_relu6, stride in layers_raw:
        out_c = w_nchw.shape[0]
        in_c = out_c if ltype == "DW" else w_nchw.shape[1]
        kh, kw = w_nchw.shape[2], w_nchw.shape[3]
        out_h = (cur_h + stride - 1) // stride
        out_w = (cur_w + stride - 1) // stride

        if is_relu6:
            out_scale, out_zp, act_min, act_max = 6.0 / 255.0, -128, -128, 127
        else:
            out_scale, out_zp, act_min, act_max = head_max / 127.0, 0, -128, 127

        w_scales = np.empty(out_c, dtype=np.float32)
        w_q = np.empty_like(w_nchw, dtype=np.int8)
        for ch in range(out_c):
            mx = float(np.abs(w_nchw[ch]).max())
            ws = (mx / 127.0) if mx > 1e-8 else 1e-6
            w_scales[ch] = ws
            w_q[ch] = np.clip(np.rint(w_nchw[ch] / ws), -127, 127).astype(np.int8)

        bias_q = np.empty(out_c, dtype=np.int32)
        qparams = array.array("i")
        mults_np = np.empty(out_c, dtype=np.int32)
        rshifts_np = np.empty(out_c, dtype=np.int32)
        for ch in range(out_c):
            b_sc = in_scale * float(w_scales[ch])
            bias_q[ch] = int(np.rint(bias_f[ch] / b_sc))
            qm, rs = _quantize_multiplier(b_sc / out_scale)
            qparams.append(qm)
            qparams.append(rs)
            mults_np[ch], rshifts_np[ch] = qm, rs

        if ltype == "PW":
            w_vp6 = np.ascontiguousarray(w_q[:, :, 0, 0].T, dtype=np.int8)
            w_sim = w_vp6
        elif ltype == "DW":
            w_nhwc = np.ascontiguousarray(np.transpose(w_q[:, 0, :, :], (1, 2, 0)), dtype=np.int8)
            w_vp6, w_sim = w_nhwc, w_nhwc.reshape(kh * kw, out_c)
        else:
            w_nhwc = np.ascontiguousarray(np.transpose(w_q, (0, 2, 3, 1)), dtype=np.int8)
            w_vp6, w_sim = w_nhwc, w_nhwc.reshape(out_c, kh * kw * in_c).T.copy()

        flt_off = _append_aligned(w_vp6.tobytes())
        bias_off = _append_aligned(bias_q.tobytes())
        qp_off = _append_aligned(qparams.tobytes())

        pad_top = max(0, (out_h - 1) * stride + kh - cur_h) // 2 if kh > 1 else 0
        pad_left = max(0, (out_w - 1) * stride + kw - cur_w) // 2 if kw > 1 else 0
        pad_bottom = max(0, (out_h - 1) * stride + kh - cur_h - pad_top) if kh > 1 else 0
        pad_right = max(0, (out_w - 1) * stride + kw - cur_w - pad_left) if kw > 1 else 0

        out_slot = 1 - cur_slot
        steps_meta.append({
            "name": lname, "op": ltype, "in_slot": cur_slot, "out_slot": out_slot,
            "in_h": cur_h, "in_w": cur_w, "in_c": in_c,
            "out_h": out_h, "out_w": out_w, "out_c": out_c,
            "kh": kh, "kw": kw, "stride": stride, "pad_top": pad_top, "pad_left": pad_left,
            "zp_in": in_zp, "zp_filt": 0, "zp_out": out_zp,
            "act_min": act_min, "act_max": act_max,
            "flt_off": flt_off, "bias_off": bias_off, "qp_off": qp_off,
        })
        sim_steps.append({
            "op": ltype, "in_hwc": (cur_h, cur_w, in_c), "out_hwc": (out_h, out_w, out_c),
            "kh": kh, "kw": kw, "sh": stride, "sw": stride,
            "pads": (pad_top, pad_bottom, pad_left, pad_right),
            "in_zp": in_zp, "out_zp": out_zp, "act_min": act_min, "act_max": act_max,
            "flt": w_sim, "bias": bias_q, "mults": mults_np, "rshifts": rshifts_np,
        })
        cur_h, cur_w, cur_slot = out_h, out_w, out_slot
        in_scale, in_zp = out_scale, out_zp

    def _run_int8_sim(img_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = (np.clip(img_u8.astype(np.int32) - 128, -128, 127)).astype(np.int8).reshape(1, 96, 96, 3)
        for s in sim_steps:
            ih, iw, ic = s["in_hwc"]  # type: ignore[misc]
            oh, ow, oc = s["out_hwc"]  # type: ignore[misc]
            kh, kw, sh, sw = int(s["kh"]), int(s["kw"]), int(s["sh"]), int(s["sw"])  # type: ignore[arg-type]
            pt, pb, pl, pr = s["pads"]  # type: ignore[misc]
            izp = int(s["in_zp"])  # type: ignore[arg-type]
            x3 = x.reshape(ih, iw, ic).astype(np.int32)
            xp = np.pad(x3, ((pt, pb), (pl, pr), (0, 0)), constant_values=izp) if (pt or pb or pl or pr) else x3
            xp_sub = xp - izp
            if kh == 1 and kw == 1 and sh == 1 and sw == 1:
                acc = (xp_sub.reshape(oh * ow, ic) @ s["flt"].astype(np.int32)).astype(np.int32)  # type: ignore[union-attr]
            else:
                wins = np.transpose(np.lib.stride_tricks.sliding_window_view(xp_sub, (kh, kw), axis=(0, 1))[::sh, ::sw], (0, 1, 3, 4, 2))
                if s["op"] == "DW":
                    acc = np.einsum("pkc,kc->pc", wins.reshape(oh * ow, kh * kw, oc), s["flt"].astype(np.int32), optimize=True).astype(np.int32)  # type: ignore[union-attr]
                else:
                    acc = (wins.reshape(oh * ow, kh * kw * ic) @ s["flt"].astype(np.int32)).astype(np.int32)  # type: ignore[union-attr]
            acc += s["bias"].astype(np.int32)[None, :]  # type: ignore[union-attr]
            x = _requant_i32_to_i8_vec(
                acc, s["mults"], s["rshifts"], int(s["out_zp"]), int(s["act_min"]), int(s["act_max"])  # type: ignore[arg-type]
            ).reshape(1, oh, ow, oc)
        q_out = x.reshape(12, 12, 5)
        return q_out, (q_out.astype(np.float32) - out_zp) * out_scale

    bundle = {
        "model_name": "VP6SpatialDepthNetRGB",
        "in_shape": [96, 96, 3],
        "out_shape": [12, 12, 5],
        "out_slot": cur_slot,
        "out_scale": out_scale,
        "out_zp": out_zp,
        "max_act_bytes": 48 * 48 * 16,
        "steps": steps_meta,
    }
    (DATASET_DIR / "vp6_multitask_rgb_model.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    (DATASET_DIR / "vp6_multitask_rgb_weights.bin").write_bytes(bytes(weights_blob))

    imgs_t = test_split["images"]
    pres_gt, zone_gt, min_d_gt, c12_gt = test_split["present"], test_split["zone"], test_split["min_d"], test_split["c12"]
    tp = fp = fn = tn = zone_ok = 0
    cell_maes, person_d_errs = [], []
    ref_in, ref_out = [], []
    vis_picks: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
    wanted = [1, 2, 3, 0, 1, 2]

    for i in range(len(imgs_t)):
        q_out, f_out = _run_int8_sim(imgs_t[i])
        if i < 5:
            ref_in.append(imgs_t[i])
            ref_out.append(q_out)
        prob, pred_z, est_d, dgrid = _decode_preds(f_out)
        pred_p, gt_p = (1 if prob >= 0.50 else 0), int(pres_gt[i])
        if pred_p == 1 and gt_p == 1: tp += 1
        elif pred_p == 1 and gt_p == 0: fp += 1
        elif pred_p == 0 and gt_p == 1: fn += 1
        else: tn += 1
        if pred_z == int(zone_gt[i]): zone_ok += 1
        cell_maes.append(float(np.abs(dgrid - c12_gt[i]).mean()))
        if gt_p == 1:
            person_d_errs.append(abs(est_d - float(min_d_gt[i])))
        if len(vis_picks) < 6 and int(zone_gt[i]) == wanted[len(vis_picks)]:
            cap = f"gt={ZONE_NAMES[int(zone_gt[i])]}({min_d_gt[i]:.2f}m) pr={ZONE_NAMES[pred_z]}({est_d:.2f}m)"
            vis_picks.append((imgs_t[i], c12_gt[i], dgrid, cap))

    (DATASET_DIR / "ref_rgb_inputs_u8.bin").write_bytes(np.ascontiguousarray(np.stack(ref_in, 0), dtype=np.uint8).tobytes())
    (DATASET_DIR / "ref_rgb_outputs_q.bin").write_bytes(np.ascontiguousarray(np.stack(ref_out, 0), dtype=np.int8).tobytes())

    real_probs = []
    for i in range(len(real_bgs)):
        _, f_out = _run_int8_sim(real_bgs[i])
        prob, _, _, _ = _decode_preds(f_out)
        real_probs.append(prob)

    def _d2rgb(d: np.ndarray) -> np.ndarray:
        dn = np.clip(d / 4.4, 0.0, 1.0)
        cl = 1.0 - dn
        return np.stack([
            np.clip(255.0 * np.power(cl, 0.75) * 1.15, 0, 255),
            np.clip(255.0 * np.power(cl, 1.65), 0, 255),
            np.clip(255.0 * (0.25 + 0.75 * dn) * (1.0 - 0.5 * cl), 0, 255),
        ], axis=-1).astype(np.uint8)

    pw, ph = 320, 126
    sheet = Image.new("RGB", (2 * pw + 16, 3 * ph + 38), (18, 20, 28))
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 10), "VP6SpatialDepthNetRGB INT8: RGB Input (96x96) | GT Depth (12x12) | INT8 Pred Depth (12x12)", fill=(235, 240, 250))
    for k, (im_rgb, gt_d, pr_d, cap) in enumerate(vis_picks):
        x0, y0 = 8 + (k % 2) * pw, 32 + (k // 2) * ph
        sheet.paste(Image.fromarray(im_rgb, mode="RGB"), (x0 + 4, y0 + 4))
        sheet.paste(Image.fromarray(_d2rgb(gt_d), mode="RGB").resize((96, 96), Image.Resampling.NEAREST), (x0 + 106, y0 + 4))
        sheet.paste(Image.fromarray(_d2rgb(pr_d), mode="RGB").resize((96, 96), Image.Resampling.NEAREST), (x0 + 208, y0 + 4))
        dr.text((x0 + 6, y0 + 104), cap, fill=(140, 240, 185))
    sheet.save(DATASET_DIR / "multitask_rgb_preds.png")

    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * rec / max(1e-6, prec + rec)
    return {
        "presence_recall": round(rec, 4),
        "presence_fpr": round(fpr, 4),
        "presence_f1": round(f1, 4),
        "zone_accuracy_4cls": round(zone_ok / max(1, len(imgs_t)), 4),
        "coarse_depth_mae_m": round(float(np.mean(cell_maes)), 4),
        "person_min_depth_mae_m": round(float(np.mean(person_d_errs)), 4),
        "real_empty_fpr": round(sum(1 for p in real_probs if p >= 0.50) / max(1, len(real_probs)), 4),
        "real_empty_max_prob": round(max(real_probs), 4),
        "weights_bytes": len(weights_blob),
        "num_steps": len(steps_meta),
    }


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(42)

    real_bgs = _load_real_bgs()
    train_sp = generate_split(1000, 101, real_bgs)
    val_sp = generate_split(200, 202, real_bgs)
    test_sp = generate_split(200, 303, real_bgs)

    train_loader = DataLoader(RGBPresenceDataset(train_sp, augment=True, seed=42), batch_size=32, shuffle=True)
    val_ds = RGBPresenceDataset(val_sp, augment=False, seed=43)

    model = VP6SpatialDepthNetRGB().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for x, y_p, y_z, y_d in train_loader:
            x, y_p, y_z, y_d = x.to(device), y_p.to(device), y_z.to(device), y_d.to(device)
            out = model(x)
            pmap = out[:, 0, :, :]
            top8, _ = torch.topk(pmap.flatten(1), 8, dim=1)
            plogit = 0.6 * top8.mean(dim=1) + 0.4 * pmap.mean(dim=(1, 2))
            loss_p = F.binary_cross_entropy_with_logits(plogit, y_p)
            pos = y_p > 0.5
            if pos.any():
                wc = torch.sigmoid(pmap[pos]).detach()
                wn = wc / (wc.sum(dim=(1, 2), keepdim=True) + 1e-5)
                zlog = (out[pos, 1:4, :, :] * wn.unsqueeze(1)).sum(dim=(2, 3))
                loss_z = F.cross_entropy(zlog, y_z[pos] - 1)
            else:
                loss_z = torch.tensor(0.0, device=device)
            loss_d = F.smooth_l1_loss(out[:, 4, :, :].contiguous(), y_d, beta=0.25)
            loss = 1.2 * loss_p + 1.0 * loss_z + 1.5 * loss_d
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item()) * x.size(0)
        sched.step()
        if ep in (1, 15, 30, epochs):
            print(f"Epoch {ep:2d}/{epochs} loss={tot / len(train_sp):.4f}")

    metrics = export_and_eval(model, val_ds, test_sp, real_bgs)
    metrics["train_time_s"] = round(time.monotonic() - t0, 2)
    (DATASET_DIR / "multitask_rgb_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("INT8 RGB MultiTask Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
