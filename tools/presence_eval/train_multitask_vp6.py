#!/usr/bin/env python3
"""Train & quantize VP6SpatialDepthNet (96x96 -> 12x12x5 INT8) on Apple Silicon MPS.

Outputs into datasets/presence_synth/:
  - vp6_multitask_model.json + vp6_multitask_weights.bin (zero-dependency VP6 bundle)
  - vp6_multitask_int8.npz (NumPy reference & test predictions)
  - multitask_preds.png (visual ground-truth vs INT8 quantized prediction sheet)
"""
from __future__ import annotations

import array
import json
import math
from pathlib import Path
import struct
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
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


class SynthPresenceDepthDataset(Dataset):
    def __init__(self, split_dir: Path, augment: bool = False, seed: int = 42) -> None:
        d = np.load(split_dir / "depth_targets.npz")
        self.images = d["images"]              # (N, 96, 96) uint8
        self.present = d["person_present"]     # (N,) uint8
        self.zone_id = d["zone_id"]            # (N,) uint8
        self.min_depth = d["min_person_depth_m"]
        self.coarse_depth = d["coarse_depth_12x12"]  # (N, 12, 12) float32
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        img = self.images[idx].astype(np.float32)
        dep = self.coarse_depth[idx].astype(np.float32).copy()
        pres = int(self.present[idx])
        zone = int(self.zone_id[idx])

        if self.augment:
            if self.rng.random() < 0.5:
                img = img[:, ::-1].copy()
                dep = dep[:, ::-1].copy()
            # Brightness / contrast / high-gain noise augmentation to harden edge cases
            gain = float(self.rng.uniform(0.55, 1.45))
            bias = float(self.rng.uniform(-26.0, 26.0))
            noise_sig = float(self.rng.uniform(0.0, 5.5))
            img = np.clip(img * gain + bias + self.rng.normal(0.0, noise_sig, img.shape), 0.0, 255.0)

        # Quantize-exact uint8 -> int8 normalization in [-1.0, +127/128]
        q_in = np.clip(np.rint(img) - 128.0, -128.0, 127.0) / 128.0
        x = torch.from_numpy(q_in.astype(np.float32)).unsqueeze(0)  # (1, 96, 96)
        return (
            x,
            torch.tensor(pres, dtype=torch.float32),
            torch.tensor(zone, dtype=torch.long),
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
        x = F.relu6(self.bn1(self.dw(x)))
        x = F.relu6(self.bn2(self.pw(x)))
        return x


class VP6SpatialDepthNet(nn.Module):
    """Pure CONV2D + DEPTHWISE_CONV2D + 1x1 PW network (100% VP6 EXEC_GRAPH native)."""

    def __init__(self) -> None:
        super().__init__()
        self.stem_conv = nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(16)
        self.b1 = DSBlock(16, 32, stride=2)
        self.b2 = DSBlock(32, 32, stride=1)
        self.b3 = DSBlock(32, 64, stride=2)
        self.b4 = DSBlock(64, 64, stride=1)
        self.b5 = DSBlock(64, 64, stride=1)
        # 12x12x64 -> 12x12x5:
        #   ch 0: presence logit (spatial saliency; global avg = presence logit)
        #   ch 1..3: distance zone logits (near, mid, far)
        #   ch 4: depth normalized in [0, 5.0m]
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
    """Fold BatchNorm2d into Conv2d float weights/biases exactly."""
    w = conv.weight.detach().cpu().numpy().copy()  # (out_c, in_c/g, kh, kw)
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    eps = bn.eps
    std = np.sqrt(var + eps)
    scale = gamma / std
    b = beta - mean * scale
    if conv.bias is not None:
        b = b + conv.bias.detach().cpu().numpy() * scale
    w_folded = w * scale[:, None, None, None]
    return w_folded.astype(np.float32), b.astype(np.float32)


def _decode_preds(out_12x12x5: np.ndarray) -> tuple[float, int, float, np.ndarray]:
    """Decode (12, 12, 5) floats -> (pres_prob, zone_id, est_min_depth_m, depth_grid)."""
    pres_map = out_12x12x5[:, :, 0]
    zone_map = out_12x12x5[:, :, 1:4]  # near, mid, far logits
    dep_grid = np.clip(out_12x12x5[:, :, 4], 0.25, 4.6)

    # Presence: top-k spatial pool (captures small/partial people better than flat global average)
    flat_p = np.sort(pres_map.reshape(-1))[::-1]
    pres_logit = float(0.6 * flat_p[:8].mean() + 0.4 * flat_p.mean())
    pres_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, pres_logit))))

    if pres_prob < 0.50:
        return pres_prob, 0, 0.0, dep_grid

    # Weight zone logits by foreground saliency exp weights across 12x12 cells
    w_cells = 1.0 / (1.0 + np.exp(-np.clip(pres_map, -12.0, 12.0)))
    w_sum = float(w_cells.sum()) + 1e-6
    z_logits = (zone_map * w_cells[:, :, None]).sum(axis=(0, 1)) / w_sum
    zone_id = int(np.argmax(z_logits)) + 1  # 1=near, 2=mid, 3=far

    # Estimate nearest-person depth from salient foreground cells
    top_k_idx = np.argsort(pres_map.reshape(-1))[-8:]
    est_min_d = float(np.percentile(dep_grid.reshape(-1)[top_k_idx], 20))
    return pres_prob, zone_id, est_min_d, dep_grid


def export_and_eval_int8(
    model: VP6SpatialDepthNet,
    val_ds: SynthPresenceDepthDataset,
    test_ds: SynthPresenceDepthDataset,
) -> dict[str, object]:
    """Fold BN, quantize strictly per-channel INT8 for VP6 EXEC_GRAPH, and verify accuracy."""
    model_cpu = model.to("cpu").eval()

    # Build linear op specs: (name, op_type, w_nchw, bias, is_relu6)
    layers_raw: list[tuple[str, str, np.ndarray, np.ndarray, bool, int]] = []
    w0, b0 = _fold_bn(model_cpu.stem_conv, model_cpu.stem_bn)
    layers_raw.append(("stem", "CONV", w0, b0, True, 2))
    for idx, blk in enumerate([model_cpu.b1, model_cpu.b2, model_cpu.b3, model_cpu.b4, model_cpu.b5], start=1):
        stride = blk.dw.stride[0]
        wd, bd = _fold_bn(blk.dw, blk.bn1)
        wp, bp = _fold_bn(blk.pw, blk.bn2)
        layers_raw.append((f"b{idx}_dw", "DW", wd, bd, True, stride))
        layers_raw.append((f"b{idx}_pw", "PW", wp, bp, True, 1))
    wh = model_cpu.head.weight.detach().cpu().numpy().astype(np.float32)
    bh = model_cpu.head.bias.detach().cpu().numpy().astype(np.float32)
    layers_raw.append(("head", "PW", wh, bh, False, 1))

    # Calibrate head float range on val_ds so linear head output uses full [-128..127] range
    val_outs = []
    with torch.no_grad():
        for i in range(len(val_ds)):
            x, _, _, _ = val_ds[i]
            val_outs.append(model_cpu(x.unsqueeze(0)).squeeze(0).numpy())
    val_outs_arr = np.stack(val_outs, axis=0)
    head_max = max(6.0, float(np.percentile(np.abs(val_outs_arr), 99.8)) * 1.12)

    in_scale = 1.0 / 128.0
    in_zp = 0
    weights_blob = bytearray()
    steps_meta: list[dict[str, object]] = []
    sim_steps: list[dict[str, object]] = []

    def _append_aligned(data: bytes) -> int:
        while len(weights_blob) & 3:
            weights_blob.append(0)
        off = len(weights_blob)
        weights_blob.extend(data)
        return off

    cur_h, cur_w = 96, 96
    cur_slot = 0

    for idx, (lname, ltype, w_nchw, bias_f, is_relu6, stride) in enumerate(layers_raw):
        out_c = w_nchw.shape[0]
        if ltype == "DW":
            in_c = out_c
            kh, kw = w_nchw.shape[2], w_nchw.shape[3]
        else:
            in_c = w_nchw.shape[1]
            kh, kw = w_nchw.shape[2], w_nchw.shape[3]

        out_h = (cur_h + stride - 1) // stride
        out_w = (cur_w + stride - 1) // stride

        if is_relu6:
            out_scale = 6.0 / 255.0
            out_zp = -128
            act_min, act_max = -128, 127
        else:
            out_scale = head_max / 127.0
            out_zp = 0
            act_min, act_max = -128, 127

        # Symmetric per-channel INT8 weight quantization
        w_scales = np.empty(out_c, dtype=np.float32)
        w_q = np.empty_like(w_nchw, dtype=np.int8)
        for ch in range(out_c):
            mx = float(np.abs(w_nchw[ch]).max())
            ws = (mx / 127.0) if mx > 1e-8 else 1e-6
            w_scales[ch] = ws
            w_q[ch] = np.clip(np.rint(w_nchw[ch] / ws), -127, 127).astype(np.int8)

        # Quantize bias into int32 scale = in_scale * w_scales[ch]
        bias_q = np.empty(out_c, dtype=np.int32)
        qparams = array.array("i")
        mults_np = np.empty(out_c, dtype=np.int32)
        rshifts_np = np.empty(out_c, dtype=np.int32)
        for ch in range(out_c):
            b_scale = in_scale * float(w_scales[ch])
            bias_q[ch] = int(np.rint(bias_f[ch] / b_scale))
            qm, rs = _quantize_multiplier(b_scale / out_scale)
            qparams.append(qm)
            qparams.append(rs)
            mults_np[ch] = qm
            rshifts_np[ch] = rs

        # Layout weights for VP6 ops.c:
        #   PW (1x1): [in_c, out_c] -> GEMM_I8
        #   DW (3x3): [1, kh, kw, out_c] -> DEPTHWISE_CONV2D_I8
        #   CONV (3x3): [out_c, kh, kw, in_c] -> CONV2D_I8
        if ltype == "PW":
            # w_q is (out_c, in_c, 1, 1) -> (in_c, out_c)
            w_vp6 = np.ascontiguousarray(w_q[:, :, 0, 0].T, dtype=np.int8)
            w_sim = w_vp6
        elif ltype == "DW":
            # w_q is (out_c, 1, kh, kw) -> (kh, kw, out_c)
            w_nhwc = np.ascontiguousarray(np.transpose(w_q[:, 0, :, :], (1, 2, 0)), dtype=np.int8)
            w_vp6 = w_nhwc
            w_sim = w_nhwc.reshape(kh * kw, out_c)
        else:
            # w_q is (out_c, in_c, kh, kw) -> (out_c, kh, kw, in_c)
            w_nhwc = np.ascontiguousarray(np.transpose(w_q, (0, 2, 3, 1)), dtype=np.int8)
            w_vp6 = w_nhwc
            w_sim = w_nhwc.reshape(out_c, kh * kw * in_c).T.copy()

        flt_off = _append_aligned(w_vp6.tobytes())
        bias_off = _append_aligned(bias_q.tobytes())
        qp_off = _append_aligned(qparams.tobytes())

        pad_top = max(0, (out_h - 1) * stride + kh - cur_h) // 2 if kh > 1 else 0
        pad_left = max(0, (out_w - 1) * stride + kw - cur_w) // 2 if kw > 1 else 0
        pad_bottom = max(0, (out_h - 1) * stride + kh - cur_h - pad_top) if kh > 1 else 0
        pad_right = max(0, (out_w - 1) * stride + kw - cur_w - pad_left) if kw > 1 else 0

        out_slot = 1 - cur_slot
        steps_meta.append({
            "name": lname,
            "op": ltype,
            "in_slot": cur_slot,
            "out_slot": out_slot,
            "in_h": cur_h, "in_w": cur_w, "in_c": in_c,
            "out_h": out_h, "out_w": out_w, "out_c": out_c,
            "kh": kh, "kw": kw, "stride": stride,
            "pad_top": pad_top, "pad_left": pad_left,
            "zp_in": in_zp, "zp_filt": 0, "zp_out": out_zp,
            "act_min": act_min, "act_max": act_max,
            "flt_off": flt_off, "bias_off": bias_off, "qp_off": qp_off,
        })
        sim_steps.append({
            "op": ltype,
            "in_hwc": (cur_h, cur_w, in_c),
            "out_hwc": (out_h, out_w, out_c),
            "kh": kh, "kw": kw, "sh": stride, "sw": stride,
            "pads": (pad_top, pad_bottom, pad_left, pad_right),
            "in_zp": in_zp, "out_zp": out_zp,
            "act_min": act_min, "act_max": act_max,
            "flt": w_sim, "bias": bias_q, "mults": mults_np, "rshifts": rshifts_np,
        })

        cur_h, cur_w = out_h, out_w
        cur_slot = out_slot
        in_scale = out_scale
        in_zp = out_zp

    def _run_int8_sim(img_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = (np.clip(img_u8.astype(np.int32) - 128, -128, 127)).astype(np.int8).reshape(1, 96, 96, 1)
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
                patches = xp_sub.reshape(oh * ow, ic)
                acc = (patches @ s["flt"].astype(np.int32)).astype(np.int32)  # type: ignore[union-attr]
            else:
                wins = np.lib.stride_tricks.sliding_window_view(xp_sub, (kh, kw), axis=(0, 1))
                wins = np.transpose(wins[::sh, ::sw], (0, 1, 3, 4, 2))
                if s["op"] == "DW":
                    patches = wins.reshape(oh * ow, kh * kw, oc)
                    acc = np.einsum("pkc,kc->pc", patches, s["flt"].astype(np.int32), optimize=True).astype(np.int32)  # type: ignore[union-attr]
                else:
                    patches = wins.reshape(oh * ow, kh * kw * ic)
                    acc = (patches @ s["flt"].astype(np.int32)).astype(np.int32)  # type: ignore[union-attr]
            acc += s["bias"].astype(np.int32)[None, :]  # type: ignore[union-attr]
            x = _requant_i32_to_i8_vec(
                acc, s["mults"], s["rshifts"],  # type: ignore[arg-type]
                int(s["out_zp"]), int(s["act_min"]), int(s["act_max"]),  # type: ignore[arg-type]
            ).reshape(1, oh, ow, oc)
        q_out = x.reshape(12, 12, 5)
        f_out = (q_out.astype(np.float32) - out_zp) * out_scale
        return q_out, f_out

    # Save bundle JSON + binary weights for zero-dependency VP6 Silicon Runner
    bundle = {
        "model_name": "VP6SpatialDepthNet",
        "in_shape": [96, 96, 1],
        "out_shape": [12, 12, 5],
        "out_slot": cur_slot,
        "out_scale": out_scale,
        "out_zp": out_zp,
        "max_act_bytes": 48 * 48 * 16,
        "steps": steps_meta,
    }
    (DATASET_DIR / "vp6_multitask_model.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    (DATASET_DIR / "vp6_multitask_weights.bin").write_bytes(bytes(weights_blob))

    # Evaluate quantized INT8 model on held-out test_depth/
    td_np = np.load(DATASET_DIR / "test_depth" / "depth_targets.npz")
    imgs_t = td_np["images"]
    pres_gt = td_np["person_present"]
    zone_gt = td_np["zone_id"]
    min_d_gt = td_np["min_person_depth_m"]
    c12_gt = td_np["coarse_depth_12x12"]

    tp = fp = fn = tn = 0
    zone_ok = 0
    cell_maes: list[float] = []
    person_d_errs: list[float] = []
    ref_samples_q = []
    ref_inputs_u8 = []

    vis_picks: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
    wanted_zones = [1, 2, 3, 0, 1, 2]
    picked_idx: set[int] = set()

    for i in range(len(imgs_t)):
        q_out, f_out = _run_int8_sim(imgs_t[i])
        if i < 5:
            ref_inputs_u8.append(imgs_t[i])
            ref_samples_q.append(q_out)
        prob, pred_z, est_d, dgrid = _decode_preds(f_out)
        pred_p = 1 if prob >= 0.50 else 0
        gt_p = int(pres_gt[i])
        if pred_p == 1 and gt_p == 1:
            tp += 1
        elif pred_p == 1 and gt_p == 0:
            fp += 1
        elif pred_p == 0 and gt_p == 1:
            fn += 1
        else:
            tn += 1
        if pred_z == int(zone_gt[i]):
            zone_ok += 1
        cell_maes.append(float(np.abs(dgrid - c12_gt[i]).mean()))
        if gt_p == 1:
            person_d_errs.append(abs(est_d - float(min_d_gt[i])))

        if len(vis_picks) < 6:
            tz = wanted_zones[len(vis_picks)]
            if int(zone_gt[i]) == tz and i not in picked_idx:
                picked_idx.add(i)
                cap = f"gt={ZONE_NAMES[tz]}({min_d_gt[i]:.2f}m) pr={ZONE_NAMES[pred_z]}({est_d:.2f}m)"
                vis_picks.append((imgs_t[i], c12_gt[i], dgrid, cap))

    # Save exact INT8 reference tensors for Silicon vs Sim bit-exactness test on ha
    np.savez_compressed(
        DATASET_DIR / "vp6_multitask_int8.npz",
        ref_inputs_u8=np.stack(ref_inputs_u8, axis=0),
        ref_outputs_q=np.stack(ref_samples_q, axis=0),
    )

    # Render prediction comparison contact sheet
    def _d2rgb(d: np.ndarray) -> np.ndarray:
        dn = np.clip(d / 4.4, 0.0, 1.0)
        cl = 1.0 - dn
        r = np.clip(255.0 * np.power(cl, 0.75) * 1.15, 0, 255)
        g = np.clip(255.0 * np.power(cl, 1.65), 0, 255)
        b = np.clip(255.0 * (0.25 + 0.75 * dn) * (1.0 - 0.5 * cl), 0, 255)
        return np.stack([r, g, b], axis=-1).astype(np.uint8)

    pw, ph = 320, 126
    sheet = Image.new("RGB", (2 * pw + 16, 3 * ph + 38), (18, 20, 28))
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 10), "VP6SpatialDepthNet INT8: Input (96x96) | GT Depth (12x12) | INT8 Pred Depth (12x12)", fill=(235, 240, 250))
    for k, (im_g, gt_d, pr_d, cap) in enumerate(vis_picks):
        r_i, c_i = k // 2, k % 2
        x0 = 8 + c_i * pw
        y0 = 32 + r_i * ph
        sheet.paste(Image.fromarray(im_g, mode="L").convert("RGB"), (x0 + 4, y0 + 4))
        gt_big = Image.fromarray(_d2rgb(gt_d), mode="RGB").resize((96, 96), Image.Resampling.NEAREST)
        pr_big = Image.fromarray(_d2rgb(pr_d), mode="RGB").resize((96, 96), Image.Resampling.NEAREST)
        sheet.paste(gt_big, (x0 + 106, y0 + 4))
        sheet.paste(pr_big, (x0 + 208, y0 + 4))
        dr.text((x0 + 6, y0 + 104), cap, fill=(140, 240, 185))
    sheet.save(DATASET_DIR / "multitask_preds.png")

    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * recall / max(1e-6, prec + recall)
    return {
        "presence_recall": round(recall, 4),
        "presence_fpr": round(fpr, 4),
        "presence_f1": round(f1, 4),
        "zone_accuracy_4cls": round(zone_ok / max(1, len(imgs_t)), 4),
        "coarse_depth_mae_m": round(float(np.mean(cell_maes)), 4),
        "person_min_depth_mae_m": round(float(np.mean(person_d_errs)), 4),
        "weights_bytes": len(weights_blob),
        "num_steps": len(steps_meta),
    }


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(42)

    train_ds = SynthPresenceDepthDataset(DATASET_DIR / "train", augment=True, seed=42)
    val_ds = SynthPresenceDepthDataset(DATASET_DIR / "val", augment=False, seed=43)
    test_ds = SynthPresenceDepthDataset(DATASET_DIR / "test_depth", augment=False, seed=44)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    model = VP6SpatialDepthNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for x, y_pres, y_zone, y_dep in train_loader:
            x = x.to(device)
            y_pres = y_pres.to(device)
            y_zone = y_zone.to(device)
            y_dep = y_dep.to(device)

            out = model(x)  # (B, 5, 12, 12)
            pres_map = out[:, 0, :, :]  # (B, 12, 12)
            top8, _ = torch.topk(pres_map.flatten(1), 8, dim=1)
            pres_logit = 0.6 * top8.mean(dim=1) + 0.4 * pres_map.mean(dim=(1, 2))
            loss_pres = F.binary_cross_entropy_with_logits(pres_logit, y_pres)

            # Foreground-weighted zone loss (only on positive samples, classes 0..2 -> near/mid/far)
            pos_mask = y_pres > 0.5
            if pos_mask.any():
                w_cells = torch.sigmoid(pres_map[pos_mask]).detach()
                w_norm = w_cells / (w_cells.sum(dim=(1, 2), keepdim=True) + 1e-5)
                z_logits = (out[pos_mask, 1:4, :, :] * w_norm.unsqueeze(1)).sum(dim=(2, 3))
                loss_zone = F.cross_entropy(z_logits, y_zone[pos_mask] - 1)
            else:
                loss_zone = torch.tensor(0.0, device=device)

            loss_dep = F.smooth_l1_loss(out[:, 4, :, :].contiguous(), y_dep, beta=0.25)
            loss = 1.2 * loss_pres + 1.0 * loss_zone + 1.5 * loss_dep

            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * x.size(0)
        sched.step()
        if ep in (1, 15, 30, epochs):
            print(f"Epoch {ep:2d}/{epochs} loss={tot_loss / len(train_ds):.4f}")

    train_s = time.monotonic() - t0
    metrics = export_and_eval_int8(model, val_ds, test_ds)
    metrics["train_time_s"] = round(train_s, 2)
    (DATASET_DIR / "multitask_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("INT8 MultiTask Test Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
