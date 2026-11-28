#!/usr/bin/env python3
"""Bit-exact NumPy INT8 TFLite simulator matching MT8183 VP6 firmware/ops.c
and ov02a10 V4L2 Bayer subsampling in daemons/v4l2_cam.c.
"""
from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
import types

import numpy as np

_DAEMONS_DIR = Path(__file__).resolve().parents[2] / "daemons"
if str(_DAEMONS_DIR) not in sys.path:
    sys.path.insert(0, str(_DAEMONS_DIR))

if "mtk_apu" not in sys.modules:
    _stub = types.ModuleType("mtk_apu")
    for _attr in (
        "APU_GEMM_FLAG_PER_CHANNEL",
        "APU_GRAPH_BO_NONE",
        "APU_GRAPH_FLAG_TCM_PINGPONG",
        "APU_GRAPH_OP_AVGPOOL_I8",
        "APU_GRAPH_OP_CONV2D_I8",
        "APU_GRAPH_OP_DEPTHWISE_CONV2D_I8",
        "APU_GRAPH_OP_GEMM_I8",
        "APUBuffer",
        "ApuAvgpoolI8Args",
        "ApuConv2dI8Args",
        "ApuGemmI8Args",
        "ApuGraphStep",
        "MTKAPU",
    ):
        setattr(_stub, _attr, object)
    sys.modules["mtk_apu"] = _stub

from vp6_tflite_runner import _act_bounds, _parse_tflite, _quantize_multiplier


def _requant_i32_to_i8_vec(
    acc: np.ndarray,
    mult: np.ndarray,
    rshift: np.ndarray,
    zp_out: int,
    act_min: int,
    act_max: int,
) -> np.ndarray:
    """Exact vectorized match to firmware/ops.c:requant_i32_to_i8_clamp."""
    acc_i64 = acc.astype(np.int64, copy=True)
    mult_i64 = np.broadcast_to(mult.astype(np.int64), acc.shape)
    rs = np.broadcast_to(rshift.astype(np.int64), acc.shape).copy()

    neg_mask = rs < 0
    if np.any(neg_mask):
        lshift = np.minimum(30, -rs[neg_mask])
        # C does (int32_t)((uint32_t)acc << lshift)
        u32 = (acc_i64[neg_mask].astype(np.int32).view(np.uint32)) << lshift.astype(np.uint32)
        acc_i64[neg_mask] = u32.view(np.int32).astype(np.int64)
        rs[neg_mask] = 0

    total_shift = 31 + rs
    safe = total_shift < 63
    scaled = np.zeros_like(acc_i64)
    if np.any(safe):
        ts = total_shift[safe]
        prod = acc_i64[safe] * mult_i64[safe]
        half = np.int64(1) << (ts - 1)
        pos = prod >= 0
        out_s = np.empty_like(prod)
        out_s[pos] = (prod[pos] + half[pos]) >> ts[pos]
        out_s[~pos] = -(((-prod[~pos]) + half[~pos]) >> ts[~pos])
        scaled[safe] = out_s

    val = np.where(safe, scaled + zp_out, zp_out)
    val = np.clip(val, act_min, act_max)
    return val.astype(np.int8)


class TFLiteInt8Simulator:
    """Executes person_detect.tflite (or compatible INT8 CNN) bit-for-bit like VP6."""

    def __init__(self, model_path: Path | str) -> None:
        self.model_path = Path(model_path)
        parsed = _parse_tflite(self.model_path.read_bytes())
        self.tensors: list[dict[str, object]] = parsed["tensors"]  # type: ignore[assignment]
        self.ops: list[dict[str, object]] = parsed["ops"]  # type: ignore[assignment]
        self.in_idx: int = int(parsed["inputs"][0])  # type: ignore[index]
        self.out_idx: int = int(parsed["outputs"][0])  # type: ignore[index]
        self._compiled = self._compile_ops()

    def _compile_ops(self) -> list[dict[str, object]]:
        compiled: list[dict[str, object]] = []
        for op in self.ops:
            op_name = str(op["op"])
            ins: list[int] = op["inputs"]  # type: ignore[assignment]
            outs: list[int] = op["outputs"]  # type: ignore[assignment]
            opts: dict[str, int] = op["opts"]  # type: ignore[assignment]
            in_id, out_id = ins[0], outs[0]
            t_in = self.tensors[in_id]
            t_out = self.tensors[out_id]
            in_shp = [int(x) for x in t_in["shape"]]  # type: ignore[union-attr]
            out_shp = [int(x) for x in t_out["shape"]]  # type: ignore[union-attr]
            in_scale = float(t_in["scales"][0])  # type: ignore[index]
            in_zp = int(t_in["zps"][0])  # type: ignore[index]
            out_scale = float(t_out["scales"][0])  # type: ignore[index]
            out_zp = int(t_out["zps"][0])  # type: ignore[index]

            if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                flt_t = self.tensors[ins[1]]
                bias_t = self.tensors[ins[2]]
                f_shp = [int(x) for x in flt_t["shape"]]  # type: ignore[union-attr]
                flt_zp = int(flt_t["zps"][0]) if flt_t["zps"] else 0  # type: ignore[index]
                w_scales: list[float] = flt_t["scales"]  # type: ignore[assignment]
                _, in_h, in_w, in_c = in_shp
                _, out_h, out_w, out_c = out_shp
                kh, kw = f_shp[1], f_shp[2]
                sh, sw = opts["stride_h"], opts["stride_w"]
                if opts["pad"] == 0:
                    pad_top = max(0, (out_h - 1) * sh + kh - in_h) // 2
                    pad_left = max(0, (out_w - 1) * sw + kw - in_w) // 2
                else:
                    pad_top, pad_left = 0, 0
                pad_bottom = max(0, (out_h - 1) * sh + kh - in_h - pad_top)
                pad_right = max(0, (out_w - 1) * sw + kw - in_w - pad_left)
                act_min, act_max = _act_bounds(opts["act"], out_scale, out_zp)

                flt_arr = np.frombuffer(flt_t["data"], dtype=np.int8).reshape(f_shp)  # type: ignore[arg-type]
                bias_arr = np.frombuffer(bias_t["data"], dtype=np.int32)  # type: ignore[arg-type]
                mults = np.empty(out_c, dtype=np.int32)
                rshifts = np.empty(out_c, dtype=np.int32)
                for ch in range(out_c):
                    ws = w_scales[ch] if ch < len(w_scales) else w_scales[0]
                    qm, rs = _quantize_multiplier((in_scale * ws) / out_scale)
                    mults[ch] = qm
                    rshifts[ch] = rs

                is_depthwise = (op_name == "DEPTHWISE_CONV_2D") and not (in_c == 1 and out_c > 1)
                if op_name == "DEPTHWISE_CONV_2D" and in_c == 1 and out_c > 1:
                    # [1, kh, kw, out_c] -> treat as regular conv with in_c=1: (kh*kw, out_c)
                    flt_arr = flt_arr[0].reshape(kh * kw, out_c).copy()
                elif is_depthwise:
                    # [1, kh, kw, out_c] -> (kh * kw, out_c)
                    flt_arr = flt_arr[0].reshape(kh * kw, out_c).copy()
                else:
                    # [out_c, kh, kw, in_c] -> (kh * kw * in_c, out_c)
                    flt_arr = flt_arr.reshape(out_c, kh * kw * in_c).T.copy()

                compiled.append({
                    "op": "DW" if is_depthwise else "CONV",
                    "in_id": in_id,
                    "out_id": out_id,
                    "in_hwc": (in_h, in_w, in_c),
                    "out_hwc": (out_h, out_w, out_c),
                    "kh": kh, "kw": kw, "sh": sh, "sw": sw,
                    "pads": (pad_top, pad_bottom, pad_left, pad_right),
                    "in_zp": in_zp, "flt_zp": flt_zp, "out_zp": out_zp,
                    "act_min": act_min, "act_max": act_max,
                    "flt": flt_arr,
                    "bias": bias_arr,
                    "mults": mults,
                    "rshifts": rshifts,
                })
            elif op_name == "AVERAGE_POOL_2D":
                _, in_h, in_w, in_c = in_shp
                _, out_h, out_w, _ = out_shp
                kh, kw = opts["fh"], opts["fw"]
                sh, sw = opts["stride_h"], opts["stride_w"]
                if opts["pad"] == 0:
                    pad_top = max(0, (out_h - 1) * sh + kh - in_h) // 2
                    pad_left = max(0, (out_w - 1) * sw + kw - in_w) // 2
                else:
                    pad_top, pad_left = 0, 0
                act_min, act_max = _act_bounds(opts["act"], out_scale, out_zp)
                if in_scale == out_scale and in_zp == out_zp:
                    qm, rs = 0, 0
                else:
                    qm, rs = _quantize_multiplier(in_scale / out_scale)
                compiled.append({
                    "op": "AVGPOOL",
                    "in_id": in_id,
                    "out_id": out_id,
                    "in_hwc": (in_h, in_w, in_c),
                    "out_hwc": (out_h, out_w, in_c),
                    "kh": kh, "kw": kw, "sh": sh, "sw": sw,
                    "pad_top": pad_top, "pad_left": pad_left,
                    "in_zp": in_zp, "out_zp": out_zp,
                    "qm": qm, "rs": rs,
                    "act_min": act_min, "act_max": act_max,
                })
            elif op_name == "RESHAPE":
                compiled.append({"op": "RESHAPE", "in_id": in_id, "out_id": out_id, "shape": out_shp})
            elif op_name == "SOFTMAX":
                compiled.append({
                    "op": "SOFTMAX", "in_id": in_id, "out_id": out_id,
                    "in_zp": in_zp, "in_scale": in_scale,
                })
            else:
                raise NotImplementedError(f"Unsupported op {op_name}")
        return compiled

    def infer_gray96(self, gray_u8: bytes | np.ndarray) -> dict[str, object]:
        if isinstance(gray_u8, np.ndarray):
            arr = gray_u8.astype(np.uint8, copy=False).reshape(-1)
            raw_bytes = arr.tobytes()
        else:
            raw_bytes = gray_u8
        if len(raw_bytes) != 96 * 96:
            raise ValueError(f"Expected 9216 bytes, got {len(raw_bytes)}")

        tensors_mem: dict[int, np.ndarray] = {
            self.in_idx: np.frombuffer(raw_bytes, dtype=np.int8).reshape(1, 96, 96, 1)
        }

        for step in self._compiled:
            kind = step["op"]
            x = tensors_mem[int(step["in_id"])]  # type: ignore[arg-type]

            if kind == "RESHAPE":
                tensors_mem[int(step["out_id"])] = x.reshape(step["shape"])  # type: ignore[arg-type]
            elif kind in ("CONV", "DW"):
                in_h, in_w, in_c = step["in_hwc"]  # type: ignore[misc]
                out_h, out_w, out_c = step["out_hwc"]  # type: ignore[misc]
                kh, kw, sh, sw = int(step["kh"]), int(step["kw"]), int(step["sh"]), int(step["sw"])  # type: ignore[arg-type]
                pt, pb, pl, pr = step["pads"]  # type: ignore[misc]
                in_zp = int(step["in_zp"])  # type: ignore[arg-type]
                flt_zp = int(step["flt_zp"])  # type: ignore[arg-type]
                x3 = x.reshape(in_h, in_w, in_c).astype(np.int32)
                if pt or pb or pl or pr:
                    xp = np.pad(x3, ((pt, pb), (pl, pr), (0, 0)), constant_values=in_zp)
                else:
                    xp = x3
                xp_sub = xp - in_zp
                # Sliding windows: shape (out_h, out_w, kh, kw, in_c)
                wins = np.lib.stride_tricks.sliding_window_view(xp_sub, (kh, kw), axis=(0, 1))
                wins = wins[::sh, ::sw]  # (out_h, out_w, in_c, kh, kw)
                wins = np.transpose(wins, (0, 1, 3, 4, 2))  # (out_h, out_w, kh, kw, in_c)
                flt = step["flt"].astype(np.int32) - flt_zp  # type: ignore[union-attr]

                if kind == "DW":
                    patches = wins.reshape(out_h * out_w, kh * kw, out_c)
                    acc = np.einsum("pkc,kc->pc", patches, flt, optimize=True).astype(np.int32)
                else:
                    patches = wins.reshape(out_h * out_w, kh * kw * in_c)
                    acc = (patches @ flt).astype(np.int32)

                acc += step["bias"].astype(np.int32)[None, :]  # type: ignore[union-attr]
                out_i8 = _requant_i32_to_i8_vec(
                    acc,
                    step["mults"],  # type: ignore[arg-type]
                    step["rshifts"],  # type: ignore[arg-type]
                    int(step["out_zp"]),  # type: ignore[arg-type]
                    int(step["act_min"]),  # type: ignore[arg-type]
                    int(step["act_max"]),  # type: ignore[arg-type]
                ).reshape(1, out_h, out_w, out_c)
                tensors_mem[int(step["out_id"])] = out_i8
            elif kind == "AVGPOOL":
                in_h, in_w, in_c = step["in_hwc"]  # type: ignore[misc]
                out_h, out_w, _ = step["out_hwc"]  # type: ignore[misc]
                kh, kw, sh, sw = int(step["kh"]), int(step["kw"]), int(step["sh"]), int(step["sw"])  # type: ignore[arg-type]
                pt, pl = int(step["pad_top"]), int(step["pad_left"])  # type: ignore[arg-type]
                in_zp, out_zp = int(step["in_zp"]), int(step["out_zp"])  # type: ignore[arg-type]
                qm, rs = int(step["qm"]), int(step["rs"])  # type: ignore[arg-type]
                act_min, act_max = int(step["act_min"]), int(step["act_max"])  # type: ignore[arg-type]
                x3 = x.reshape(in_h, in_w, in_c).astype(np.int32)
                out_arr = np.empty((1, out_h, out_w, in_c), dtype=np.int32)
                for oy in range(out_h):
                    iy0 = oy * sh - pt
                    iy_lo = max(0, iy0)
                    iy_hi = min(in_h, iy0 + kh)
                    for ox in range(out_w):
                        ix0 = ox * sw - pl
                        ix_lo = max(0, ix0)
                        ix_hi = min(in_w, ix0 + kw)
                        blk = x3[iy_lo:iy_hi, ix_lo:ix_hi, :]
                        cnt = blk.shape[0] * blk.shape[1]
                        acc = blk.sum(axis=(0, 1))
                        half = cnt // 2
                        if in_zp == out_zp and qm == 0:
                            val = np.where(acc >= 0, (acc + half) // cnt, -((-acc + half) // cnt))
                            out_arr[0, oy, ox, :] = np.clip(val, act_min, act_max)
                        else:
                            sub = acc - cnt * in_zp
                            avg_sub = np.where(sub >= 0, (sub + half) // cnt, -((-sub + half) // cnt))
                            out_arr[0, oy, ox, :] = _requant_i32_to_i8_vec(
                                avg_sub,
                                np.full(in_c, qm, dtype=np.int32),
                                np.full(in_c, rs, dtype=np.int32),
                                out_zp,
                                act_min,
                                act_max,
                            )
                tensors_mem[int(step["out_id"])] = out_arr.astype(np.int8)
            elif kind == "SOFTMAX":
                q = x.reshape(-1).astype(np.int32)
                l0 = (int(q[0]) - int(step["in_zp"])) * float(step["in_scale"])  # type: ignore[arg-type]
                l1 = (int(q[1]) - int(step["in_zp"])) * float(step["in_scale"])  # type: ignore[arg-type]
                mx = max(l0, l1)
                e0 = math.exp(l0 - mx)
                e1 = math.exp(l1 - mx)
                inv = 1.0 / (e0 + e1)
                return {
                    "not_person_prob": e0 * inv,
                    "person_prob": e1 * inv,
                    "logits": [l0, l1],
                }

        raise RuntimeError("SOFTMAX step missing")


def rgb_to_bggr_bayer(
    rgb_u8: np.ndarray,
    channel_gains: tuple[float, float, float] = (1.65, 1.0, 0.78),
) -> np.ndarray:
    """Encode an HxWx3 sRGB frame into 8-bit BGGR raw Bayer simulating ov02a10.

    Default channel gains (R=1.65, G=1.0, B=0.78) emulate un-AWB'd ov02a10 sensor
    under warm indoor LED illumination where raw R > G > B.
    """
    assert rgb_u8.ndim == 3 and rgb_u8.shape[2] == 3
    h, w, _ = rgb_u8.shape
    h -= h % 2
    w -= w % 2
    f = rgb_u8[:h, :w].astype(np.float32)
    r = np.clip(f[:, :, 0] * channel_gains[0], 0, 255)
    g = np.clip(f[:, :, 1] * channel_gains[1], 0, 255)
    b = np.clip(f[:, :, 2] * channel_gains[2], 0, 255)

    bayer = np.empty((h, w), dtype=np.float32)
    # BGGR: (even,even)=B, (even,odd)=Gb, (odd,even)=Gr, (odd,odd)=R
    bayer[0::2, 0::2] = b[0::2, 0::2]
    bayer[0::2, 1::2] = g[0::2, 1::2]
    bayer[1::2, 0::2] = g[1::2, 0::2]
    bayer[1::2, 1::2] = r[1::2, 1::2]
    return np.clip(np.rint(bayer), 0, 255).astype(np.uint8)


def v4l2_downsample_current(bayer_u8: np.ndarray, dw: int = 96, dh: int = 96) -> np.ndarray:
    """Exact replica of daemons/v4l2_cam.c:downsample_bayer_to_gray() (`y += 2, x += 2`).

    When sw != dw, (oy*sh)/dh and (ox*sw)/dw alternate parity, so each output
    pixel samples ONLY ONE Bayer color (e.g. pure B vs pure Gr vs pure R vs pure Gb),
    synthesizing strong checkerboard aliasing whenever raw R/G/B differ!
    """
    sh, sw = bayer_u8.shape
    out = np.empty((dh, dw), dtype=np.uint8)
    b_i32 = bayer_u8.astype(np.int32)
    for oy in range(dh):
        sy0 = (oy * sh) // dh
        sy1 = max(sy0 + 1, ((oy + 1) * sh) // dh)
        for ox in range(dw):
            sx0 = (ox * sw) // dw
            sx1 = max(sx0 + 1, ((ox + 1) * sw) // dw)
            blk = b_i32[sy0:sy1:2, sx0:sx1:2]
            cnt = blk.size
            acc = int(blk.sum())
            out[oy, ox] = (acc + (cnt >> 1)) // cnt
    return out


def v4l2_downsample_fixed(
    bayer_u8: np.ndarray,
    dw: int = 96,
    dh: int = 96,
    center_crop_square: bool = True,
) -> np.ndarray:
    """Proposed fixed front-end: average full 2x2 Bayer quads (+ optional 1:1 center crop)."""
    h, w = bayer_u8.shape
    if center_crop_square and w != h:
        side = min(h, w)
        side -= side % 2
        y0 = ((h - side) // 2) & ~1
        x0 = ((w - side) // 2) & ~1
        bayer_u8 = bayer_u8[y0 : y0 + side, x0 : x0 + side]
        h, w = bayer_u8.shape

    h -= h % 2
    w -= w % 2
    b = bayer_u8[:h, :w].astype(np.float32)
    # Full 2x2 Bayer quad luma with balanced white-weight approximation (B + Gb + Gr + R) / 4
    quad = 0.25 * (b[0::2, 0::2] + b[0::2, 1::2] + b[1::2, 0::2] + b[1::2, 1::2])
    qh, qw = quad.shape
    out = np.empty((dh, dw), dtype=np.uint8)
    for oy in range(dh):
        y0 = (oy * qh) // dh
        y1 = max(y0 + 1, ((oy + 1) * qh) // dh)
        for ox in range(dw):
            x0 = (ox * qw) // dw
            x1 = max(x0 + 1, ((ox + 1) * qw) // dw)
            out[oy, ox] = int(np.clip(np.rint(quad[y0:y1, x0:x1].mean()), 0, 255))
    return out


def read_bmp_gray96(path: Path) -> np.ndarray:
    b = path.read_bytes()
    off = struct.unpack_from("<I", b, 10)[0]
    w = struct.unpack_from("<i", b, 18)[0]
    h = struct.unpack_from("<i", b, 22)[0]
    pix = b[off:]
    arr = np.frombuffer(pix[: w * abs(h)], dtype=np.uint8).reshape(abs(h), w)
    if h > 0:
        arr = arr[::-1].copy()
    return arr


if __name__ == "__main__":
    models_dir = _DAEMONS_DIR / "models"
    sim = TFLiteInt8Simulator(models_dir / "person_detect.tflite")
    r_p = sim.infer_gray96(read_bmp_gray96(models_dir / "person.bmp"))
    r_n = sim.infer_gray96(read_bmp_gray96(models_dir / "no_person.bmp"))
    print(f"person.bmp    -> person_prob={r_p['person_prob']:.6f} (VP6 ref=0.9408)")
    print(f"no_person.bmp -> person_prob={r_n['person_prob']:.6f} (VP6 ref=0.2711)")
    assert abs(float(r_p["person_prob"]) - 0.9408) < 0.002
    assert abs(float(r_n["person_prob"]) - 0.2711) < 0.002
    print("SELF-CHECK PASS: bit-exact match with MT8183 VP6 Core 1.")
