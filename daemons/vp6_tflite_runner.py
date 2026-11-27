#!/usr/bin/env python3
"""Zero-dependency INT8 TFLite inference runner for MT8183 VP6 APU.

Executes MobileNetV1 person_detect.tflite (Conv2D, DepthwiseConv2D, 1x1 GEMM,
AveragePool2D, Softmax) on VP6 with persistent IOMMU DMA buffers and exact
per-channel TFLite fixed-point requantization.
"""
from __future__ import annotations

import array
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys
import time
from typing import Optional

APU_PATHS = [
    Path(__file__).resolve().parent,
    Path("/opt/mtk-apu"),
    Path(__file__).resolve().parent.parent / "userspace",
]
for _p in APU_PATHS:
    if (_p / "mtk_apu.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mtk_apu import (
    APU_GEMM_FLAG_PER_CHANNEL,
    APU_VEC_SOFTMAX,
    APUBuffer,
    ApuConv2dI8Args,
    MTKAPU,
)

BUILTIN_NAMES = {
    0: "ADD",
    1: "AVERAGE_POOL_2D",
    3: "CONV_2D",
    4: "DEPTHWISE_CONV_2D",
    9: "FULLY_CONNECTED",
    22: "RESHAPE",
    25: "SOFTMAX",
}

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "person_detect.tflite"


def _quantize_multiplier(real_mult: float) -> tuple[int, int]:
    """Convert positive float multiplier to (q31_mult, rshift) matching ops.c."""
    if real_mult <= 0.0:
        return 0, 0
    m, exp = math.frexp(real_mult)
    q = int(round(m * (1 << 31)))
    if q == (1 << 31):
        q >>= 1
        exp += 1
    return q, -exp


def _act_bounds(fused_act: int, out_scale: float, out_zp: int) -> tuple[int, int]:
    """Compute INT8 [act_min, act_max] clamp matching TFLite RELU/RELU6."""
    if fused_act == 0:  # NONE
        return -128, 127
    q0 = max(-128, min(127, out_zp))
    if fused_act == 1:  # RELU
        return q0, 127
    if fused_act == 2:  # RELU_N1_TO_1
        q_lo = max(-128, int(round(-1.0 / out_scale)) + out_zp)
        q_hi = min(127, int(round(1.0 / out_scale)) + out_zp)
        return q_lo, q_hi
    if fused_act == 3:  # RELU6
        q6 = min(127, int(round(6.0 / out_scale)) + out_zp)
        return q0, q6
    return -128, 127


def _parse_tflite(model_bytes: bytes) -> dict[str, object]:
    """Minimal FlatBuffers parser for INT8 TFLite CNN models."""
    buf = model_bytes

    def u32(off: int) -> int:
        return struct.unpack_from("<I", buf, off)[0]

    def i32(off: int) -> int:
        return struct.unpack_from("<i", buf, off)[0]

    def u16(off: int) -> int:
        return struct.unpack_from("<H", buf, off)[0]

    def f32(off: int) -> float:
        return struct.unpack_from("<f", buf, off)[0]

    def i64(off: int) -> int:
        return struct.unpack_from("<q", buf, off)[0]

    def table_field(tbl: int, field_idx: int) -> int:
        vtable = tbl - i32(tbl)
        vlen = u16(vtable)
        foff = 4 + field_idx * 2
        if foff >= vlen:
            return 0
        off = u16(vtable + foff)
        return (tbl + off) if off else 0

    def vec_info(field_addr: int) -> tuple[int, int]:
        if not field_addr:
            return 0, 0
        v = field_addr + u32(field_addr)
        return u32(v), v + 4

    root = u32(0)

    # Buffers (Model field 4)
    n_bufs, p_bufs = vec_info(table_field(root, 4))
    buffers: list[bytes] = []
    for i in range(n_bufs):
        bt = p_bufs + i * 4 + u32(p_bufs + i * 4)
        df = table_field(bt, 0)
        if df:
            n_b, p_b = vec_info(df)
            buffers.append(buf[p_b : p_b + n_b])
        else:
            buffers.append(b"")

    # OperatorCodes (Model field 1)
    n_oc, p_oc = vec_info(table_field(root, 1))
    opcodes: list[str] = []
    for i in range(n_oc):
        ot = p_oc + i * 4 + u32(p_oc + i * 4)
        f3 = table_field(ot, 3)
        f0 = table_field(ot, 0)
        code = i32(f3) if f3 else (struct.unpack_from("<b", buf, f0)[0] if f0 else 0)
        opcodes.append(BUILTIN_NAMES.get(code, f"OP_{code}"))

    # SubGraph 0 (Model field 2)
    _n_sg, p_sg = vec_info(table_field(root, 2))
    sg = p_sg + u32(p_sg)

    n_t, p_t = vec_info(table_field(sg, 0))
    tensors: list[dict[str, object]] = []
    for i in range(n_t):
        tt = p_t + i * 4 + u32(p_t + i * 4)
        ns, ps = vec_info(table_field(tt, 0))
        shape = [i32(ps + j * 4) for j in range(ns)]
        ft = table_field(tt, 1)
        ttype = buf[ft] if ft else 0
        fb = table_field(tt, 2)
        buf_idx = u32(fb) if fb else 0
        qf = table_field(tt, 4)
        scales: list[float] = []
        zps: list[int] = []
        if qf:
            qt = qf + u32(qf)
            nsc, psc = vec_info(table_field(qt, 2))
            scales = [f32(psc + j * 4) for j in range(nsc)]
            nzp, pzp = vec_info(table_field(qt, 3))
            zps = [i64(pzp + j * 8) for j in range(nzp)]
        tensors.append({
            "shape": shape,
            "type": ttype,
            "data": buffers[buf_idx] if buf_idx < len(buffers) else b"",
            "scales": scales,
            "zps": zps,
        })

    ni, pi = vec_info(table_field(sg, 1))
    no, po = vec_info(table_field(sg, 2))
    in_idx = [i32(pi + j * 4) for j in range(ni)]
    out_idx = [i32(po + j * 4) for j in range(no)]

    n_ops, p_ops = vec_info(table_field(sg, 3))
    ops: list[dict[str, object]] = []
    for i in range(n_ops):
        ot = p_ops + i * 4 + u32(p_ops + i * 4)
        fi = table_field(ot, 0)
        oc = u32(fi) if fi else 0
        op_name = opcodes[oc]
        nin, pin = vec_info(table_field(ot, 1))
        nout, pout = vec_info(table_field(ot, 2))
        ins = [i32(pin + j * 4) for j in range(nin)]
        outs = [i32(pout + j * 4) for j in range(nout)]

        bo_f = table_field(ot, 4)
        opts: dict[str, int] = {"pad": 0, "stride_w": 1, "stride_h": 1, "act": 0, "fh": 1, "fw": 1}
        if bo_f:
            bo = bo_f + u32(bo_f)
            if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                pf = table_field(bo, 0)
                swf = table_field(bo, 1)
                shf = table_field(bo, 2)
                af = table_field(bo, 4 if op_name == "DEPTHWISE_CONV_2D" else 3)
                opts["pad"] = buf[pf] if pf else 0
                opts["stride_w"] = i32(swf) if swf else 1
                opts["stride_h"] = i32(shf) if shf else 1
                opts["act"] = buf[af] if af else 0
            elif op_name == "AVERAGE_POOL_2D":
                # Pool2DOptions: 0:padding, 1:stride_w, 2:stride_h, 3:filter_w, 4:filter_h, 5:fused_act
                pf = table_field(bo, 0)
                swf = table_field(bo, 1)
                shf = table_field(bo, 2)
                fwf = table_field(bo, 3)
                fhf = table_field(bo, 4)
                af = table_field(bo, 5)
                opts["pad"] = buf[pf] if pf else 0
                opts["stride_w"] = i32(swf) if swf else 1
                opts["stride_h"] = i32(shf) if shf else 1
                opts["fw"] = i32(fwf) if fwf else 1
                opts["fh"] = i32(fhf) if fhf else 1
                opts["act"] = buf[af] if af else 0
        ops.append({"op": op_name, "inputs": ins, "outputs": outs, "opts": opts})

    return {"tensors": tensors, "inputs": in_idx, "outputs": out_idx, "ops": ops}


@dataclass
class _PreparedOp:
    kind: str  # "gemm", "conv2d", "dwconv2d", "avgpool", "reshape", "softmax"
    in_slot: int
    out_slot: int
    m: int = 0
    n: int = 0
    k: int = 0
    zp_a: int = 0
    zp_b: int = 0
    zp_out: int = 0
    act_min: int = -128
    act_max: int = 127
    conv_cfg: Optional[ApuConv2dI8Args] = None
    bo_flt: Optional[APUBuffer] = None
    bo_bias: Optional[APUBuffer] = None
    bo_qparams: Optional[APUBuffer] = None
    in_h: int = 0
    in_w: int = 0
    in_c: int = 0
    out_scale: float = 1.0


class VP6PersonDetector:
    """Runs MobileNetV1 person_detect.tflite on MT8183 VP6 using persistent BOs."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH, core: int = 1) -> None:
        self.core = core
        self.model_path = Path(model_path)
        self.apu = MTKAPU()
        if not self.apu.is_online(core):
            self.apu.close()
            raise RuntimeError(f"VP6 core {core} is offline")

        parsed = _parse_tflite(self.model_path.read_bytes())
        tensors: list[dict[str, object]] = parsed["tensors"]  # type: ignore[assignment]
        ops: list[dict[str, object]] = parsed["ops"]  # type: ignore[assignment]

        self.in_idx = parsed["inputs"][0]  # type: ignore[index]
        self.out_idx = parsed["outputs"][0]  # type: ignore[index]
        in_t = tensors[self.in_idx]
        self.in_zp = int(in_t["zps"][0])  # type: ignore[index]
        self.in_scale = float(in_t["scales"][0])  # type: ignore[index]

        # Ping-pong two persistent activation BOs large enough for max intermediate tensor
        max_act_bytes = 0
        for op in ops:
            for tid in (*op["inputs"][:1], *op["outputs"]):  # type: ignore[misc]
                shp = tensors[tid]["shape"]  # type: ignore[index]
                sz = 1
                for d in shp:
                    sz *= int(d)
                max_act_bytes = max(max_act_bytes, sz)

        self.act_bos = [self.apu.alloc_bo(max_act_bytes), self.apu.alloc_bo(max_act_bytes)]
        self.weight_bos: list[APUBuffer] = []
        self.steps: list[_PreparedOp] = []

        # Map each runtime tensor index to ping-pong slot (0 or 1)
        tensor_slot: dict[int, int] = {self.in_idx: 0}
        for op in ops:
            op_name = str(op["op"])
            ins: list[int] = op["inputs"]  # type: ignore[assignment]
            outs: list[int] = op["outputs"]  # type: ignore[assignment]
            opts: dict[str, int] = op["opts"]  # type: ignore[assignment]

            in_id = ins[0]
            out_id = outs[0]
            in_slot = tensor_slot[in_id]
            if op_name == "RESHAPE":
                tensor_slot[out_id] = in_slot
                continue
            out_slot = in_slot if op_name == "SOFTMAX" else (1 - in_slot)
            tensor_slot[out_id] = out_slot

            t_in = tensors[in_id]
            t_out = tensors[out_id]
            in_shp = t_in["shape"]  # type: ignore[assignment]
            out_shp = t_out["shape"]  # type: ignore[assignment]
            in_scale = float(t_in["scales"][0])  # type: ignore[index]
            in_zp = int(t_in["zps"][0])  # type: ignore[index]
            out_scale = float(t_out["scales"][0])  # type: ignore[index]
            out_zp = int(t_out["zps"][0])  # type: ignore[index]

            if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                flt_t = tensors[ins[1]]
                bias_t = tensors[ins[2]]
                flt_bytes: bytes = flt_t["data"]  # type: ignore[assignment]
                bias_bytes: bytes = bias_t["data"]  # type: ignore[assignment]
                w_scales: list[float] = flt_t["scales"]  # type: ignore[assignment]
                w_zps: list[int] = flt_t["zps"]  # type: ignore[assignment]
                flt_zp = int(w_zps[0]) if w_zps else 0

                _, in_h, in_w, in_c = [int(x) for x in in_shp]
                _, out_h, out_w, out_c = [int(x) for x in out_shp]
                f_shp = [int(x) for x in flt_t["shape"]]  # type: ignore[union-attr]
                kh, kw = f_shp[1], f_shp[2]

                sh, sw = opts["stride_h"], opts["stride_w"]
                if opts["pad"] == 0:  # SAME
                    pad_top = max(0, (out_h - 1) * sh + kh - in_h) // 2
                    pad_left = max(0, (out_w - 1) * sw + kw - in_w) // 2
                else:  # VALID
                    pad_top = 0
                    pad_left = 0

                act_min, act_max = _act_bounds(opts["act"], out_scale, out_zp)
                qparams_i32 = array.array("i")
                for ch in range(out_c):
                    ws = w_scales[ch] if ch < len(w_scales) else w_scales[0]
                    qm, rs = _quantize_multiplier((in_scale * ws) / out_scale)
                    qparams_i32.append(qm)
                    qparams_i32.append(rs)

                bo_bias = self.apu.alloc_bo(len(bias_bytes))
                bo_bias.write(bias_bytes)
                bo_qp = self.apu.alloc_bo(len(qparams_i32) * 4)
                bo_qp.write(qparams_i32.tobytes())
                self.weight_bos.extend((bo_bias, bo_qp))

                if op_name == "CONV_2D" and kh == 1 and kw == 1 and sh == 1 and sw == 1 and pad_top == 0 and pad_left == 0:
                    # Pointwise 1x1 Conv2D -> transpose [out_c, in_c] to [in_c, out_c] for TCM GEMM_I8
                    raw_w = memoryview(flt_bytes)
                    transposed = bytearray(in_c * out_c)
                    for ic in range(in_c):
                        row_off = ic * out_c
                        for oc in range(out_c):
                            transposed[row_off + oc] = raw_w[oc * in_c + ic]
                    bo_flt = self.apu.alloc_bo(len(transposed))
                    bo_flt.write(transposed)
                    self.weight_bos.append(bo_flt)
                    self.steps.append(_PreparedOp(
                        kind="gemm",
                        in_slot=in_slot,
                        out_slot=out_slot,
                        m=in_h * in_w,
                        n=out_c,
                        k=in_c,
                        zp_a=in_zp,
                        zp_b=flt_zp,
                        zp_out=out_zp,
                        act_min=act_min,
                        act_max=act_max,
                        bo_flt=bo_flt,
                        bo_bias=bo_bias,
                        bo_qparams=bo_qp,
                        out_scale=out_scale,
                    ))
                else:
                    # Layer 0 has in_c=1, f_shp=[1,3,3,8], out_c=8 -> standard CONV2D_I8 [8,3,3,1]
                    is_depthwise = (op_name == "DEPTHWISE_CONV_2D") and not (in_c == 1 and out_c > 1)
                    if op_name == "DEPTHWISE_CONV_2D" and in_c == 1 and out_c > 1:
                        # Convert [1, kh, kw, out_c] -> [out_c, kh, kw, 1]
                        conv_w = bytearray(out_c * kh * kw)
                        kk = kh * kw
                        for oc in range(out_c):
                            for p in range(kk):
                                conv_w[oc * kk + p] = flt_bytes[p * out_c + oc]
                        flt_payload = bytes(conv_w)
                    else:
                        flt_payload = flt_bytes

                    bo_flt = self.apu.alloc_bo(len(flt_payload))
                    bo_flt.write(flt_payload)
                    self.weight_bos.append(bo_flt)
                    cfg = ApuConv2dI8Args(
                        in_h=in_h, in_w=in_w, in_c=in_c,
                        out_h=out_h, out_w=out_w, out_c=out_c,
                        kh=kh, kw=kw, stride_h=sh, stride_w=sw,
                        pad_top=pad_top, pad_left=pad_left,
                        zp_in=in_zp, zp_filt=flt_zp, zp_out=out_zp,
                        mult=act_min, shift=act_max,
                        flags=APU_GEMM_FLAG_PER_CHANNEL,
                        has_bias=1,
                    )
                    self.steps.append(_PreparedOp(
                        kind="dwconv2d" if is_depthwise else "conv2d",
                        in_slot=in_slot,
                        out_slot=out_slot,
                        conv_cfg=cfg,
                        bo_flt=bo_flt,
                        bo_bias=bo_bias,
                        bo_qparams=bo_qp,
                        out_scale=out_scale,
                    ))
            elif op_name == "AVERAGE_POOL_2D":
                _, in_h, in_w, in_c = [int(x) for x in in_shp]
                act_min, act_max = _act_bounds(opts["act"], out_scale, out_zp)
                self.steps.append(_PreparedOp(
                    kind="avgpool",
                    in_slot=in_slot,
                    out_slot=out_slot,
                    in_h=in_h,
                    in_w=in_w,
                    in_c=in_c,
                    act_min=act_min,
                    act_max=act_max,
                ))
            elif op_name == "SOFTMAX":
                self.steps.append(_PreparedOp(
                    kind="softmax",
                    in_slot=in_slot,
                    out_slot=out_slot,
                    zp_a=in_zp,
                    out_scale=in_scale,
                ))

    def close(self) -> None:
        for bo in self.act_bos:
            bo.close()
        for bo in self.weight_bos:
            bo.close()
        self.act_bos.clear()
        self.weight_bos.clear()
        self.apu.close()

    def infer_gray96(self, gray_u8: bytes) -> dict[str, object]:
        """Run person_detect.tflite on 96x96 uint8 grayscale frame and return scores."""
        if len(gray_u8) != 96 * 96:
            raise ValueError(f"Expected 9216 bytes, got {len(gray_u8)}")
        # person_detect.tflite expects uint8 [0..255] bit patterns directly as int8
        self.act_bos[0].write(gray_u8)

        total_cycles = 0
        t0 = time.monotonic()
        logits_f32: Optional[array.array] = None

        for step in self.steps:
            bo_in = self.act_bos[step.in_slot]
            bo_out = self.act_bos[step.out_slot]
            if step.kind == "gemm":
                cyc = self.apu.gemm_i8_bo(
                    bo_in, step.bo_flt, bo_out, step.m, step.n, step.k,
                    bo_bias=step.bo_bias, bo_qparams=step.bo_qparams,
                    zp_a=step.zp_a, zp_b=step.zp_b, zp_out=step.zp_out,
                    mult_or_min=step.act_min, shift_or_max=step.act_max,
                    flags=APU_GEMM_FLAG_PER_CHANNEL, core=self.core,
                )
                total_cycles += cyc
            elif step.kind in ("conv2d", "dwconv2d"):
                assert step.conv_cfg is not None
                cyc = self.apu.conv2d_i8_bo(
                    bo_in, step.bo_flt, bo_out, step.conv_cfg,
                    bo_bias=step.bo_bias, bo_qparams=step.bo_qparams,
                    depthwise=(step.kind == "dwconv2d"), core=self.core,
                )
                total_cycles += cyc
            elif step.kind == "avgpool":
                spatial = step.in_h * step.in_w
                raw = bo_in.read(spatial * step.in_c)
                signed_in = array.array("b")
                signed_in.frombytes(raw)
                pooled = array.array("b", [0]) * step.in_c
                half = spatial // 2
                for c in range(step.in_c):
                    acc = 0
                    idx = c
                    for _ in range(spatial):
                        acc += signed_in[idx]
                        idx += step.in_c
                    avg = (acc + half) // spatial if acc >= 0 else -((-acc + half) // spatial)
                    if avg < step.act_min:
                        avg = step.act_min
                    elif avg > step.act_max:
                        avg = step.act_max
                    pooled[c] = avg
                bo_out.write(pooled.tobytes())
            elif step.kind == "softmax":
                raw = bo_in.read(2)
                q_arr = array.array("b")
                q_arr.frombytes(raw)
                logits_f32 = array.array("f", ((q - step.zp_a) * step.out_scale for q in q_arr))

        assert logits_f32 is not None
        probs, cyc_sm = self.apu.vec_op_f32(APU_VEC_SOFTMAX, logits_f32, core=self.core)
        total_cycles += cyc_sm
        vp6_ms = (time.monotonic() - t0) * 1000.0

        return {
            "not_person_prob": float(probs[0]),
            "person_prob": float(probs[1]),
            "logits": [float(logits_f32[0]), float(logits_f32[1])],
            "cycles": total_cycles,
            "vp6_ms": vp6_ms,
        }
