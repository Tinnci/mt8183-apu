#!/usr/bin/env python3
"""Zero-dependency INT8 TFLite inference runner for MT8183 VP6 APU.

Executes MobileNetV1 person_detect.tflite (Conv2D, DepthwiseConv2D, 1x1 GEMM,
AveragePool2D, Softmax) on VP6 with persistent IOMMU DMA buffers and exact
per-channel TFLite fixed-point requantization.
"""
from __future__ import annotations

import array
import ctypes
import math
from pathlib import Path
import struct
import sys
import time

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
    APU_GRAPH_BO_NONE,
    APU_GRAPH_FLAG_TCM_PINGPONG,
    APU_GRAPH_OP_AVGPOOL_I8,
    APU_GRAPH_OP_CONV2D_I8,
    APU_GRAPH_OP_DEPTHWISE_CONV2D_I8,
    APU_GRAPH_OP_GEMM_I8,
    APUBuffer,
    ApuAvgpoolI8Args,
    ApuConv2dI8Args,
    ApuGemmI8Args,
    ApuGraphStep,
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


class VP6PersonDetector:
    """Runs MobileNetV1 person_detect.tflite on MT8183 VP6 via single batched EXEC_GRAPH."""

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
        self.graph_flags = APU_GRAPH_FLAG_TCM_PINGPONG if max_act_bytes <= 65536 else 0
        # data_bos layout: [0]=weights_bo (VP6 da idx 1), [1]=act0 (idx 2), [2]=act1 (idx 3)
        weights_blob = bytearray()
        graph_steps: list[ApuGraphStep] = []
        self.sm_slot = 0
        self.sm_zp = 0
        self.sm_scale = 1.0

        def _append_aligned(data: bytes) -> int:
            while len(weights_blob) & 3:
                weights_blob.append(0)
            off = len(weights_blob)
            weights_blob.extend(data)
            return off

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

                bias_off = _append_aligned(bias_bytes)
                qp_off = _append_aligned(qparams_i32.tobytes())

                if op_name == "CONV_2D" and kh == 1 and kw == 1 and sh == 1 and sw == 1 and pad_top == 0 and pad_left == 0:
                    raw_w = memoryview(flt_bytes)
                    transposed = bytearray(in_c * out_c)
                    for ic in range(in_c):
                        row_off = ic * out_c
                        for oc in range(out_c):
                            transposed[row_off + oc] = raw_w[oc * in_c + ic]
                    flt_off = _append_aligned(bytes(transposed))
                    step = ApuGraphStep(
                        op=APU_GRAPH_OP_GEMM_I8,
                        a_bo=2 + in_slot,
                        b_bo=1,
                        c_bo=2 + out_slot,
                        bias_bo=1,
                        qparams_bo=1,
                        a_off=0,
                        b_off=flt_off,
                        c_off=0,
                        bias_off=bias_off,
                        qparams_off=qp_off,
                    )
                    step.u.gemm = ApuGemmI8Args(
                        m=in_h * in_w,
                        n=out_c,
                        k=in_c,
                        zp_a=in_zp,
                        zp_b=flt_zp,
                        zp_out=out_zp,
                        mult=act_min,
                        shift=act_max,
                        flags=APU_GEMM_FLAG_PER_CHANNEL,
                        has_bias=1,
                    )
                    graph_steps.append(step)
                else:
                    is_depthwise = (op_name == "DEPTHWISE_CONV_2D") and not (in_c == 1 and out_c > 1)
                    if op_name == "DEPTHWISE_CONV_2D" and in_c == 1 and out_c > 1:
                        conv_w = bytearray(out_c * kh * kw)
                        kk = kh * kw
                        for oc in range(out_c):
                            for p in range(kk):
                                conv_w[oc * kk + p] = flt_bytes[p * out_c + oc]
                        flt_payload = bytes(conv_w)
                    else:
                        flt_payload = flt_bytes

                    flt_off = _append_aligned(flt_payload)
                    step = ApuGraphStep(
                        op=APU_GRAPH_OP_DEPTHWISE_CONV2D_I8 if is_depthwise else APU_GRAPH_OP_CONV2D_I8,
                        a_bo=2 + in_slot,
                        b_bo=1,
                        c_bo=2 + out_slot,
                        bias_bo=1,
                        qparams_bo=1,
                        a_off=0,
                        b_off=flt_off,
                        c_off=0,
                        bias_off=bias_off,
                        qparams_off=qp_off,
                    )
                    step.u.conv = ApuConv2dI8Args(
                        in_h=in_h, in_w=in_w, in_c=in_c,
                        out_h=out_h, out_w=out_w, out_c=out_c,
                        kh=kh, kw=kw, stride_h=sh, stride_w=sw,
                        pad_top=pad_top, pad_left=pad_left,
                        zp_in=in_zp, zp_filt=flt_zp, zp_out=out_zp,
                        mult=act_min, shift=act_max,
                        flags=APU_GEMM_FLAG_PER_CHANNEL,
                        has_bias=1,
                    )
                    graph_steps.append(step)
            elif op_name == "AVERAGE_POOL_2D":
                _, in_h, in_w, in_c = [int(x) for x in in_shp]
                _, out_h, out_w, _ = [int(x) for x in out_shp]
                kh, kw = opts["fh"], opts["fw"]
                sh, sw = opts["stride_h"], opts["stride_w"]
                if opts["pad"] == 0:
                    pad_top = max(0, (out_h - 1) * sh + kh - in_h) // 2
                    pad_left = max(0, (out_w - 1) * sw + kw - in_w) // 2
                else:
                    pad_top = 0
                    pad_left = 0
                act_min, act_max = _act_bounds(opts["act"], out_scale, out_zp)
                if in_scale == out_scale and in_zp == out_zp:
                    qm, rs = 0, 0
                else:
                    qm, rs = _quantize_multiplier(in_scale / out_scale)
                step = ApuGraphStep(
                    op=APU_GRAPH_OP_AVGPOOL_I8,
                    a_bo=2 + in_slot,
                    b_bo=APU_GRAPH_BO_NONE,
                    c_bo=2 + out_slot,
                    bias_bo=APU_GRAPH_BO_NONE,
                    qparams_bo=APU_GRAPH_BO_NONE,
                )
                step.u.avgpool = ApuAvgpoolI8Args(
                    in_h=in_h, in_w=in_w, in_c=in_c,
                    out_h=out_h, out_w=out_w, kh=kh, kw=kw,
                    stride_h=sh, stride_w=sw, pad_top=pad_top, pad_left=pad_left,
                    zp_in=in_zp, zp_out=out_zp, mult=qm, shift=rs,
                    act_min=act_min, act_max=act_max,
                )
                graph_steps.append(step)
            elif op_name == "SOFTMAX":
                self.sm_slot = out_slot
                self.sm_zp = in_zp
                self.sm_scale = in_scale

        self.num_steps = len(graph_steps)
        step_size = ctypes.sizeof(ApuGraphStep)
        steps_buf = bytearray(self.num_steps * step_size)
        for idx, st in enumerate(graph_steps):
            raw = ctypes.string_at(ctypes.byref(st), step_size)
            steps_buf[idx * step_size:(idx + 1) * step_size] = raw

        self.weights_bo = self.apu.alloc_bo(max(4, len(weights_blob)))
        self.weights_bo.write(bytes(weights_blob))
        self.steps_bo = self.apu.alloc_bo(len(steps_buf))
        self.steps_bo.write(bytes(steps_buf))
        self.data_bos = [self.weights_bo, self.act_bos[0], self.act_bos[1]]

    def close(self) -> None:
        for bo in self.act_bos:
            bo.close()
        self.weights_bo.close()
        self.steps_bo.close()
        self.act_bos.clear()
        self.data_bos.clear()
        self.apu.close()

    def infer_gray96(self, gray_u8: bytes) -> dict[str, object]:
        """Run person_detect.tflite on 96x96 uint8 grayscale frame and return scores."""
        if len(gray_u8) != 96 * 96:
            raise ValueError(f"Expected 9216 bytes, got {len(gray_u8)}")
        # person_detect.tflite expects uint8 [0..255] bit patterns directly as int8
        self.act_bos[0].write(gray_u8)

        t0 = time.monotonic()
        total_cycles = self.apu.exec_graph(
            self.steps_bo, self.num_steps, self.data_bos, flags=self.graph_flags, core=self.core,
        )
        raw = self.act_bos[self.sm_slot].read(2)
        q0, q1 = struct.unpack("<bb", raw)
        l0 = (q0 - self.sm_zp) * self.sm_scale
        l1 = (q1 - self.sm_zp) * self.sm_scale
        mx = max(l0, l1)
        e0 = math.exp(l0 - mx)
        e1 = math.exp(l1 - mx)
        inv = 1.0 / (e0 + e1)
        vp6_ms = (time.monotonic() - t0) * 1000.0

        return {
            "not_person_prob": e0 * inv,
            "person_prob": e1 * inv,
            "logits": [l0, l1],
            "cycles": total_cycles,
            "vp6_ms": vp6_ms,
        }
