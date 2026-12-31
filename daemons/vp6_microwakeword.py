#!/usr/bin/env python3
"""Native ESPHome microWakeWord v2 (alexa.tflite) runner on MT8183 VP6 Core 0.

Runs TFLM audio MicroFrontend (30 ms window / 10 ms step -> 40 log-mel INT8 channels)
and executes the entire MixConv streaming Conv2D / DepthwiseConv2D / FC graph
in a single batched APU_CMD_EXEC_GRAPH call per 30 ms chunk (120 bytes) on VP6 Core 0.
"""
from __future__ import annotations

import array
from collections import deque
import ctypes
import json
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
    APU_GRAPH_BO_NONE,
    APU_GRAPH_OP_CONV2D_I8,
    APU_GRAPH_OP_DEPTHWISE_CONV2D_I8,
    APU_GRAPH_OP_GEMM_I8,
    APU_GRAPH_OP_SHIFT_CONCAT_I8,
    ApuConv2dI8Args,
    ApuGemmI8Args,
    ApuGraphStep,
    ApuShiftConcatI8Args,
    MTKAPU,
)
from vp6_tflite_runner import _act_bounds, _quantize_multiplier

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "alexa.tflite"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "models" / "alexa.json"
DEFAULT_FE_LIB_PATH = Path("/opt/mtk-apu/libmicro_frontend.so")

_MWW_BUILTIN_NAMES = {
    2: "CONCATENATION",
    3: "CONV_2D",
    4: "DEPTHWISE_CONV_2D",
    6: "DEQUANTIZE",
    9: "FULLY_CONNECTED",
    14: "LOGISTIC",
    22: "RESHAPE",
    45: "STRIDED_SLICE",
    114: "QUANTIZE",
    129: "CALL_ONCE",
    142: "VAR_HANDLE",
    143: "READ_VARIABLE",
    144: "ASSIGN_VARIABLE",
}


class MicroFrontend:
    """ctypes wrapper around TFLM libmicro_frontend.so (16 kHz s16le -> 40 INT8 bins/10 ms)."""

    SAMPLES_PER_10MS = 160
    BYTES_PER_10MS = SAMPLES_PER_10MS * 2
    CHANNELS = 40

    def __init__(self, lib_path: Path | str = DEFAULT_FE_LIB_PATH) -> None:
        self.lib_path = Path(lib_path)
        if not self.lib_path.exists():
            alt = Path(__file__).resolve().parent / "libmicro_frontend.so"
            if alt.exists():
                self.lib_path = alt
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._lib.micro_fe_create.restype = ctypes.c_void_p
        self._lib.micro_fe_reset.argtypes = [ctypes.c_void_p]
        self._lib.micro_fe_reset.restype = ctypes.c_int
        self._lib.micro_fe_process_10ms.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_float,
            ctypes.c_int32,
        ]
        self._lib.micro_fe_process_10ms.restype = ctypes.c_int
        self._lib.micro_fe_destroy.argtypes = [ctypes.c_void_p]

        self._handle = self._lib.micro_fe_create()
        if not self._handle:
            raise MemoryError("micro_fe_create failed")
        self._samples_read = ctypes.c_size_t(0)
        self._i8_buf = (ctypes.c_int8 * self.CHANNELS)()

    def reset(self) -> None:
        if self._handle and self._lib.micro_fe_reset(self._handle) != 0:
            raise RuntimeError("micro_fe_reset failed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.micro_fe_destroy(self._handle)
            self._handle = None

    def process_10ms_i8(self, pcm_10ms: bytes, scale: float, zp: int) -> Optional[bytes]:
        if len(pcm_10ms) != self.BYTES_PER_10MS:
            raise ValueError(f"Expected {self.BYTES_PER_10MS} bytes, got {len(pcm_10ms)}")
        c_pcm = (ctypes.c_int16 * self.SAMPLES_PER_10MS).from_buffer_copy(pcm_10ms)
        n = self._lib.micro_fe_process_10ms(
            self._handle,
            c_pcm,
            self.SAMPLES_PER_10MS,
            ctypes.byref(self._samples_read),
            None,
            self._i8_buf,
            float(scale),
            int(zp),
        )
        if n == 0:
            return None
        if n != self.CHANNELS:
            raise RuntimeError(f"Unexpected microfrontend feature count {n}")
        return ctypes.string_at(self._i8_buf, self.CHANNELS)


def _parse_mww_tflite(model_bytes: bytes) -> dict[str, object]:
    """Parse all subgraphs, VAR_HANDLE initializers, tensors, and ops of microWakeWord TFLite."""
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

    def read_str(field_addr: int) -> str:
        if not field_addr:
            return ""
        s = field_addr + u32(field_addr)
        return buf[s + 4 : s + 4 + u32(s)].decode("utf-8", "replace")

    root = u32(0)

    # Buffers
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

    # Operator codes
    n_oc, p_oc = vec_info(table_field(root, 1))
    opcodes: list[str] = []
    for i in range(n_oc):
        ot = p_oc + i * 4 + u32(p_oc + i * 4)
        f3 = table_field(ot, 3)
        f0 = table_field(ot, 0)
        code = i32(f3) if f3 else (struct.unpack_from("<b", buf, f0)[0] if f0 else 0)
        opcodes.append(_MWW_BUILTIN_NAMES.get(code, f"OP_{code}"))

    # Subgraphs
    n_sg, p_sg = vec_info(table_field(root, 2))
    subgraphs = []
    for si in range(n_sg):
        sg = p_sg + si * 4 + u32(p_sg + si * 4)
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
        sg_ins = [i32(pi + j * 4) for j in range(ni)]
        sg_outs = [i32(po + j * 4) for j in range(no)]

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
            opts: dict[str, object] = {
                "pad": 0, "stride_w": 1, "stride_h": 1, "act": 0, "axis": 0,
            }
            if bo_f:
                bo = bo_f + u32(bo_f)
                if op_name == "CONV_2D":
                    pf = table_field(bo, 0)
                    swf = table_field(bo, 1)
                    shf = table_field(bo, 2)
                    af = table_field(bo, 3)
                    opts["pad"] = buf[pf] if pf else 0
                    opts["stride_w"] = i32(swf) if swf else 1
                    opts["stride_h"] = i32(shf) if shf else 1
                    opts["act"] = buf[af] if af else 0
                elif op_name == "DEPTHWISE_CONV_2D":
                    pf = table_field(bo, 0)
                    swf = table_field(bo, 1)
                    shf = table_field(bo, 2)
                    af = table_field(bo, 4)
                    opts["pad"] = buf[pf] if pf else 0
                    opts["stride_w"] = i32(swf) if swf else 1
                    opts["stride_h"] = i32(shf) if shf else 1
                    opts["act"] = buf[af] if af else 0
                elif op_name == "FULLY_CONNECTED":
                    af = table_field(bo, 0)
                    opts["act"] = buf[af] if af else 0
                elif op_name == "CONCATENATION":
                    axf = table_field(bo, 0)
                    opts["axis"] = i32(axf) if axf else 0
                elif op_name == "VAR_HANDLE":
                    opts["container"] = read_str(table_field(bo, 0))
                    opts["shared_name"] = read_str(table_field(bo, 1))
                elif op_name == "CALL_ONCE":
                    sf = table_field(bo, 0)
                    opts["init_sg"] = i32(sf) if sf else 1
            ops.append({"op": op_name, "inputs": ins, "outputs": outs, "opts": opts})
        subgraphs.append({
            "tensors": tensors, "inputs": sg_ins, "outputs": sg_outs, "ops": ops,
        })
    return {"subgraphs": subgraphs}


class VP6MicroWakeWord:
    """Runs ESPHome microWakeWord v2 (alexa.tflite) natively on VP6 Core 0."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
        fe_lib_path: Path | str = DEFAULT_FE_LIB_PATH,
        core: int = 0,
        probability_cutoff: Optional[float] = None,
        sliding_window_size: Optional[int] = None,
        *,
        apu: Optional[MTKAPU] = None,
        own_frontend: bool = True,
    ) -> None:
        self.core = int(core)
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)

        cfg = json.loads(self.config_path.read_text()) if self.config_path.exists() else {}
        micro_cfg = cfg.get("micro", {})
        self.wake_word = str(cfg.get("wake_word", "Alexa"))
        default_cutoff = float(micro_cfg.get("probability_cutoff", 0.9))
        default_window = int(micro_cfg.get("sliding_window_size", 5))
        self.probability_cutoff = (
            max(0.05, min(0.999, float(probability_cutoff)))
            if probability_cutoff is not None
            else default_cutoff
        )
        self.sliding_window_size = (
            max(1, int(sliding_window_size))
            if sliding_window_size is not None
            else default_window
        )
        self.feature_step_size = int(micro_cfg.get("feature_step_size", 10))

        self.fe: Optional[MicroFrontend] = MicroFrontend(fe_lib_path) if own_frontend else None
        self._owns_apu = apu is None
        self.apu = apu if apu is not None else MTKAPU()
        if not self.apu.is_online(self.core):
            if self.fe is not None:
                self.fe.close()
            if self._owns_apu:
                self.apu.close()
            raise RuntimeError(f"VP6 core {self.core} is offline")

        parsed = _parse_mww_tflite(self.model_path.read_bytes())
        subgraphs: list[dict[str, object]] = parsed["subgraphs"]  # type: ignore[assignment]
        sg0 = subgraphs[0]
        tensors: list[dict[str, object]] = sg0["tensors"]  # type: ignore[assignment]
        ops: list[dict[str, object]] = sg0["ops"]  # type: ignore[assignment]

        self.in_idx: int = sg0["inputs"][0]  # type: ignore[index]
        in_t = tensors[self.in_idx]
        in_shp = [int(x) for x in in_t["shape"]]  # type: ignore[union-attr]
        if len(in_shp) != 3 or in_shp[0] != 1 or in_shp[2] != MicroFrontend.CHANNELS:
            raise ValueError(f"Unexpected input tensor shape {in_shp}")
        self.chunk_frames = in_shp[1]  # 3 (30 ms per VP6 inference)
        self.in_scale = float(in_t["scales"][0])  # type: ignore[index]
        self.in_zp = int(in_t["zps"][0])  # type: ignore[index]

        # Extract initial byte values for shared VAR_HANDLEs from CALL_ONCE Subgraph 1
        var_init_bytes: dict[tuple[str, str], int] = {}
        for op in ops:
            if op["op"] == "CALL_ONCE":
                sg_init_idx = int(op["opts"]["init_sg"])  # type: ignore[index]
                sg_init = subgraphs[sg_init_idx]
                itensors: list[dict[str, object]] = sg_init["tensors"]  # type: ignore[assignment]
                vh_keys: dict[int, tuple[str, str]] = {}
                for iop in sg_init["ops"]:  # type: ignore[attr-defined]
                    if iop["op"] == "VAR_HANDLE":
                        vh_keys[iop["outputs"][0]] = (
                            str(iop["opts"]["container"]),
                            str(iop["opts"]["shared_name"]),
                        )
                    elif iop["op"] == "ASSIGN_VARIABLE":
                        key = vh_keys.get(iop["inputs"][0])
                        val_data: bytes = itensors[iop["inputs"][1]]["data"]  # type: ignore[assignment]
                        if key is not None and val_data:
                            var_init_bytes[key] = struct.unpack_from("<b", val_data, 0)[0]

        max_act_bytes = 0
        for tid_t in tensors:
            shp = tid_t["shape"]  # type: ignore[assignment]
            if shp and tid_t["type"] == 9:  # INT8
                sz = 1
                for d in shp:
                    sz *= int(d)
                max_act_bytes = max(max_act_bytes, sz)

        # data_bos layout:
        # [0] -> da[1]: weights_bo
        # [1] -> da[2]: state_bo (persistent stream ring buffers)
        # [2] -> da[3]: act_bos[0] (chunk input lives here!)
        # [3] -> da[4]: act_bos[1]
        self.act_bos = [self.apu.alloc_bo(max(64, max_act_bytes)), self.apu.alloc_bo(max(64, max_act_bytes))]

        weights_blob = bytearray()
        state_blob = bytearray()
        graph_steps: list[ApuGraphStep] = []

        def _append_weights(data: bytes) -> int:
            while len(weights_blob) & 3:
                weights_blob.append(0)
            off = len(weights_blob)
            weights_blob.extend(data)
            return off

        vh_main_keys: dict[int, tuple[str, str]] = {}
        var_read_vh: dict[int, int] = {}
        tensor_loc: dict[int, tuple[int, int]] = {self.in_idx: (3, 0)}  # act_bos[0]

        self.logit_loc = (3, 0)
        self.logit_scale = 1.0
        self.logit_zp = 0
        self.has_logistic = False

        for op in ops:
            op_name = str(op["op"])
            ins: list[int] = op["inputs"]  # type: ignore[assignment]
            outs: list[int] = op["outputs"]  # type: ignore[assignment]
            opts: dict[str, object] = op["opts"]  # type: ignore[assignment]

            if op_name in ("CALL_ONCE", "STRIDED_SLICE", "ASSIGN_VARIABLE"):
                continue
            if op_name == "VAR_HANDLE":
                vh_main_keys[outs[0]] = (str(opts["container"]), str(opts["shared_name"]))
                continue
            if op_name == "READ_VARIABLE":
                var_read_vh[outs[0]] = ins[0]
                continue
            if op_name == "RESHAPE":
                tensor_loc[outs[0]] = tensor_loc[ins[0]]
                continue
            if op_name == "CONCATENATION":
                vh_tid = var_read_vh[ins[0]]
                new_tid = ins[1]
                out_tid = outs[0]
                out_shp = [int(x) for x in tensors[out_tid]["shape"]]  # type: ignore[union-attr]
                new_shp = [int(x) for x in tensors[new_tid]["shape"]]  # type: ignore[union-attr]
                total_rows = out_shp[1]
                new_rows = new_shp[1]
                row_bytes = out_shp[2] * out_shp[3]

                while len(state_blob) & 3:
                    state_blob.append(0)
                st_off = len(state_blob)
                key = vh_main_keys[vh_tid]
                init_i8 = var_init_bytes.get(key, int(tensors[out_tid]["zps"][0]))  # type: ignore[index]
                init_u8 = init_i8 & 0xFF
                state_blob.extend(bytes([init_u8]) * (total_rows * row_bytes))
                tensor_loc[out_tid] = (2, st_off)  # state_bo

                src_bo, src_off = tensor_loc[new_tid]
                step = ApuGraphStep(
                    op=APU_GRAPH_OP_SHIFT_CONCAT_I8,
                    a_bo=src_bo,
                    b_bo=APU_GRAPH_BO_NONE,
                    c_bo=2,
                    bias_bo=APU_GRAPH_BO_NONE,
                    qparams_bo=APU_GRAPH_BO_NONE,
                    a_off=src_off,
                    c_off=st_off,
                )
                step.u.shift_concat = ApuShiftConcatI8Args(
                    total_rows=total_rows,
                    new_rows=new_rows,
                    row_bytes=row_bytes,
                )
                graph_steps.append(step)
                continue

            if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
                in_id = ins[0]
                out_id = outs[0]
                in_bo, in_off = tensor_loc[in_id]
                out_bo = 4 if in_bo == 3 else 3
                tensor_loc[out_id] = (out_bo, 0)

                t_in = tensors[in_id]
                t_out = tensors[out_id]
                flt_t = tensors[ins[1]]
                bias_t = tensors[ins[2]] if len(ins) > 2 else None

                in_scale = float(t_in["scales"][0])  # type: ignore[index]
                in_zp = int(t_in["zps"][0])  # type: ignore[index]
                out_scale = float(t_out["scales"][0])  # type: ignore[index]
                out_zp = int(t_out["zps"][0])  # type: ignore[index]
                flt_bytes: bytes = flt_t["data"]  # type: ignore[assignment]
                bias_bytes: bytes = bias_t["data"] if bias_t else b""  # type: ignore[assignment]
                w_scales: list[float] = flt_t["scales"]  # type: ignore[assignment]
                w_zps: list[int] = flt_t["zps"]  # type: ignore[assignment]
                flt_zp = int(w_zps[0]) if w_zps else 0

                if op_name == "FULLY_CONNECTED":
                    in_shp = [int(x) for x in t_in["shape"]]  # type: ignore[union-attr]
                    out_shp = [int(x) for x in t_out["shape"]]  # type: ignore[union-attr]
                    f_shp = [int(x) for x in flt_t["shape"]]  # type: ignore[union-attr]
                    n = out_shp[-1]
                    k = f_shp[-1]
                    in_elems = 1
                    for dim in in_shp:
                        in_elems *= dim
                    m = in_elems // k
                    act_min, act_max = _act_bounds(int(opts["act"]), out_scale, out_zp)
                    qparams_i32 = array.array("i")
                    for ch in range(n):
                        ws = w_scales[ch] if ch < len(w_scales) else w_scales[0]
                        qm, rs = _quantize_multiplier((in_scale * ws) / out_scale)
                        qparams_i32.append(qm)
                        qparams_i32.append(rs)

                    raw_w = memoryview(flt_bytes)
                    transposed = bytearray(k * n)
                    for ic in range(k):
                        row_off = ic * n
                        for oc in range(n):
                            transposed[row_off + oc] = raw_w[oc * k + ic]

                    flt_off = _append_weights(bytes(transposed))
                    bias_off = _append_weights(bias_bytes) if bias_bytes else 0
                    qp_off = _append_weights(qparams_i32.tobytes())
                    step = ApuGraphStep(
                        op=APU_GRAPH_OP_GEMM_I8,
                        a_bo=in_bo,
                        b_bo=1,
                        c_bo=out_bo,
                        bias_bo=1 if bias_bytes else APU_GRAPH_BO_NONE,
                        qparams_bo=1,
                        a_off=in_off,
                        b_off=flt_off,
                        c_off=0,
                        bias_off=bias_off,
                        qparams_off=qp_off,
                    )
                    step.u.gemm = ApuGemmI8Args(
                        m=m, n=n, k=k,
                        zp_a=in_zp, zp_b=flt_zp, zp_out=out_zp,
                        mult=act_min, shift=act_max,
                        flags=APU_GEMM_FLAG_PER_CHANNEL,
                        has_bias=1 if bias_bytes else 0,
                    )
                    graph_steps.append(step)
                    self.logit_loc = (out_bo, 0)
                    self.logit_scale = out_scale
                    self.logit_zp = out_zp
                else:
                    _, in_h, in_w, in_c = [int(x) for x in t_in["shape"]]  # type: ignore[union-attr]
                    _, out_h, out_w, out_c = [int(x) for x in t_out["shape"]]  # type: ignore[union-attr]
                    f_shp = [int(x) for x in flt_t["shape"]]  # type: ignore[union-attr]
                    kh, kw = f_shp[1], f_shp[2]
                    sh = int(opts["stride_h"])
                    sw = int(opts["stride_w"])
                    if int(opts["pad"]) == 0:
                        pad_top = max(0, (out_h - 1) * sh + kh - in_h) // 2
                        pad_left = max(0, (out_w - 1) * sw + kw - in_w) // 2
                    else:
                        pad_top = 0
                        pad_left = 0

                    act_min, act_max = _act_bounds(int(opts["act"]), out_scale, out_zp)
                    qparams_i32 = array.array("i")
                    for ch in range(out_c):
                        ws = w_scales[ch] if ch < len(w_scales) else w_scales[0]
                        qm, rs = _quantize_multiplier((in_scale * ws) / out_scale)
                        qparams_i32.append(qm)
                        qparams_i32.append(rs)

                    bias_off = _append_weights(bias_bytes) if bias_bytes else 0
                    qp_off = _append_weights(qparams_i32.tobytes())

                    if op_name == "CONV_2D" and kh == 1 and kw == 1 and sh == 1 and sw == 1 and pad_top == 0 and pad_left == 0:
                        raw_w = memoryview(flt_bytes)
                        transposed = bytearray(in_c * out_c)
                        for ic in range(in_c):
                            row_off = ic * out_c
                            for oc in range(out_c):
                                transposed[row_off + oc] = raw_w[oc * in_c + ic]
                        flt_off = _append_weights(bytes(transposed))
                        step = ApuGraphStep(
                            op=APU_GRAPH_OP_GEMM_I8,
                            a_bo=in_bo,
                            b_bo=1,
                            c_bo=out_bo,
                            bias_bo=1 if bias_bytes else APU_GRAPH_BO_NONE,
                            qparams_bo=1,
                            a_off=in_off,
                            b_off=flt_off,
                            c_off=0,
                            bias_off=bias_off,
                            qparams_off=qp_off,
                        )
                        step.u.gemm = ApuGemmI8Args(
                            m=in_h * in_w, n=out_c, k=in_c,
                            zp_a=in_zp, zp_b=flt_zp, zp_out=out_zp,
                            mult=act_min, shift=act_max,
                            flags=APU_GEMM_FLAG_PER_CHANNEL,
                            has_bias=1 if bias_bytes else 0,
                        )
                        graph_steps.append(step)
                    else:
                        is_dw = (op_name == "DEPTHWISE_CONV_2D")
                        flt_off = _append_weights(flt_bytes)
                        step = ApuGraphStep(
                            op=APU_GRAPH_OP_DEPTHWISE_CONV2D_I8 if is_dw else APU_GRAPH_OP_CONV2D_I8,
                            a_bo=in_bo,
                            b_bo=1,
                            c_bo=out_bo,
                            bias_bo=1 if bias_bytes else APU_GRAPH_BO_NONE,
                            qparams_bo=1,
                            a_off=in_off,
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
                            has_bias=1 if bias_bytes else 0,
                        )
                        graph_steps.append(step)
            elif op_name == "LOGISTIC":
                self.has_logistic = True
            elif op_name == "QUANTIZE":
                pass
            else:
                raise ValueError(f"Unsupported op {op_name} in microWakeWord model")

        self._state_init = bytes(state_blob)
        self.weights_bo = self.apu.alloc_bo(max(4, len(weights_blob)))
        self.weights_bo.write(bytes(weights_blob))
        self.state_bo = self.apu.alloc_bo(max(4, len(self._state_init)))
        self.state_bo.write(self._state_init)

        self._graph_steps: list[ApuGraphStep] = list(graph_steps)
        self.num_steps = len(graph_steps)
        step_size = ctypes.sizeof(ApuGraphStep)
        steps_buf = bytearray(self.num_steps * step_size)
        for idx, st in enumerate(graph_steps):
            steps_buf[idx * step_size : (idx + 1) * step_size] = ctypes.string_at(ctypes.byref(st), step_size)
        self.steps_bo = self.apu.alloc_bo(len(steps_buf))
        self.steps_bo.write(bytes(steps_buf))

        # da[1]=weights, da[2]=state, da[3]=act0, da[4]=act1
        self.data_bos = [self.weights_bo, self.state_bo, self.act_bos[0], self.act_bos[1]]
        self.out_bo_ref = self.act_bos[0] if self.logit_loc[0] == 3 else self.act_bos[1]

        self._pcm_tail = bytearray()
        self._feat_frames: list[bytes] = []
        self._prob_window: deque[float] = deque(maxlen=self.sliding_window_size)
        self.last_prob = 0.0
        self.last_avg_prob = 0.0

    def reset(self) -> None:
        if self.fe is not None:
            self.fe.reset()
        self.state_bo.write(self._state_init)
        self._pcm_tail.clear()
        self._feat_frames.clear()
        self._prob_window.clear()
        self.last_prob = 0.0
        self.last_avg_prob = 0.0

    def close(self) -> None:
        for bo in self.act_bos:
            bo.close()
        self.weights_bo.close()
        self.state_bo.close()
        self.steps_bo.close()
        self.act_bos.clear()
        self.data_bos.clear()
        if self.fe is not None:
            self.fe.close()
            self.fe = None
        if self._owns_apu:
            self.apu.close()

    def _record_logit(self, q_logit: int, cycles: int, vp6_ms: float) -> dict[str, float | int]:
        logit = (int(q_logit) - self.logit_zp) * self.logit_scale
        prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
        self._prob_window.append(prob)
        avg_prob = sum(self._prob_window) / len(self._prob_window)
        self.last_prob = prob
        self.last_avg_prob = avg_prob
        return {
            "q_logit": int(q_logit),
            "logit": logit,
            "prob": prob,
            "avg_prob": avg_prob,
            "detected": 1 if (len(self._prob_window) >= self.sliding_window_size and avg_prob >= self.probability_cutoff) else 0,
            "cycles": int(cycles),
            "vp6_ms": float(vp6_ms),
        }

    def infer_feature_chunk(self, feat_3x40_i8: bytes) -> dict[str, float | int]:
        """Run 1 batched VP6 Core 0 graph step on a [1, 3, 40] INT8 spectrogram chunk."""
        expected = self.chunk_frames * MicroFrontend.CHANNELS
        if len(feat_3x40_i8) != expected:
            raise ValueError(f"Expected {expected} bytes, got {len(feat_3x40_i8)}")
        self.act_bos[0].write(feat_3x40_i8)
        t0 = time.monotonic()
        cyc = self.apu.exec_graph(self.steps_bo, self.num_steps, self.data_bos, core=self.core)
        raw = self.out_bo_ref.read(1)
        q_logit = struct.unpack_from("<b", raw, 0)[0]
        vp6_ms = (time.monotonic() - t0) * 1000.0
        return self._record_logit(q_logit, int(cyc), vp6_ms)

    def extract_feature_chunks(self, pcm16_bytes: bytes) -> list[bytes]:
        """Consume 16 kHz mono s16le PCM and return [1, chunk_frames, 40] INT8 spectrogram chunks."""
        if self.fe is None:
            raise RuntimeError("MicroFrontend disabled on shared-frontend instance")
        self._pcm_tail.extend(pcm16_bytes)
        chunks: list[bytes] = []
        step_bytes = MicroFrontend.BYTES_PER_10MS
        pos = 0
        total = len(self._pcm_tail)
        while pos + step_bytes <= total:
            frame = self.fe.process_10ms_i8(
                bytes(self._pcm_tail[pos : pos + step_bytes]),
                self.in_scale,
                self.in_zp,
            )
            pos += step_bytes
            if frame is not None:
                self._feat_frames.append(frame)
                if len(self._feat_frames) == self.chunk_frames:
                    chunks.append(b"".join(self._feat_frames))
                    self._feat_frames.clear()
        if pos > 0:
            del self._pcm_tail[:pos]
        return chunks

    def process_pcm(self, pcm16_bytes: bytes) -> list[dict[str, float | int]]:
        """Consume arbitrary 16 kHz mono s16le PCM and return per-chunk inference results."""
        return [self.infer_feature_chunk(ch) for ch in self.extract_feature_chunks(pcm16_bytes)]


class VP6FusedMicroWakeWord:
    """Executes multiple streaming VP6MicroWakeWord graphs in ONE EXEC_GRAPH RPMsg call."""

    def __init__(self, models: list[VP6MicroWakeWord]) -> None:
        if len(models) != 2:
            raise ValueError("VP6FusedMicroWakeWord expects exactly 2 models (mww, neural_vad)")
        primary, secondary = models
        if primary.apu is not secondary.apu:
            raise ValueError("Models must share the same MTKAPU handle")
        if primary.core != secondary.core:
            raise ValueError("Models must target the same VP6 core")
        if primary.chunk_frames != secondary.chunk_frames:
            raise ValueError("Models must share the same chunk_frames")

        self.models = (primary, secondary)
        self.apu = primary.apu
        self.core = primary.core
        self.chunk_frames = primary.chunk_frames
        self.in_bytes = self.chunk_frames * MicroFrontend.CHANNELS

        # da[1..4]=mww (weights,state,act0,act1), da[5..8]=nvad (weights,state,act0,act1),
        # da[9]=shared input [1,3,40], da[10]=packed logits [q_mww, q_nvad]
        in_bo_idx = 9
        out_bo_idx = 10
        self.shared_in_bo = self.apu.alloc_bo(max(64, self.in_bytes))
        self.out_bo = self.apu.alloc_bo(64)
        self.data_bos = [
            primary.weights_bo,
            primary.state_bo,
            primary.act_bos[0],
            primary.act_bos[1],
            secondary.weights_bo,
            secondary.state_bo,
            secondary.act_bos[0],
            secondary.act_bos[1],
            self.shared_in_bo,
            self.out_bo,
        ]

        step_sz = ctypes.sizeof(ApuGraphStep)
        fused_buf = bytearray()
        fused_count = 0
        for m_idx, (mdl, bo_shift) in enumerate(((primary, 0), (secondary, 4))):
            n_st = len(mdl._graph_steps)
            if n_st == 0:
                raise ValueError("Model has no compiled graph steps")
            for s_idx, src_step in enumerate(mdl._graph_steps):
                st = ApuGraphStep()
                ctypes.memmove(ctypes.byref(st), ctypes.byref(src_step), step_sz)
                # Step 0 reads raw spectrogram [1, 3, 40] from act_bos[0] (bo=3, off=0)
                if s_idx == 0 and st.a_bo == 3 and st.a_off == 0:
                    st.a_bo = in_bo_idx
                    st.a_off = 0
                elif 1 <= st.a_bo <= 4:
                    st.a_bo += bo_shift
                for field in ("b_bo", "c_bo", "bias_bo", "qparams_bo"):
                    val = int(getattr(st, field))
                    if 1 <= val <= 4:
                        setattr(st, field, val + bo_shift)
                if s_idx == n_st - 1:
                    st.c_bo = out_bo_idx
                    st.c_off = m_idx * 4
                fused_buf.extend(ctypes.string_at(ctypes.byref(st), step_sz))
                fused_count += 1

        self.num_steps = fused_count
        self.steps_bo = self.apu.alloc_bo(len(fused_buf))
        self.steps_bo.write(bytes(fused_buf))

    def infer_pair(self, feat_3x40_i8: bytes) -> tuple[dict[str, float | int], dict[str, float | int]]:
        """Execute both models on the same [1, 3, 40] INT8 feature chunk in 1 RPMsg round-trip."""
        if len(feat_3x40_i8) != self.in_bytes:
            raise ValueError(f"Expected {self.in_bytes} bytes, got {len(feat_3x40_i8)}")
        self.shared_in_bo.write(feat_3x40_i8)
        t0 = time.monotonic()
        cyc = self.apu.exec_graph(self.steps_bo, self.num_steps, self.data_bos, core=self.core)
        raw = self.out_bo.read(8)
        q_mww = struct.unpack_from("<b", raw, 0)[0]
        q_nvad = struct.unpack_from("<b", raw, 4)[0]
        total_ms = (time.monotonic() - t0) * 1000.0
        primary, secondary = self.models
        return (
            primary._record_logit(q_mww, int(cyc), total_ms),
            secondary._record_logit(q_nvad, int(cyc), total_ms),
        )

    def close(self) -> None:
        self.shared_in_bo.close()
        self.out_bo.close()
        self.steps_bo.close()
