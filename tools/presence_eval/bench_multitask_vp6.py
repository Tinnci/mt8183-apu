#!/usr/bin/env python3
"""Zero-dependency VP6 Silicon Benchmark & Bit-Exactness Verifier for VP6SpatialDepthNet."""
from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import struct
import sys
import time

for _p in (Path(__file__).resolve().parent, Path("/opt/mtk-apu")):
    if (_p / "mtk_apu.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mtk_apu import (
    APU_GEMM_FLAG_PER_CHANNEL,
    APU_GRAPH_FLAG_TCM_PINGPONG,
    APU_GRAPH_OP_CONV2D_I8,
    APU_GRAPH_OP_DEPTHWISE_CONV2D_I8,
    APU_GRAPH_OP_GEMM_I8,
    ApuConv2dI8Args,
    ApuGemmI8Args,
    ApuGraphStep,
    MTKAPU,
)

ZONE_NAMES = ("empty", "near(<1.0m)", "mid(1.0-2.0m)", "far(>=2.0m)")


def _u8_to_i8_bytes(u8_buf: bytes) -> bytes:
    return bytes((b - 128) & 0xFF for b in u8_buf)


def _decode_outputs(q_vals: tuple[int, ...], out_scale: float, out_zp: int) -> tuple[float, int, float]:
    """Match train_multitask_vp6._decode_preds exactly in pure Python."""
    pres_vals: list[float] = []
    z0_vals: list[float] = []
    z1_vals: list[float] = []
    z2_vals: list[float] = []
    dep_vals: list[float] = []

    for i in range(144):
        base = i * 5
        pres_vals.append((q_vals[base + 0] - out_zp) * out_scale)
        z0_vals.append((q_vals[base + 1] - out_zp) * out_scale)
        z1_vals.append((q_vals[base + 2] - out_zp) * out_scale)
        z2_vals.append((q_vals[base + 3] - out_zp) * out_scale)
        d = (q_vals[base + 4] - out_zp) * out_scale
        dep_vals.append(max(0.25, min(4.6, d)))

    sorted_idx = sorted(range(144), key=lambda k: pres_vals[k], reverse=True)
    top8_mean = sum(pres_vals[k] for k in sorted_idx[:8]) / 8.0
    all_mean = sum(pres_vals) / 144.0
    pres_logit = 0.6 * top8_mean + 0.4 * all_mean
    pres_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, pres_logit))))

    if pres_prob < 0.50:
        return pres_prob, 0, 0.0

    w_sum = 1e-6
    zl0 = zl1 = zl2 = 0.0
    for i in range(144):
        p = max(-12.0, min(12.0, pres_vals[i]))
        w = 1.0 / (1.0 + math.exp(-p))
        w_sum += w
        zl0 += z0_vals[i] * w
        zl1 += z1_vals[i] * w
        zl2 += z2_vals[i] * w

    zs = (zl0 / w_sum, zl1 / w_sum, zl2 / w_sum)
    zone_id = max(range(3), key=lambda idx: zs[idx]) + 1

    # 20th percentile over top-8 salient cells (matches np.percentile(..., 20))
    top8_deps = sorted(dep_vals[k] for k in sorted_idx[:8])
    pos = 0.20 * (len(top8_deps) - 1)
    lo = int(math.floor(pos))
    hi = min(len(top8_deps) - 1, lo + 1)
    frac = pos - lo
    est_min_d = top8_deps[lo] * (1.0 - frac) + top8_deps[hi] * frac
    return pres_prob, zone_id, est_min_d


def _capture_live_gray96() -> tuple[bytes, float]:
    lib_path = Path("/opt/mtk-apu/libv4l2_cam.so")
    lib = ctypes.CDLL(str(lib_path))
    lib.v4l2_cam_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.v4l2_cam_open.restype = ctypes.c_void_p
    lib.v4l2_cam_set_exposure.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.v4l2_cam_set_exposure.restype = ctypes.c_int
    lib.v4l2_cam_grab_gray.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.v4l2_cam_grab_gray.restype = ctypes.c_int
    lib.v4l2_cam_close.argtypes = [ctypes.c_void_p]

    cam = lib.v4l2_cam_open(b"/dev/video1", b"")
    if not cam:
        raise RuntimeError("v4l2_cam_open(/dev/video1) failed")
    try:
        buf = (ctypes.c_uint8 * (96 * 96))()
        mean_luma = ctypes.c_float(0.0)
        for _ in range(3):
            rc = lib.v4l2_cam_grab_gray(cam, buf, 96, 96, 1, 1, ctypes.byref(mean_luma))
            if rc < 0:
                raise OSError(-rc, f"v4l2_cam_grab_gray failed ({rc})")
        return bytes(buf), float(mean_luma.value)
    finally:
        lib.v4l2_cam_close(cam)


def main() -> int:
    root = Path(__file__).resolve().parent
    model = json.loads((root / "vp6_multitask_model.json").read_text(encoding="utf-8"))
    weights_bytes = (root / "vp6_multitask_weights.bin").read_bytes()
    ref_in_all = (root / "ref_inputs_u8.bin").read_bytes()
    ref_out_all = (root / "ref_outputs_q.bin").read_bytes()

    out_slot = int(model["out_slot"])
    out_scale = float(model["out_scale"])
    out_zp = int(model["out_zp"])
    max_act_bytes = max(64, int(model["max_act_bytes"]))
    steps_meta = model["steps"]
    num_steps = len(steps_meta)

    in_nbytes = 96 * 96
    out_nbytes = 12 * 12 * 5
    num_refs = len(ref_in_all) // in_nbytes
    assert len(ref_out_all) == num_refs * out_nbytes

    apu = MTKAPU()
    if not apu.is_online(1):
        raise RuntimeError("VP6 Core 1 is offline")

    step_sz = ctypes.sizeof(ApuGraphStep)
    steps_arr = (ApuGraphStep * num_steps)()
    for i, s in enumerate(steps_meta):
        st = steps_arr[i]
        st.a_bo = 2 + int(s["in_slot"])
        st.b_bo = 1
        st.c_bo = 2 + int(s["out_slot"])
        st.bias_bo = 1
        st.qparams_bo = 1
        st.reserved = 0
        st.a_off = 0
        st.b_off = int(s["flt_off"])
        st.c_off = 0
        st.bias_off = int(s["bias_off"])
        st.qparams_off = int(s["qp_off"])
        if s["op"] == "PW":
            st.op = APU_GRAPH_OP_GEMM_I8
            st.u.gemm = ApuGemmI8Args(
                m=int(s["in_h"]) * int(s["in_w"]),
                n=int(s["out_c"]),
                k=int(s["in_c"]),
                zp_a=int(s["zp_in"]),
                zp_b=int(s["zp_filt"]),
                zp_out=int(s["zp_out"]),
                mult=int(s["act_min"]),
                shift=int(s["act_max"]),
                flags=APU_GEMM_FLAG_PER_CHANNEL,
                has_bias=1,
            )
        else:
            st.op = APU_GRAPH_OP_CONV2D_I8 if s["op"] == "CONV" else APU_GRAPH_OP_DEPTHWISE_CONV2D_I8
            st.u.conv = ApuConv2dI8Args(
                in_h=int(s["in_h"]),
                in_w=int(s["in_w"]),
                in_c=int(s["in_c"]),
                out_h=int(s["out_h"]),
                out_w=int(s["out_w"]),
                out_c=int(s["out_c"]),
                kh=int(s["kh"]),
                kw=int(s["kw"]),
                stride_h=int(s["stride"]),
                stride_w=int(s["stride"]),
                pad_top=int(s["pad_top"]),
                pad_left=int(s["pad_left"]),
                zp_in=int(s["zp_in"]),
                zp_filt=int(s["zp_filt"]),
                zp_out=int(s["zp_out"]),
                mult=int(s["act_min"]),
                shift=int(s["act_max"]),
                flags=APU_GEMM_FLAG_PER_CHANNEL,
                has_bias=1,
            )

    steps_bo = apu.alloc_bo(num_steps * step_sz)
    weights_bo = apu.alloc_bo(len(weights_bytes))
    act0_bo = apu.alloc_bo(max_act_bytes)
    act1_bo = apu.alloc_bo(max_act_bytes)
    act_bos = (act0_bo, act1_bo)
    data_bos = [weights_bo, act0_bo, act1_bo]

    try:
        steps_bo.write(ctypes.string_at(steps_arr, num_steps * step_sz))
        weights_bo.write(weights_bytes)

        print(f"Loaded {model['model_name']}: {num_steps} steps, weights={len(weights_bytes)} B, max_act={max_act_bytes} B")

        for flag_name, flag_val in (("DRAM(flags=0)", 0), ("TCM_PINGPONG(flags=1)", APU_GRAPH_FLAG_TCM_PINGPONG)):
            max_diff = 0
            for idx in range(num_refs):
                u8_in = ref_in_all[idx * in_nbytes : (idx + 1) * in_nbytes]
                act0_bo.write(_u8_to_i8_bytes(u8_in))
                cyc = apu.exec_graph(steps_bo, num_steps, data_bos, flags=flag_val, core=1)
                got_bytes = act_bos[out_slot].read(out_nbytes)
                got_q = struct.unpack(f"<{out_nbytes}b", got_bytes)
                exp_q = struct.unpack_from(f"<{out_nbytes}b", ref_out_all, idx * out_nbytes)
                diff = max(abs(a - b) for a, b in zip(got_q, exp_q))
                if diff > max_diff:
                    max_diff = diff
                prob, zid, est_d = _decode_outputs(got_q, out_scale, out_zp)
                print(f"  [{flag_name}] ref[{idx}] max_abs_qdiff={diff} cyc={cyc:,} prob={prob:.4f} zone={ZONE_NAMES[zid]} est_d={est_d:.2f}m")
            print(f"RESULT [{flag_name}] max_abs_qdiff={max_diff}")
            if max_diff != 0:
                raise AssertionError(f"Bit-exactness failed for {flag_name}: max_abs_qdiff={max_diff}")

        # Steady-state latency benchmark (10 iterations)
        act0_bo.write(_u8_to_i8_bytes(ref_in_all[:in_nbytes]))
        for flag_name, flag_val in (("DRAM(flags=0)", 0), ("TCM_PINGPONG(flags=1)", APU_GRAPH_FLAG_TCM_PINGPONG)):
            apu.exec_graph(steps_bo, num_steps, data_bos, flags=flag_val, core=1)
            cycs: list[int] = []
            t0 = time.monotonic()
            for _ in range(10):
                cycs.append(apu.exec_graph(steps_bo, num_steps, data_bos, flags=flag_val, core=1))
            wall_ms = (time.monotonic() - t0) * 1000.0 / 10.0
            avg_cyc = sum(cycs) / len(cycs)
            vp6_ms = avg_cyc / 525000.0
            fps = 1000.0 / wall_ms if wall_ms > 0 else 0.0
            print(f"BENCH [{flag_name}] avg_cyc={avg_cyc:,.0f} vp6_ms={vp6_ms:.2f}ms wall_ms={wall_ms:.2f}ms fps={fps:.2f}")

        # Live camera frame inference
        try:
            frame_u8, luma = _capture_live_gray96()
            act0_bo.write(_u8_to_i8_bytes(frame_u8))
            t0 = time.monotonic()
            cyc = apu.exec_graph(steps_bo, num_steps, data_bos, flags=APU_GRAPH_FLAG_TCM_PINGPONG, core=1)
            wall_ms = (time.monotonic() - t0) * 1000.0
            got_q = struct.unpack(f"<{out_nbytes}b", act_bos[out_slot].read(out_nbytes))
            prob, zid, est_d = _decode_outputs(got_q, out_scale, out_zp)
            print(f"LIVE_CAM (/dev/video1): luma={luma:.1f} cyc={cyc:,} ({cyc/525000.0:.2f}ms, wall={wall_ms:.2f}ms) prob={prob:.4f} zone={ZONE_NAMES[zid]} est_d={est_d:.2f}m")
        except Exception as exc:
            print(f"LIVE_CAM skipped/error: {exc}")
    finally:
        for bo in (steps_bo, weights_bo, act0_bo, act1_bo):
            bo.close()
        apu.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
