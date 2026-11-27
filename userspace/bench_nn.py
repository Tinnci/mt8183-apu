#!/usr/bin/env python3
"""Dual-core quantized INT8 CNN + MLP benchmark & verification on MT8183 VP6 APU."""
import array
import math
import time

from mtk_apu import (
    APU_GEMM_FLAG_RELU,
    APU_VEC_SOFTMAX,
    ApuConv2dI8Args,
    MTKAPU,
)


def _requant_ref(acc, mult, shift, zp_out, relu):
    prod = acc * mult
    total_shift = 31 + shift
    half = 1 << (total_shift - 1)
    if prod >= 0:
        scaled = (prod + half) >> total_shift
    else:
        scaled = -(((-prod) + half) >> total_shift)
    v = scaled + zp_out
    if relu and v < zp_out:
        v = zp_out
    return max(-128, min(127, v))


def _conv2d_ref(inp, flt, bias, cfg):
    out = array.array("b", [0]) * (cfg.out_h * cfg.out_w * cfg.out_c)
    relu = (cfg.flags & APU_GEMM_FLAG_RELU) != 0
    for oy in range(cfg.out_h):
        iy0 = oy * cfg.stride_h - cfg.pad_top
        for ox in range(cfg.out_w):
            ix0 = ox * cfg.stride_w - cfg.pad_left
            for oc in range(cfg.out_c):
                acc = bias[oc]
                for ky in range(cfg.kh):
                    iy = iy0 + ky
                    if iy < 0 or iy >= cfg.in_h:
                        continue
                    for kx in range(cfg.kw):
                        ix = ix0 + kx
                        if ix < 0 or ix >= cfg.in_w:
                            continue
                        in_base = (iy * cfg.in_w + ix) * cfg.in_c
                        f_base = ((oc * cfg.kh + ky) * cfg.kw + kx) * cfg.in_c
                        for ic in range(cfg.in_c):
                            acc += (inp[in_base + ic] - cfg.zp_in) * (flt[f_base + ic] - cfg.zp_filt)
                out[(oy * cfg.out_w + ox) * cfg.out_c + oc] = _requant_ref(
                    acc, cfg.mult, cfg.shift, cfg.zp_out, relu
                )
    return out


def _gemm_ref(a, b, bias, m, n, k, zp_a, zp_b, zp_out, mult, shift, flags):
    out = array.array("b", [0]) * (m * n)
    relu = (flags & APU_GEMM_FLAG_RELU) != 0
    for i in range(m):
        for j in range(n):
            acc = bias[j]
            for p in range(k):
                acc += (a[i * k + p] - zp_a) * (b[p * n + j] - zp_b)
            out[i * n + j] = _requant_ref(acc, mult, shift, zp_out, relu)
    return out


def _maxpool_2x2(inp, h, w, c):
    oh, ow = h // 2, w // 2
    out = array.array("b", [0]) * (oh * ow * c)
    for oy in range(oh):
        for ox in range(ow):
            r0 = ((oy * 2) * w + (ox * 2)) * c
            r1 = r0 + c
            r2 = ((oy * 2 + 1) * w + (ox * 2)) * c
            r3 = r2 + c
            dst = (oy * ow + ox) * c
            for ch in range(c):
                out[dst + ch] = max(inp[r0 + ch], inp[r1 + ch], inp[r2 + ch], inp[r3 + ch])
    return out


def _global_avgpool(inp, h, w, c):
    total = h * w
    sums = [0] * c
    idx = 0
    for _ in range(total):
        for ch in range(c):
            sums[ch] += inp[idx]
            idx += 1
    return array.array("b", (max(-128, min(127, s // total)) for s in sums))


def _make_weights():
    def w_i8(n, seed):
        return array.array("b", (((i * seed + i // 3) % 21) - 10 for i in range(n)))

    def b_i32(n, seed):
        return array.array("i", (((i * seed) % 97) - 48 for i in range(n)))

    c1_cfg = ApuConv2dI8Args(
        in_h=16, in_w=16, in_c=3,
        out_h=16, out_w=16, out_c=16,
        kh=3, kw=3, stride_h=1, stride_w=1, pad_top=1, pad_left=1,
        zp_in=-4, zp_filt=0, zp_out=-16,
        mult=0x48000000, shift=6, flags=APU_GEMM_FLAG_RELU, has_bias=1,
    )
    c2_cfg = ApuConv2dI8Args(
        in_h=8, in_w=8, in_c=16,
        out_h=8, out_w=8, out_c=32,
        kh=3, kw=3, stride_h=1, stride_w=1, pad_top=1, pad_left=1,
        zp_in=-16, zp_filt=0, zp_out=-12,
        mult=0x44000000, shift=7, flags=APU_GEMM_FLAG_RELU, has_bias=1,
    )
    return {
        "c1_cfg": c1_cfg,
        "c1_flt": w_i8(16 * 3 * 3 * 3, 7),
        "c1_bias": b_i32(16, 13),
        "c2_cfg": c2_cfg,
        "c2_flt": w_i8(32 * 3 * 3 * 16, 11),
        "c2_bias": b_i32(32, 17),
        "fc1_w": w_i8(32 * 16, 5),
        "fc1_b": b_i32(16, 19),
        "fc2_w": w_i8(16 * 10, 9),
        "fc2_b": b_i32(10, 23),
    }


def _macs_per_frame():
    c1 = 16 * 16 * 16 * 3 * 3 * 3
    c2 = 8 * 8 * 32 * 3 * 3 * 16
    fc1 = 32 * 16
    fc2 = 16 * 10
    return c1 + c2 + fc1 + fc2


def run_frame_apu(apu, weights, frame, core):
    cyc = {}
    y1, cyc["conv1"] = apu.conv2d_i8(frame, weights["c1_flt"], weights["c1_cfg"], weights["c1_bias"], core=core)
    p1 = _maxpool_2x2(y1, 16, 16, 16)
    y2, cyc["conv2"] = apu.conv2d_i8(p1, weights["c2_flt"], weights["c2_cfg"], weights["c2_bias"], core=core)
    p2 = _global_avgpool(y2, 8, 8, 32)
    h1, cyc["fc1"] = apu.gemm_i8(
        p2, weights["fc1_w"], 1, 16, 32, bias=weights["fc1_b"],
        zp_a=-12, zp_b=0, zp_out=-8, mult=0x4c000000, shift=6,
        flags=APU_GEMM_FLAG_RELU, core=core
    )
    logits_i8, cyc["fc2"] = apu.gemm_i8(
        h1, weights["fc2_w"], 1, 10, 16, bias=weights["fc2_b"],
        zp_a=-8, zp_b=0, zp_out=0, mult=0x50000000, shift=7,
        flags=0, core=core
    )
    logits_f32 = array.array("f", (x * 0.05 for x in logits_i8))
    probs, cyc["softmax"] = apu.vec_op_f32(APU_VEC_SOFTMAX, logits_f32, core=core)
    return {
        "y1": y1, "y2": y2, "h1": h1, "logits_i8": logits_i8,
        "logits_f32": logits_f32, "probs": probs, "cycles": cyc,
    }


def run_frame_ref(weights, frame):
    y1 = _conv2d_ref(frame, weights["c1_flt"], weights["c1_bias"], weights["c1_cfg"])
    p1 = _maxpool_2x2(y1, 16, 16, 16)
    y2 = _conv2d_ref(p1, weights["c2_flt"], weights["c2_bias"], weights["c2_cfg"])
    p2 = _global_avgpool(y2, 8, 8, 32)
    h1 = _gemm_ref(
        p2, weights["fc1_w"], weights["fc1_b"], 1, 16, 32,
        zp_a=-12, zp_b=0, zp_out=-8, mult=0x4c000000, shift=6,
        flags=APU_GEMM_FLAG_RELU
    )
    logits_i8 = _gemm_ref(
        h1, weights["fc2_w"], weights["fc2_b"], 1, 10, 16,
        zp_a=-8, zp_b=0, zp_out=0, mult=0x50000000, shift=7, flags=0
    )
    logits_f32 = [x * 0.05 for x in logits_i8]
    mx = max(logits_f32)
    exps = [math.exp(v - mx) for v in logits_f32]
    s = sum(exps)
    probs = [e / s for e in exps]
    return {"y1": y1, "y2": y2, "h1": h1, "logits_i8": logits_i8, "probs": probs}


def main():
    weights = _make_weights()
    frames = [
        array.array("b", (((i * (f + 3) + f * 11) % 41) - 20 for i in range(16 * 16 * 3)))
        for f in range(8)
    ]

    with MTKAPU() as apu:
        for c in (0, 1):
            if not apu.is_online(c):
                raise RuntimeError(f"VP6 core {c} is offline")
            info = apu.info(c)
            print(f"Core {c}: magic={info['magic']} fw={info['fw_version']} sram={info['sram_base']}")

        # 1. Layer-by-layer bit-exact verification on both cores
        for c in (0, 1):
            res = run_frame_apu(apu, weights, frames[c], core=c)
            ref = run_frame_ref(weights, frames[c])
            assert res["y1"] == ref["y1"], f"core {c} conv1 mismatch"
            assert res["y2"] == ref["y2"], f"core {c} conv2 mismatch"
            assert res["h1"] == ref["h1"], f"core {c} fc1 mismatch"
            assert res["logits_i8"] == ref["logits_i8"], f"core {c} fc2 mismatch"
            max_sm_err = max(abs(a - b) for a, b in zip(res["probs"], ref["probs"]))
            assert max_sm_err < 1e-3, f"core {c} softmax err={max_sm_err}"
            cyc = res["cycles"]
            tot_cyc = sum(cyc.values())
            print(
                f"[PASS] Core {c} 3-layer INT8 CNN+MLP bit-exact | "
                f"cycles conv1={cyc['conv1']} conv2={cyc['conv2']} fc1={cyc['fc1']} "
                f"fc2={cyc['fc2']} softmax={cyc['softmax']} total={tot_cyc} "
                f"(softmax max_err={max_sm_err:.2e})"
            )

        # 2. Single-core vs Dual-core batch benchmark (8 frames)
        t0 = time.monotonic()
        single_out = [run_frame_apu(apu, weights, fr, core=0) for fr in frames]
        t_single_ms = (time.monotonic() - t0) * 1e3

        t0 = time.monotonic()
        halves = apu.run_dual_core([
            (0, lambda cid: [run_frame_apu(apu, weights, fr, core=cid) for fr in frames[:4]]),
            (1, lambda cid: [run_frame_apu(apu, weights, fr, core=cid) for fr in frames[4:]]),
        ])
        t_dual_ms = (time.monotonic() - t0) * 1e3
        dual_out = halves[0] + halves[1]

        for i, (s_res, d_res) in enumerate(zip(single_out, dual_out)):
            assert s_res["logits_i8"] == d_res["logits_i8"], f"batch frame {i} mismatch"

        total_macs = len(frames) * _macs_per_frame()
        mops_single = (total_macs / (t_single_ms * 1e-3)) / 1e6
        mops_dual = (total_macs / (t_dual_ms * 1e-3)) / 1e6
        speedup = t_single_ms / t_dual_ms
        print(
            f"[BENCH] 8x CNN+MLP frames ({_macs_per_frame()} MACs/frame): "
            f"single-core={t_single_ms:.2f} ms ({mops_single:.2f} MOPS) | "
            f"dual-core={t_dual_ms:.2f} ms ({mops_dual:.2f} MOPS) | "
            f"speedup={speedup:.2f}x"
        )


if __name__ == "__main__":
    main()
