#!/usr/bin/env python3
"""Standardized confusion-matrix evaluation benchmark for VP6 Core 1 vision models.

Evaluates:
1. person_detect.tflite (mobilenet_v1_0.25_96_int8, bit-exact INT8 simulator)
   - edge_real/ (300 real-photo perturbation samples)
   - test_depth/ (150 held-out synthetic 2.5D indoor frames)
   - Policies: single-pass @ 0.52 (far), single-pass @ 0.78 (near),
     and production cascaded Multi-View TTA (evaluate_multiview_presence).
2. VP6SpatialDepthNetRGB (daemons/models/vp6_multitask_rgb_model.json + .bin)
   - Bit-exact verification against ref_rgb_inputs_u8.bin / ref_rgb_outputs_q.bin
   - Synthetic+real-bg splits: seed=303 (original test seed, n=200) & seed=999 (unseen, n=400)
   - Cross-domain check on test_depth/ (150 grayscale frames tiled to RGB)
   - Dual-model fusion check on test_depth/ (person_detect + VP6SpatialDepthNetRGB)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
from pathlib import Path
import sys
import time
import types

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO / "daemons" / "models"
DATASET_DIR = REPO / "datasets" / "presence_synth"
EVAL_DIR = REPO / "tools" / "presence_eval"
DAEMONS_DIR = REPO / "daemons"

for _p in (str(EVAL_DIR), str(DAEMONS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _StubMtkApu(types.ModuleType):
    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        if name.startswith("APU_"):
            return 0
        if name == "DEFAULT_LIB_PATH":
            return "/nonexistent"
        if name == "ApuError":
            return RuntimeError
        return type(name, (ctypes.Structure,), {})


if "mtk_apu" not in sys.modules:
    sys.modules["mtk_apu"] = _StubMtkApu("mtk_apu")

from tflite_int8_sim import TFLiteInt8Simulator, _requant_i32_to_i8_vec  # noqa: E402
from train_multitask_rgb_vp6 import _decode_preds, _load_real_bgs, generate_split  # noqa: E402
from vp6_proximity import evaluate_multiview_presence, fuse_presence_and_spatial  # noqa: E402

ZONE_NAMES = ["empty", "near", "mid", "far"]


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def _pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    tp = np.cumsum(yt == 1)
    fp = np.cumsum(yt == 0)
    prec = tp / np.maximum(1, tp + fp)
    rec = tp / n_pos
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    return float(np.sum((rec - rec_prev) * prec))


def binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, int | float]:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.int32)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = max(1, tp + fp + tn + fn)
    acc = (tp + tn) / n
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    fpr = fp / max(1, tn + fp)
    fnr = fn / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    bacc = 0.5 * (rec + spec)
    denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    out: dict[str, int | float] = {
        "n": n,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "accuracy": round(acc, 4),
        "balanced_acc": round(bacc, 4),
        "precision": round(prec, 4),
        "recall_tpr": round(rec, 4),
        "specificity_tnr": round(spec, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "f1": round(f1, 4),
        "mcc": round(mcc, 4),
    }
    if y_score is not None:
        ys = np.asarray(y_score, dtype=np.float64)
        out["roc_auc"] = round(_roc_auc(y_true, ys), 4)
        out["pr_auc"] = round(_pr_auc(y_true, ys), 4)
    return out


def multiclass_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
) -> dict[str, object]:
    k = len(labels)
    cm = np.zeros((k, k), dtype=np.int32)
    for t, p in zip(y_true, y_pred, strict=True):
        cm[int(t), int(p)] += 1
    n = int(cm.sum())
    acc = float(np.trace(cm) / max(1, n))
    f1s: list[float] = []
    per_cls: dict[str, dict[str, int | float]] = {}
    for i, lbl in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-12, prec + rec)
        f1s.append(f1)
        per_cls[lbl] = {
            "support": int(cm[i, :].sum()),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
    pe = float(np.sum(cm.sum(axis=0) * cm.sum(axis=1)) / max(1, n * n))
    kappa = (acc - pe) / max(1e-12, 1.0 - pe)
    return {
        "labels": labels,
        "matrix_rows_true_cols_pred": cm.tolist(),
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "cohen_kappa": round(float(kappa), 4),
        "per_class": per_cls,
    }


def load_rgb_spatial_sim(model_json: Path, weights_bin: Path):
    meta = json.loads(model_json.read_text(encoding="utf-8"))
    blob = weights_bin.read_bytes()
    out_scale = float(meta["out_scale"])
    out_zp = int(meta["out_zp"])
    steps: list[dict[str, object]] = []
    for s in meta["steps"]:
        ih, iw, ic = int(s["in_h"]), int(s["in_w"]), int(s["in_c"])
        oh, ow, oc = int(s["out_h"]), int(s["out_w"]), int(s["out_c"])
        kh, kw, st = int(s["kh"]), int(s["kw"]), int(s["stride"])
        pt, pl = int(s["pad_top"]), int(s["pad_left"])
        pb = max(0, (oh - 1) * st + kh - ih - pt) if kh > 1 else 0
        pr = max(0, (ow - 1) * st + kw - iw - pl) if kw > 1 else 0
        if s["op"] == "PW":
            flt = np.frombuffer(blob, dtype=np.int8, count=ic * oc, offset=int(s["flt_off"])).reshape(ic, oc)
        elif s["op"] == "DW":
            flt = np.frombuffer(blob, dtype=np.int8, count=kh * kw * oc, offset=int(s["flt_off"])).reshape(kh * kw, oc)
        else:
            flt = (
                np.frombuffer(blob, dtype=np.int8, count=oc * kh * kw * ic, offset=int(s["flt_off"]))
                .reshape(oc, kh * kw * ic)
                .T.copy()
            )
        bias = np.frombuffer(blob, dtype=np.int32, count=oc, offset=int(s["bias_off"]))
        qp = np.frombuffer(blob, dtype=np.int32, count=oc * 2, offset=int(s["qp_off"])).reshape(oc, 2)
        steps.append({
            "op": s["op"],
            "in_hwc": (ih, iw, ic),
            "out_hwc": (oh, ow, oc),
            "kh": kh,
            "kw": kw,
            "st": st,
            "pads": (pt, pb, pl, pr),
            "in_zp": int(s["zp_in"]),
            "out_zp": int(s["zp_out"]),
            "act_min": int(s["act_min"]),
            "act_max": int(s["act_max"]),
            "flt": flt,
            "bias": bias,
            "mults": qp[:, 0].copy(),
            "rshifts": qp[:, 1].copy(),
        })

    def run(img_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.clip(img_u8.astype(np.int32) - 128, -128, 127).astype(np.int8).reshape(1, 96, 96, 3)
        for s in steps:
            ih, iw, ic = s["in_hwc"]  # type: ignore[misc]
            oh, ow, oc = s["out_hwc"]  # type: ignore[misc]
            kh, kw, st = int(s["kh"]), int(s["kw"]), int(s["st"])  # type: ignore[arg-type]
            pt, pb, pl, pr = s["pads"]  # type: ignore[misc]
            izp = int(s["in_zp"])  # type: ignore[arg-type]
            x3 = x.reshape(ih, iw, ic).astype(np.int32)
            xp = np.pad(x3, ((pt, pb), (pl, pr), (0, 0)), constant_values=izp) if (pt or pb or pl or pr) else x3
            xp_sub = xp - izp
            if kh == 1 and kw == 1 and st == 1:
                acc = (xp_sub.reshape(oh * ow, ic) @ s["flt"].astype(np.int32)).astype(np.int32)  # type: ignore[union-attr]
            else:
                wins = np.transpose(
                    np.lib.stride_tricks.sliding_window_view(xp_sub, (kh, kw), axis=(0, 1))[::st, ::st],
                    (0, 1, 3, 4, 2),
                )
                if s["op"] == "DW":
                    acc = np.einsum(
                        "pkc,kc->pc",
                        wins.reshape(oh * ow, kh * kw, oc),
                        s["flt"].astype(np.int32),  # type: ignore[union-attr]
                        optimize=True,
                    ).astype(np.int32)
                else:
                    acc = (wins.reshape(oh * ow, kh * kw * ic) @ s["flt"].astype(np.int32)).astype(np.int32)  # type: ignore[union-attr]
            acc += s["bias"].astype(np.int32)[None, :]  # type: ignore[union-attr]
            x = _requant_i32_to_i8_vec(
                acc,
                s["mults"],
                s["rshifts"],
                int(s["out_zp"]),  # type: ignore[arg-type]
                int(s["act_min"]),  # type: ignore[arg-type]
                int(s["act_max"]),  # type: ignore[arg-type]
            ).reshape(1, oh, ow, oc)
        q_out = x.reshape(12, 12, 5)
        return q_out, (q_out.astype(np.float32) - out_zp) * out_scale

    return run


def eval_person_detect_split(sim: TFLiteInt8Simulator, split_dir: Path) -> dict[str, object]:
    rows = [json.loads(line) for line in (split_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    yt: list[int] = []
    probs: list[float] = []
    tta_preds: list[int] = []
    tta_passes: list[int] = []
    for r in rows:
        im = np.asarray(Image.open(split_dir / str(r["image_path"])).convert("L"), dtype=np.uint8)
        raw_bytes = im.tobytes()
        yt.append(int(r["person_present"]))
        res = sim.infer_gray96(im)
        probs.append(float(res["person_prob"]))
        res_full = {**res, "cycles": 0, "vp6_ms": 0.0}

        def _infer_bytes(b: bytes, _raw=raw_bytes, _r0=res_full):
            if b == _raw:
                return _r0
            arr = np.frombuffer(b, dtype=np.uint8).reshape(96, 96)
            return {**sim.infer_gray96(arr), "cycles": 0, "vp6_ms": 0.0}

        mv = evaluate_multiview_presence(_infer_bytes, raw_bytes)
        tta_preds.append(0 if mv["suggested_label"] == "empty" else 1)
        tta_passes.append(int(mv["tta_passes"]))

    yt_arr = np.array(yt, dtype=np.int32)
    p_arr = np.array(probs, dtype=np.float64)
    tta_arr = np.array(tta_preds, dtype=np.int32)
    best_f1 = (0.0, 0.5)
    for thr in np.linspace(0.20, 0.90, 15):
        m = binary_metrics(yt_arr, (p_arr >= thr).astype(np.int32))
        if float(m["f1"]) > best_f1[0]:
            best_f1 = (float(m["f1"]), round(float(thr), 2))
    return {
        "single_far_0.52": binary_metrics(yt_arr, (p_arr >= 0.52).astype(np.int32), p_arr),
        "single_near_0.78": binary_metrics(yt_arr, (p_arr >= 0.78).astype(np.int32), p_arr),
        "cascaded_multiview_tta": {
            **binary_metrics(yt_arr, tta_arr),
            "avg_tta_passes": round(float(np.mean(tta_passes)), 3),
        },
        "best_single_f1_sweep": {"f1": best_f1[0], "threshold": best_f1[1]},
        "probs": p_arr,
        "yt": yt_arr,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardized VP6 Core 1 confusion-matrix benchmark")
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional output path to save benchmark JSON report",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    out: dict[str, object] = {}

    # 1. person_detect.tflite
    sim = TFLiteInt8Simulator(MODELS_DIR / "person_detect.tflite")
    er = eval_person_detect_split(sim, DATASET_DIR / "edge_real")
    td = eval_person_detect_split(sim, DATASET_DIR / "test_depth")
    out["person_detect_edge_real"] = {k: v for k, v in er.items() if k not in ("probs", "yt", "rows")}
    out["person_detect_test_depth"] = {k: v for k, v in td.items() if k not in ("probs", "yt", "rows")}

    # 2. VP6SpatialDepthNetRGB
    rgb_run = load_rgb_spatial_sim(
        MODELS_DIR / "vp6_multitask_rgb_model.json",
        MODELS_DIR / "vp6_multitask_rgb_weights.bin",
    )
    ref_in = np.frombuffer((DATASET_DIR / "ref_rgb_inputs_u8.bin").read_bytes(), dtype=np.uint8).reshape(-1, 96, 96, 3)
    ref_out = np.frombuffer((DATASET_DIR / "ref_rgb_outputs_q.bin").read_bytes(), dtype=np.int8).reshape(-1, 12, 12, 5)
    max_diff = 0
    for i in range(len(ref_in)):
        q_out, _ = rgb_run(ref_in[i])
        max_diff = max(max_diff, int(np.abs(q_out.astype(np.int32) - ref_out[i].astype(np.int32)).max()))
    out["spatial_rgb_ref_max_abs_qdiff"] = max_diff

    real_bgs = _load_real_bgs()
    for name, seed, n in (("rgb_test_seed303", 303, 200), ("rgb_unseen_seed999", 999, 400)):
        sp = generate_split(n, seed, real_bgs)
        probs: list[float] = []
        yp_bin: list[int] = []
        yp_zone: list[int] = []
        d_errs: list[float] = []
        c_maes: list[float] = []
        for i in range(n):
            _, f_out = rgb_run(sp["images"][i])
            prob, pz, est_d, dgrid = _decode_preds(f_out)
            probs.append(prob)
            yp_bin.append(1 if prob >= 0.50 else 0)
            yp_zone.append(pz)
            c_maes.append(float(np.abs(dgrid - sp["c12"][i]).mean()))
            if int(sp["present"][i]) == 1:
                d_errs.append(abs(est_d - float(sp["min_d"][i])))
        out[name] = {
            "binary": binary_metrics(sp["present"], np.array(yp_bin), np.array(probs)),
            "zone_4cls": multiclass_confusion(sp["zone"], np.array(yp_zone), ZONE_NAMES),
            "coarse_depth_mae_m": round(float(np.mean(c_maes)), 4),
            "person_min_depth_mae_m": round(float(np.mean(d_errs)), 4),
        }

    # Cross-domain check on test_depth/ (grayscale tiled to RGB) + fusion policy
    td_rows = td["rows"]  # type: ignore[assignment]
    td_probs_arr = td["probs"]  # type: ignore[assignment]
    td_yt_arr = td["yt"]  # type: ignore[assignment]
    td_rgb_probs: list[float] = []
    td_rgb_bin: list[int] = []
    td_rgb_zone: list[int] = []
    td_zone_gt: list[int] = []
    fused_bin: list[int] = []
    zmap = {"empty": 0, "near": 1, "mid": 2, "far": 3}
    for idx, r in enumerate(td_rows):  # type: ignore[arg-type]
        im_g = np.asarray(Image.open(DATASET_DIR / "test_depth" / str(r["image_path"])).convert("L"), dtype=np.uint8)
        im_rgb = np.repeat(im_g[:, :, None], 3, axis=2)
        _, f_out = rgb_run(im_rgb)
        prob, pz, est_d, _ = _decode_preds(f_out)
        td_rgb_probs.append(prob)
        td_rgb_bin.append(1 if prob >= 0.50 else 0)
        td_rgb_zone.append(pz)
        td_zone_gt.append(zmap[str(r["zone"])])

        pd_prob = float(td_probs_arr[idx])  # type: ignore[index]
        cand = "near" if pd_prob >= 0.78 else ("far" if pd_prob >= 0.52 else "empty")
        f_lbl, _ = fuse_presence_and_spatial(
            cand,
            stable_state="empty",
            person_prob=pd_prob,
            raw_person_prob=pd_prob,
            bg_diff_mad=12.0,
            spatial_res={"prob": prob, "zone": ZONE_NAMES[pz], "depth_m": est_d},
        )
        fused_bin.append(0 if f_lbl == "empty" else 1)

    out["spatial_rgb_on_test_depth_gray_tiled"] = {
        "binary": binary_metrics(td_yt_arr, np.array(td_rgb_bin), np.array(td_rgb_probs)),  # type: ignore[arg-type]
        "zone_4cls": multiclass_confusion(np.array(td_zone_gt), np.array(td_rgb_zone), ZONE_NAMES),
    }
    out["fusion_person_detect_plus_spatial_test_depth"] = {
        "binary": binary_metrics(td_yt_arr, np.array(fused_bin)),  # type: ignore[arg-type]
    }
    out["elapsed_s"] = round(time.monotonic() - t0, 2)

    rendered = json.dumps(out, indent=2, ensure_ascii=False)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
