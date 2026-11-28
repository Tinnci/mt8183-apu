#!/usr/bin/env python3
"""Quantitative edge-case sensitivity & distance-zone evaluation for person_detect.tflite."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from tflite_int8_sim import TFLiteInt8Simulator, read_bmp_gray96

MODELS_DIR = Path(__file__).resolve().parents[2] / "daemons" / "models"
DATASET_DIR = Path(__file__).resolve().parents[2] / "datasets" / "presence_synth"

FAR_THRESHOLD = 0.52
NEAR_THRESHOLD = 0.78


def _depth_to_rgb(depth_mm: np.ndarray, max_mm: float = 4400.0) -> np.ndarray:
    """Map millimeter depth (closer=bright warm yellow-orange, far=deep indigo) to RGB."""
    d = np.clip(depth_mm.astype(np.float32) / max_mm, 0.0, 1.0)
    closeness = 1.0 - d
    r = np.clip(255.0 * np.power(closeness, 0.75) * 1.15, 0, 255)
    g = np.clip(255.0 * np.power(closeness, 1.65), 0, 255)
    b = np.clip(255.0 * (0.25 + 0.75 * d) * (1.0 - 0.5 * closeness), 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _model_mac_summary(sim: TFLiteInt8Simulator) -> dict[str, object]:
    total_macs = 0
    total_weights = 0
    max_act = 0
    for st in sim._compiled:
        op = st["op"]
        if op in ("CONV", "DW"):
            in_h, in_w, in_c = st["in_hwc"]  # type: ignore[misc]
            out_h, out_w, out_c = st["out_hwc"]  # type: ignore[misc]
            kh, kw = int(st["kh"]), int(st["kw"])  # type: ignore[arg-type]
            if op == "DW":
                macs = out_h * out_w * kh * kw * out_c
                w_cnt = kh * kw * out_c
            else:
                macs = out_h * out_w * kh * kw * in_c * out_c
                w_cnt = kh * kw * in_c * out_c
            total_macs += macs
            total_weights += w_cnt
            max_act = max(max_act, out_h * out_w * out_c)
    return {
        "layers": len(sim._compiled),
        "total_macs": total_macs,
        "total_weights": total_weights,
        "max_activation_bytes": max_act,
    }


def main() -> None:
    sim = TFLiteInt8Simulator(MODELS_DIR / "person_detect.tflite")
    arch = _model_mac_summary(sim)

    # 1. Exact VP6 sanity reference
    p_ref = float(sim.infer_gray96(read_bmp_gray96(MODELS_DIR / "person.bmp"))["person_prob"])
    n_ref = float(sim.infer_gray96(read_bmp_gray96(MODELS_DIR / "no_person.bmp"))["person_prob"])

    # 2. Evaluate edge_real/
    edge_dir = DATASET_DIR / "edge_real"
    edge_rows = [json.loads(line) for line in (edge_dir / "manifest.jsonl").read_text().splitlines() if line.strip()]
    by_scen: dict[str, list[dict[str, object]]] = defaultdict(list)

    t0 = time.monotonic()
    for r in edge_rows:
        img = np.asarray(Image.open(edge_dir / str(r["image_path"])).convert("L"), dtype=np.uint8)
        res = sim.infer_gray96(img)
        prob = float(res["person_prob"])
        r["person_prob"] = prob
        by_scen[str(r["scenario"])].append(r)

    edge_summary: dict[str, dict[str, object]] = {}
    for scen, items in sorted(by_scen.items()):
        pos = [float(x["person_prob"]) for x in items if int(x["person_present"]) == 1]
        neg = [float(x["person_prob"]) for x in items if int(x["person_present"]) == 0]
        rec: dict[str, object] = {"total": len(items), "n_pos": len(pos), "n_neg": len(neg)}
        if pos:
            arr = np.array(pos)
            rec.update({
                "pos_mean_prob": round(float(arr.mean()), 4),
                "pos_p10_prob": round(float(np.percentile(arr, 10)), 4),
                "pos_min_prob": round(float(arr.min()), 4),
                "recall_far_0.52": round(float((arr >= FAR_THRESHOLD).mean()), 4),
                "recall_near_0.78": round(float((arr >= NEAR_THRESHOLD).mean()), 4),
            })
        if neg:
            arrn = np.array(neg)
            rec.update({
                "neg_mean_prob": round(float(arrn.mean()), 4),
                "neg_max_prob": round(float(arrn.max()), 4),
                "fpr_far_0.52": round(float((arrn >= FAR_THRESHOLD).mean()), 4),
                "fpr_near_0.78": round(float((arrn >= NEAR_THRESHOLD).mean()), 4),
            })
        edge_summary[scen] = rec

    # Paired Bayer bug delta (06a vs 06b)
    b_cur = {x["id"].split("_")[-1]: float(x["person_prob"]) for x in by_scen["06a_bayer_bug_current"] if int(x["person_present"]) == 1}
    b_fix = {x["id"].split("_")[-1]: float(x["person_prob"]) for x in by_scen["06b_bayer_fixed_quad"] if int(x["person_present"]) == 1}
    bayer_pos_deltas = [b_fix[k] - b_cur[k] for k in sorted(b_cur) if k in b_fix]
    b_cur_neg = {x["id"].split("_")[-1]: float(x["person_prob"]) for x in by_scen["06a_bayer_bug_current"] if int(x["person_present"]) == 0}
    b_fix_neg = {x["id"].split("_")[-1]: float(x["person_prob"]) for x in by_scen["06b_bayer_fixed_quad"] if int(x["person_present"]) == 0}
    bayer_neg_deltas = [b_fix_neg[k] - b_cur_neg[k] for k in sorted(b_cur_neg) if k in b_fix_neg]

    # 3. Evaluate procedural 2.5D indoor test_depth/ split by metric zone & pose
    td_dir = DATASET_DIR / "test_depth"
    td_rows = [json.loads(line) for line in (td_dir / "manifest.jsonl").read_text().splitlines() if line.strip()]
    by_zone: dict[str, list[float]] = defaultdict(list)
    by_pose: dict[str, list[float]] = defaultdict(list)
    corr_depths: list[float] = []
    corr_probs: list[float] = []

    for r in td_rows:
        img = np.asarray(Image.open(td_dir / str(r["image_path"])).convert("L"), dtype=np.uint8)
        prob = float(sim.infer_gray96(img)["person_prob"])
        r["person_prob"] = prob
        by_zone[str(r["zone"])].append(prob)
        by_pose[str(r["scenario"])].append(prob)
        if int(r["person_present"]) == 1:
            corr_depths.append(float(r["min_person_depth_m"]))
            corr_probs.append(prob)

    elapsed_s = time.monotonic() - t0
    zone_summary: dict[str, dict[str, object]] = {}
    for z, probs in sorted(by_zone.items()):
        arr = np.array(probs)
        zone_summary[z] = {
            "count": len(probs),
            "mean_prob": round(float(arr.mean()), 4),
            "rate_ge_0.52": round(float((arr >= FAR_THRESHOLD).mean()), 4),
            "rate_ge_0.78": round(float((arr >= NEAR_THRESHOLD).mean()), 4),
        }

    pose_summary: dict[str, dict[str, object]] = {}
    for pose, probs in sorted(by_pose.items()):
        arr = np.array(probs)
        pose_summary[pose] = {
            "count": len(probs),
            "mean_prob": round(float(arr.mean()), 4),
            "rate_ge_0.52": round(float((arr >= FAR_THRESHOLD).mean()), 4),
            "rate_ge_0.78": round(float((arr >= NEAR_THRESHOLD).mean()), 4),
        }

    depth_prob_corr = float(np.corrcoef(corr_depths, corr_probs)[0, 1]) if len(corr_depths) > 2 else 0.0

    report = {
        "model": str(MODELS_DIR / "person_detect.tflite"),
        "arch": arch,
        "reference_scores": {"person_bmp": round(p_ref, 6), "no_person_bmp": round(n_ref, 6)},
        "thresholds": {"far": FAR_THRESHOLD, "near": NEAR_THRESHOLD},
        "eval_time_s": round(elapsed_s, 2),
        "edge_real_summary": edge_summary,
        "bayer_ab_comparison": {
            "mean_pos_prob_delta_fixed_minus_current": round(float(np.mean(bayer_pos_deltas)), 4),
            "mean_neg_prob_delta_fixed_minus_current": round(float(np.mean(bayer_neg_deltas)), 4),
        },
        "test_depth_by_zone": zone_summary,
        "test_depth_by_pose": pose_summary,
        "person_prob_vs_depth_pearson_r": round(depth_prob_corr, 4),
    }
    (DATASET_DIR / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write Markdown summary report
    md_lines = [
        "# MT8183 VP6 `person_detect.tflite` Edge-Case & Depth Audit",
        "",
        f"- **Model:** `mobilenet_v1_0.25_96_int8` ({arch['layers']} ops, {arch['total_macs']:,} MACs, {arch['total_weights']:,} INT8 weights)",
        f"- **Bit-Exact Check:** `person.bmp = {p_ref:.4f}`, `no_person.bmp = {n_ref:.4f}`",
        "",
        "## Part 1: Real-Perturbation Edge Cases (`edge_real/`)",
        "",
        "| Scenario | Pos Recall (>=0.52) | Near Wake (>=0.78) | Pos Mean Prob | Neg FPR (>=0.52) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for scen, m in edge_summary.items():
        r_far = f"{m['recall_far_0.52']*100:.1f}%" if "recall_far_0.52" in m else "—"
        r_near = f"{m['recall_near_0.78']*100:.1f}%" if "recall_near_0.78" in m else "—"
        p_mean = f"{m['pos_mean_prob']:.3f}" if "pos_mean_prob" in m else "—"
        fpr = f"{m['fpr_far_0.52']*100:.1f}%" if "fpr_far_0.52" in m else "—"
        md_lines.append(f"| `{scen}` | {r_far} | {r_near} | {p_mean} | {fpr} |")
    md_lines += [
        "",
        f"- **Bayer Subsampling Fix Gain (`06b` vs `06a`):** Pos Δ = `{report['bayer_ab_comparison']['mean_pos_prob_delta_fixed_minus_current']:+.4f}`, Neg Δ = `{report['bayer_ab_comparison']['mean_neg_prob_delta_fixed_minus_current']:+.4f}`",
        "",
        "## Part 2: Synthetic 2.5D Metric Depth Zones (`test_depth/`)",
        "",
        f"- **Pearson r (`person_prob` vs true `min_person_depth_m`):** `{depth_prob_corr:.3f}`",
        "",
        "| True Distance Zone | Count | Mean `person_prob` | >= 0.52 Rate | >= 0.78 Rate |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for z, m in zone_summary.items():
        md_lines.append(
            f"| `{z}` | {m['count']} | {m['mean_prob']:.3f} | {m['rate_ge_0.52']*100:.1f}% | {m['rate_ge_0.78']*100:.1f}% |"
        )
    (DATASET_DIR / "EVAL_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Build visual contact sheet PNG (edge_real top 2 rows + test_depth image/depth pairs bottom 2 rows)
    tile_w, tile_h = 112, 126
    cols = 6
    rows = 4
    sheet = Image.new("RGB", (cols * tile_w + 16, rows * tile_h + 44), (18, 20, 28))
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 10), "edge_real: Live INT8 Edge Cases (prob)  |  Bottom: Synth 2.5D Gray + Metric Depth", fill=(235, 240, 250))

    edge_picks = [
        ("01_baseline_clean", 0),
        ("02_low_light_high_gain", 0),
        ("04_harsh_backlight", 0),
        ("06a_bayer_bug_current", 0),
        ("06b_bayer_fixed_quad", 0),
        ("08_distant_person_far", 0),
        ("09_off_center_edge_clip", 0),
        ("10_partial_occlusion_lower", 0),
        ("11_extreme_closeup", 0),
        ("12_motion_blur", 0),
        ("13_rotation_tilt", 0),
        ("14_hard_negative_empty", 0),
    ]
    for idx, (scen, pos_i) in enumerate(edge_picks):
        items = by_scen[scen]
        rec = items[pos_i]
        r_idx, c_idx = idx // cols, idx % cols
        x = 8 + c_idx * tile_w
        y = 34 + r_idx * tile_h
        im = Image.open(edge_dir / str(rec["image_path"])).convert("RGB")
        sheet.paste(im, (x + 8, y + 4))
        short = scen.split("_", 1)[1][:13]
        prob = float(rec["person_prob"])
        col = (120, 245, 175) if prob >= 0.52 else (255, 120, 120)
        if int(rec["person_present"]) == 0:
            col = (160, 200, 255) if prob < 0.52 else (255, 120, 120)
        dr.text((x + 6, y + 104), f"{short} {prob:.2f}", fill=col)

    # Bottom 2 rows: 6 pairs of (gray96 | metric depth) from test_depth/
    pair_picks = []
    for target_z in ("near", "mid", "far", "empty", "near", "mid"):
        cand = next((r for r in td_rows if r["zone"] == target_z and r not in pair_picks), td_rows[0])
        pair_picks.append(cand)

    for pidx, rec in enumerate(pair_picks):
        pair_col = (pidx % 3) * 2
        row_i = 2 + (pidx // 3)
        x = 8 + pair_col * tile_w
        y = 34 + row_i * tile_h
        im_g = Image.open(td_dir / str(rec["image_path"])).convert("RGB")
        dep_mm = np.asarray(Image.open(td_dir / str(rec["depth_path"])), dtype=np.uint16)
        im_d = Image.fromarray(_depth_to_rgb(dep_mm), mode="RGB")
        sheet.paste(im_g, (x + 8, y + 4))
        sheet.paste(im_d, (x + tile_w + 8, y + 4))
        dr.text((x + 8, y + 104), f"{rec['zone']} p={float(rec['person_prob']):.2f}", fill=(240, 242, 248))
        dr.text((x + tile_w + 8, y + 104), f"z={float(rec['min_person_depth_m']):.2f}m", fill=(255, 210, 120))

    sheet.save(DATASET_DIR / "contact_sheet.png")
    print((DATASET_DIR / "EVAL_REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
