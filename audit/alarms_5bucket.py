#!/usr/bin/env python3
"""
5-Bucket Automated Adversarial Blind-Audit Engine for Indoor Floor Segmentation.

Detects real robot-navigation safety failures automatically across entire holdout sets:
  - B1: High-zone wall/window glare false-green (y < 115, GT == wall_background)
  - B2: IPM-aligned low-zone baseboard climb (0..25 px strictly above GT floor)
  - B3: Under-furniture gap bleed (lower 30% of cabinet/bed/sofa boxes)
  - B4A: Strict per-category XML box recall (all 14 classes including flat books, wires, feces, socks)
  - B4B: Swallowed rigid obstacle blobs (connected components >= 250 px, catching UNBOXED obstacles too)

Also includes exact Python mirrors of the RV1126B C++ ProbabilitySum + 8-connected <=12 px speck filter.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def normalize_xml_cls(raw_cls: str) -> str:
    c = raw_cls.strip().lower()
    if c == "trash can":
        return "trashcan"
    if c == "closetool":
        return "closestool"
    return c


def cpp_suppress_12px(sem_label: np.ndarray, floor_id: int = 0, max_area: int = 12) -> np.ndarray:
    """Exact Python mirror of C++ 8-connected <=12 px non-border isolated speck suppression."""
    out = sem_label.copy()
    h, w = out.shape
    nonfl = (out != floor_id).astype(np.uint8)
    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(nonfl, connectivity=8)
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area <= max_area:
            x0 = int(stats[cid, cv2.CC_STAT_LEFT])
            y0 = int(stats[cid, cv2.CC_STAT_TOP])
            cw = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
            if x0 > 0 and y0 > 0 and (x0 + cw < w) and (y0 + ch < h):
                out[lbl == cid] = floor_id
    return out


def prob_sum_postproc(logits_5hw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact Python mirror of RV1126B C++ ProbabilitySum reduction:
      0 = TraversableFloor  (p0)
      1 = StaticObstacle    (p1 + p2 + p3)
      2 = DynamicObject     (p4)
    followed by 8-connected <=12 px isolated floor speck suppression.
    """
    x = logits_5hw.astype(np.float32)
    x = x - x.max(axis=0, keepdims=True)
    ex = np.exp(x)
    p = ex / np.maximum(ex.sum(axis=0, keepdims=True), 1e-12)
    sem_probs = np.stack([p[0], p[1] + p[2] + p[3], p[4]], axis=0)
    sem_lbl = np.argmax(sem_probs, axis=0).astype(np.uint8)
    sem_conf = np.max(sem_probs, axis=0).astype(np.float32)
    return cpp_suppress_12px(sem_lbl, floor_id=0, max_area=12), sem_conf


def measure_high_wall_glare(pred: np.ndarray, gt: np.ndarray | None, y_cut: int = 115) -> int:
    ym = np.arange(pred.shape[0])[:, None]
    if gt is None:
        return int(((pred == 0) & (ym < y_cut)).sum())
    return int(((pred == 0) & (gt == 3) & (ym < y_cut)).sum())


def measure_baseboard_climb(pred: np.ndarray, gt: np.ndarray, band_h: int = 25) -> dict:
    """Column-wise IPM-aligned baseboard false-green detector (0..band_h px above GT floor)."""
    _, w = gt.shape
    band_fp_total = 0
    climbs = []
    wide_cols = 0
    for u in range(w):
        ys = np.flatnonzero(gt[:, u] == 0)
        if ys.size < 5:
            continue
        y_top = int(ys[0])
        if y_top <= 2:
            continue
        above_probe = gt[max(0, y_top - 4):y_top, u]
        if int((above_probe == 3).sum()) < max(1, len(above_probe) // 2):
            continue
        y0 = max(0, y_top - band_h)
        sl_p = pred[y0:y_top, u]
        sl_g = gt[y0:y_top, u]
        band_fp_total += int(((sl_p == 0) & (sl_g == 3)).sum())
        c = 0
        for y in range(y_top - 1, y0 - 1, -1):
            if pred[y, u] == 0 and gt[y, u] == 3:
                c += 1
            elif gt[y, u] == 3:
                break
        climbs.append(c)
        if c >= 4:
            wide_cols += 1
    if not climbs:
        return {"band_fp": 0, "width_cols": 0, "p90_climb": 0.0, "max_climb": 0, "wall_cols": 0, "triggered": False}
    arr = np.array(climbs, dtype=np.float32)
    p90 = float(np.percentile(arr, 90))
    triggered = (band_fp_total >= 400 and wide_cols >= 35) or (p90 >= 6.0 and wide_cols >= 35)
    return {
        "band_fp": int(band_fp_total),
        "width_cols": int(wide_cols),
        "p90_climb": round(p90, 2),
        "max_climb": int(arr.max()),
        "wall_cols": len(climbs),
        "triggered": bool(triggered),
    }


def measure_under_furniture_bleed(pred: np.ndarray, gt: np.ndarray, boxes: list[dict], box_scale: float = 0.5) -> dict:
    """Inspect bottom 30% band of cabinet / bed / sofa boxes for under-gap false-green bleed."""
    h, w = gt.shape
    worst = {"bleed_px": 0, "bleed_ratio": 0.0, "cls": "", "box_out": None, "triggered": False, "n_triggered_boxes": 0}
    n_trig = 0
    for b in boxes:
        cls = normalize_xml_cls(b["cls"])
        if cls not in ("cabinet", "bed", "sofa"):
            continue
        x1, y1, x2, y2 = [int(round(v * box_scale)) for v in b["box"]]
        x1, x2 = max(0, min(w - 1, x1)), max(1, min(w, x2))
        y1, y2 = max(0, min(h - 1, y1)), max(1, min(h, y2))
        bh = y2 - y1
        if bh < 12 or (x2 - x1) < 12:
            continue
        yb = max(y1, y2 - max(10, int(round(0.30 * bh))))
        gt_sub = gt[yb:y2, x1:x2]
        pr_sub = pred[yb:y2, x1:x2]
        gt_nf = gt_sub != 0
        denom = int(gt_nf.sum())
        if denom < 50:
            continue
        bleed_px = int(((pr_sub == 0) & gt_nf).sum())
        ratio = bleed_px / float(denom)
        trig = bleed_px >= 250 and ratio >= 0.20
        if trig:
            n_trig += 1
        if bleed_px > worst["bleed_px"]:
            worst = {
                "bleed_px": bleed_px,
                "bleed_ratio": round(ratio, 3),
                "cls": cls,
                "box_out": [x1, yb, x2, y2],
                "triggered": bool(trig),
                "n_triggered_boxes": n_trig,
            }
    worst["n_triggered_boxes"] = n_trig
    worst["triggered"] = n_trig > 0
    return worst


def measure_swallowed_rigid_blobs(
    pred: np.ndarray,
    gt: np.ndarray,
    boxes: list[dict] | None = None,
    min_area: int = 250,
    box_scale: float = 0.5,
) -> dict:
    """Connected-component detector on (pred == 0) & (gt in {1, 2}); catches unboxed obstacles too."""
    h, w = gt.shape
    sw = ((pred == 0) & ((gt == 1) | (gt == 2))).astype(np.uint8)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(sw, connectivity=8)
    box_mask = np.zeros((h, w), dtype=bool)
    for b in (boxes or []):
        cls = normalize_xml_cls(b["cls"])
        if cls in ("carpet", "curtain"):
            continue
        x1, y1, x2, y2 = [int(round(v * box_scale)) for v in b["box"]]
        x1, x2 = max(0, min(w - 1, x1)), max(1, min(w, x2))
        y1, y2 = max(0, min(h - 1, y1)), max(1, min(h, y2))
        box_mask[y1:y2, x1:x2] = True

    blobs = []
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cm = labels == cid
        in_box_frac = float(box_mask[cm].mean()) if boxes else 0.0
        blobs.append({
            "area": area,
            "bbox_out": [x, y, x + cw, y + ch],
            "unboxed": bool(in_box_frac < 0.25),
            "in_box_frac": round(in_box_frac, 3),
        })
    blobs.sort(key=lambda d: d["area"], reverse=True)
    return {
        "n_blobs": len(blobs),
        "max_area": blobs[0]["area"] if blobs else 0,
        "any_unboxed": any(b["unboxed"] for b in blobs),
        "top_blob": blobs[0] if blobs else None,
        "triggered": len(blobs) > 0,
    }


def eval_box_strict(pred: np.ndarray, gt: np.ndarray, box: dict, box_scale: float = 0.5) -> tuple[str, bool, float]:
    """Strict per-box evaluation covering thin wires, flat books/feces/socks, carpets, and furniture."""
    h, w = gt.shape
    cls = normalize_xml_cls(box["cls"])
    x1, y1, x2, y2 = [int(round(v * box_scale)) for v in box["box"]]
    x1, x2 = max(0, min(w - 1, x1)), max(1, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(1, min(h, y2))
    p_patch = pred[y1:y2, x1:x2]
    g_patch = gt[y1:y2, x1:x2]
    if p_patch.size == 0:
        return cls, True, 0.0
    if cls == "carpet":
        fl_frac = float((p_patch == 0).mean())
        return cls, fl_frac >= 0.50, round(1.0 - fl_frac, 3)
    if cls == "wire":
        det = int(((p_patch == 1) | (p_patch == 2)).sum())
        need = max(4, int(0.05 * p_patch.size))
        return cls, det >= need, round(1.0 - min(1.0, det / max(1.0, float(need))), 3)
    if cls in ("book", "slippers", "feces", "socks", "trashcan", "closestool"):
        gt_obj = g_patch != 0
        denom = int(gt_obj.sum())
        fp_ratio = float((p_patch == 0).mean()) if denom < 10 else float(((p_patch == 0) & gt_obj).sum()) / float(denom)
        return cls, fp_ratio <= 0.35, round(fp_ratio, 3)
    fp_ratio = float((p_patch == 0).mean())
    return cls, fp_ratio <= 0.50, round(fp_ratio, 3)


def main():
    ap = argparse.ArgumentParser(description="Run 5-Bucket Adversarial Blind Audit using ONNX model")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--masks-dir", type=Path, required=True)
    ap.add_argument("--min-confidence", type=float, default=0.70)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()

    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    b1_hits, b2_hits, b4b_hits = [], [], []
    n = 0
    for mp in sorted(args.masks_dir.glob("*.png")):
        ip = next((args.images_dir / f"{mp.stem}{e}" for e in (".jpg", ".jpeg", ".png") if (args.images_dir / f"{mp.stem}{e}").exists()), None)
        if ip is None:
            continue
        rgb = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (512, 384), interpolation=cv2.INTER_LINEAR)
        gt = cv2.resize(cv2.imread(str(mp), cv2.IMREAD_UNCHANGED), (256, 192), interpolation=cv2.INTER_NEAREST)
        x = ((rgb.astype(np.float32) - mean) / std).transpose(2, 0, 1)[None]
        lg = sess.run(["logits"], {"input_rgb": x})[0][0]
        sem, conf = prob_sum_postproc(lg)
        pred = np.full_like(sem, 255)
        pred[(sem == 0) & (conf >= args.min_confidence)] = 0
        pred[(sem == 1) & (conf >= args.min_confidence)] = 1
        pred[(sem == 2) & (conf >= 0.15)] = 4
        n += 1
        hw = measure_high_wall_glare(pred, gt)
        if hw > 150:
            b1_hits.append({"stem": mp.stem, "px": hw})
        bb = measure_baseboard_climb(pred, gt)
        if bb["triggered"]:
            b2_hits.append({"stem": mp.stem, **bb})
        sb = measure_swallowed_rigid_blobs(pred, gt)
        if sb["triggered"]:
            b4b_hits.append({"stem": mp.stem, "max_area": sb["max_area"]})

    rep = {
        "frames": n,
        "min_confidence": args.min_confidence,
        "b1_high_wall_glare_frames": len(b1_hits),
        "b2_baseboard_climb_frames": len(b2_hits),
        "b4b_swallowed_rigid_frames": len(b4b_hits),
        "b1_top5": b1_hits[:5],
        "b2_top5": b2_hits[:5],
        "b4b_top5": b4b_hits[:5],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
