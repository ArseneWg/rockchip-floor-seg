#!/usr/bin/env python3
"""
Symmetric Confidence Threshold Sweep Tool (0.80 -> 0.50).

Evaluates BOTH positive gains (Floor IoU, Floor Unknown hole reduction, active obstacle recall)
AND negative risks (Obstacle-as-Floor FP%, B1 glare, B2 baseboard climb, B4B swallowed blobs)
under exact C++ ProbabilitySum + 8-connected <=12 px speck suppression.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from alarms_5bucket import (
    measure_baseboard_climb,
    measure_high_wall_glare,
    measure_swallowed_rigid_blobs,
    prob_sum_postproc,
)

THRESHOLDS = [0.80, 0.70, 0.65, 0.60, 0.55, 0.50]


def apply_gate(sem_lbl: np.ndarray, sem_conf: np.ndarray, thr: float, dyn_thr: float = 0.15) -> np.ndarray:
    out = np.full(sem_lbl.shape, 255, dtype=np.uint8)
    out[(sem_lbl == 0) & (sem_conf >= thr)] = 0
    out[(sem_lbl == 1) & (sem_conf >= thr)] = 1
    out[(sem_lbl == 2) & (sem_conf >= dyn_thr)] = 4
    return out


def main():
    ap = argparse.ArgumentParser(description="Symmetric confidence threshold sweep on image/mask pairs")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--masks-dir", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()

    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    stats = {
        t: {"n": 0, "gt_fl": 0, "gt_obs": 0, "tp_fl": 0, "fp_fl": 0, "unk_fl": 0, "obs_tp": 0, "b1": 0, "b2": 0, "b4b": 0}
        for t in THRESHOLDS
    }

    for mp in sorted(args.masks_dir.glob("*.png")):
        ip = next((args.images_dir / f"{mp.stem}{e}" for e in (".jpg", ".jpeg", ".png") if (args.images_dir / f"{mp.stem}{e}").exists()), None)
        if ip is None:
            continue
        rgb = cv2.resize(cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB), (512, 384), interpolation=cv2.INTER_LINEAR)
        gt = cv2.resize(cv2.imread(str(mp), cv2.IMREAD_UNCHANGED), (256, 192), interpolation=cv2.INTER_NEAREST)
        x = ((rgb.astype(np.float32) - mean) / std).transpose(2, 0, 1)[None]
        lg = sess.run(["logits"], {"input_rgb": x})[0][0]
        sem, conf = prob_sum_postproc(lg)
        gt_fl = gt == 0
        gt_obs = (gt >= 1) & (gt <= 4)

        for t in THRESHOLDS:
            g = apply_gate(sem, conf, t)
            s = stats[t]
            s["n"] += 1
            s["gt_fl"] += int(gt_fl.sum())
            s["gt_obs"] += int(gt_obs.sum())
            s["tp_fl"] += int(((g == 0) & gt_fl).sum())
            s["fp_fl"] += int(((g == 0) & gt_obs).sum())
            s["unk_fl"] += int(((g == 255) & gt_fl).sum())
            s["obs_tp"] += int((((g == 1) | (g == 4)) & gt_obs).sum())
            if measure_high_wall_glare(g, gt) > 150:
                s["b1"] += 1
            if measure_baseboard_climb(g, gt)["triggered"]:
                s["b2"] += 1
            if measure_swallowed_rigid_blobs(g, gt)["triggered"]:
                s["b4b"] += 1

    report = {}
    print(f"{'Gate':<8} | {'FlIoU%':>6} | {'FlUnk%':>6} | {'ObsFP%':>6} | {'ObsRec%':>7} | {'B1':>3} {'B2':>3} {'B4B':>3}")
    print("-" * 60)
    for t in THRESHOLDS:
        s = stats[t]
        fl_iou = 100.0 * s["tp_fl"] / max(1, s["gt_fl"] + s["fp_fl"])
        fl_unk = 100.0 * s["unk_fl"] / max(1, s["gt_fl"])
        obs_fp = 100.0 * s["fp_fl"] / max(1, s["gt_obs"])
        obs_rec = 100.0 * s["obs_tp"] / max(1, s["gt_obs"])
        report[f"{t:.2f}"] = {
            "frames": s["n"],
            "fl_iou": round(fl_iou, 3),
            "fl_unk_pct": round(fl_unk, 3),
            "obs_fp_pct": round(obs_fp, 3),
            "obs_rec_pct": round(obs_rec, 3),
            "b1": s["b1"],
            "b2": s["b2"],
            "b4b": s["b4b"],
        }
        print(f"{t:<8.2f} | {fl_iou:6.2f} | {fl_unk:6.2f} | {obs_fp:6.3f} | {obs_rec:7.2f} | {s['b1']:3d} {s['b2']:3d} {s['b4b']:3d}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
