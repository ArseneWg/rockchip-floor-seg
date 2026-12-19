#!/usr/bin/env python3
"""
Gate-1 Label Purification & Poison-Mask X-Ray Scanner.

Scans 100% of training image/mask pairs BEFORE GPU training to flag:
  1. High-zone wall/window/glare false-green bleed (GT == 0 above y_cut, e.g. y < 105 @ 256x192).
  2. Corrupt / blacked-out / ISP color-glitched frames (mean luma < 10) or collapsed floor (< 2.5%).
  3. Office HSV poison bleed (optional `--office-hsv-check`): warm brown wooden baseboard bleed or
     dark-green frosted glass bleed merged inside GT == 0 floor.
  4. Suspicious isolated Class-4 (DynamicPersonPet) blobs that may be mislabeled chairs/furniture.
Outputs a deterministic JSON exclusion/audit report plus an optional visual contact sheet.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def scan_dataset(
    images_dir: Path,
    masks_dir: Path,
    y_cut: int = 105,
    high_green_threshold_px: int = 300,
    min_luma: float = 10.0,
    office_hsv_check: bool = False,
    contact_sheet_out: Path | None = None,
) -> dict:
    mask_files = sorted(masks_dir.glob("*.png"))
    flagged_high_green = []
    flagged_dark = []
    flagged_office_bleed = []
    flagged_c4 = []
    checked = 0
    vis_tiles = []

    for mp in mask_files:
        stem = mp.stem
        ip = None
        for ext in (".jpg", ".jpeg", ".png"):
            cand = images_dir / f"{stem}{ext}"
            if cand.exists():
                ip = cand
                break
        if ip is None:
            continue
        checked += 1
        rgb = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        msk = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if rgb is None or msk is None:
            continue

        luma = float(rgb.mean())
        if luma < min_luma:
            flagged_dark.append({"stem": stem, "luma": round(luma, 2)})
            continue

        mh, mw = msk.shape[:2]
        y_cut_scaled = int(round(y_cut * mh / 192.0))
        hi_green = int(((msk == 0) & (np.arange(mh)[:, None] < y_cut_scaled)).sum())
        if hi_green >= high_green_threshold_px:
            flagged_high_green.append({"stem": stem, "hi_green_px": hi_green})
            if contact_sheet_out is not None and len(vis_tiles) < 16:
                ov = cv2.resize(rgb, (256, 192), interpolation=cv2.INTER_AREA).astype(np.float32)
                ms = cv2.resize(msk, (256, 192), interpolation=cv2.INTER_NEAREST)
                ov[ms == 0] = ov[ms == 0] * 0.5 + np.array([40, 220, 80]) * 0.5
                ov[(ms == 0) & (np.arange(192)[:, None] < y_cut)] = [255, 40, 220]
                bgr = cv2.cvtColor(np.clip(ov, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                cv2.rectangle(bgr, (0, 0), (256, 20), (16, 16, 16), -1)
                cv2.putText(bgr, f"POISON {stem} hiG={hi_green}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
                vis_tiles.append(bgr)

        if office_hsv_check:
            fl = msk == 0
            fl_frac = float(fl.mean())
            rgb_m = cv2.resize(rgb, (mw, mh), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(rgb_m, cv2.COLOR_RGB2HSV)
            h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            brown_in_fl = (fl & (h_ch >= 8) & (h_ch <= 28) & (s_ch >= 65) & (v_ch >= 35) & (v_ch <= 175)).astype(np.uint8)
            nb, _, stb, _ = cv2.connectedComponentsWithStats(brown_in_fl, connectivity=8)
            brown_px = sum(int(stb[i, cv2.CC_STAT_AREA]) for i in range(1, nb) if int(stb[i, cv2.CC_STAT_AREA]) >= 80)
            yy = np.arange(mh)[:, None]
            green_in_fl = (fl & (yy < int(mh * 0.78)) & (h_ch >= 62) & (h_ch <= 102) & (s_ch >= 28) & (v_ch >= 35) & (v_ch <= 135)).astype(np.uint8)
            ng, _, stg, _ = cv2.connectedComponentsWithStats(green_in_fl, connectivity=8)
            green_px = sum(int(stg[i, cv2.CC_STAT_AREA]) for i in range(1, ng) if int(stg[i, cv2.CC_STAT_AREA]) >= 100)
            if fl_frac < 0.025 or fl_frac > 0.46 or brown_px >= 380 or green_px >= 380:
                flagged_office_bleed.append({
                    "stem": stem,
                    "fl_frac": round(fl_frac, 4),
                    "brown_baseboard_px": brown_px,
                    "green_glass_px": green_px,
                })

        c4_px = int((msk == 4).sum())
        if c4_px >= 250:
            flagged_c4.append({"stem": stem, "c4_px": c4_px})

    flagged_high_green.sort(key=lambda d: d["hi_green_px"], reverse=True)
    flagged_c4.sort(key=lambda d: d["c4_px"], reverse=True)

    if contact_sheet_out is not None and vis_tiles:
        cols = 4
        while len(vis_tiles) % cols != 0:
            vis_tiles.append(np.zeros_like(vis_tiles[0]))
        rows = [np.hstack(vis_tiles[i:i + cols]) for i in range(0, len(vis_tiles), cols)]
        contact_sheet_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(contact_sheet_out), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    return {
        "checked_pairs": checked,
        "y_cut_192": y_cut,
        "high_green_threshold_px": high_green_threshold_px,
        "excluded_high_green_count": len(flagged_high_green),
        "excluded_dark_count": len(flagged_dark),
        "excluded_office_bleed_count": len(flagged_office_bleed),
        "c4_review_candidates_count": len(flagged_c4),
        "excluded_high_green": flagged_high_green,
        "excluded_dark": flagged_dark,
        "excluded_office_bleed": flagged_office_bleed,
        "c4_top25_for_manual_audit": flagged_c4[:25],
    }


def main():
    ap = argparse.ArgumentParser(description="Gate-1 Poison-Mask X-Ray Scanner")
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--masks-dir", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    ap.add_argument("--contact-sheet", type=Path, default=None)
    ap.add_argument("--y-cut", type=int, default=105)
    ap.add_argument("--high-green-px", type=int, default=300)
    ap.add_argument("--office-hsv-check", action="store_true", help="Enable v4.3 brown baseboard / frosted glass HSV bleed detector")
    args = ap.parse_args()

    report = scan_dataset(
        args.images_dir,
        args.masks_dir,
        y_cut=args.y_cut,
        high_green_threshold_px=args.high_green_px,
        office_hsv_check=args.office_hsv_check,
        contact_sheet_out=args.contact_sheet,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Scanned {report['checked_pairs']} pairs | "
        f"high_green_poison={report['excluded_high_green_count']} | "
        f"dark={report['excluded_dark_count']} | "
        f"c4_review={report['c4_review_candidates_count']}"
    )


if __name__ == "__main__":
    main()
