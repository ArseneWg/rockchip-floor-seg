#!/usr/bin/env python3
"""
Pair locally obtained sweeping-robot RGB images with the released derivative archive
`robot6000_floor5_purified_masks_v4_2.tar.gz` to produce a manifest ready for `training/train.py`
and `audit/alarms_5bucket.py`.

Applies exact v4.3 purification & oversampling rules:
  - Excludes all 60 Gate-1 poison training stems from `r6k_poison_excluded_v4_1.json`
  - Oversamples verified-clean Class-4 dynamic frames (3x), flat `book` frames (3x),
    `wire` frames (3x), `carpet` frames (2x), and `feces`/`socks` hazards (2x)
  - Keeps `val` (250) and `blind` (500, Golden GT) strictly separated with zero leakage
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Build training/val/blind manifest from purified 5-class mask pack")
    ap.add_argument("--images-dir", type=Path, required=True, help="Directory containing 000001.jpg..006000.jpg")
    ap.add_argument("--masks-pack-dir", type=Path, required=True, help="Extracted robot6000_floor5_purified_masks_v4_2 dir")
    ap.add_argument("--output-manifest", type=Path, required=True)
    ap.add_argument("--book-boost", type=int, default=3)
    ap.add_argument("--wire-boost", type=int, default=3)
    ap.add_argument("--carpet-boost", type=int, default=2)
    ap.add_argument("--c4-boost", type=int, default=3)
    ap.add_argument("--hazard-boost", type=int, default=2)
    ap.add_argument("--require-images", action="store_true", help="Fail if any image file is missing on disk")
    args = ap.parse_args()

    pack = args.masks_pack_dir.resolve()
    img_dir = args.images_dir.resolve()
    man = json.loads((pack / "robot6000_v4_manifest.json").read_text(encoding="utf-8"))
    excl = json.loads((pack / "r6k_poison_excluded_v4_1.json").read_text(encoding="utf-8"))
    poison_train = set(excl["excluded_train_stems"])
    clean_c4_train = set(excl.get("clean_c4_train_stems", []))

    masks_dir = pack / "masks_5c"
    golden_dir = pack / "masks_5c_golden_blind500"

    train_out, val_out, blind_out = [], [], []
    skipped_poison = skipped_missing = book_boosted = wire_boosted = carpet_boosted = c4_boosted = hazard_boosted = 0

    for rec in man["train"]:
        stem = rec["stem"]
        if stem in poison_train:
            skipped_poison += 1
            continue
        ip = img_dir / rec["file"]
        mp = masks_dir / f"{stem}.png"
        if not mp.exists() or (args.require_images and not ip.exists()):
            skipped_missing += 1
            continue
        b_cls = {b["cls"].strip().lower() for b in rec.get("boxes", [])}
        repeat = 1
        if stem in clean_c4_train:
            repeat = max(1, args.c4_boost)
            c4_boosted += 1
        elif "book" in b_cls:
            repeat = max(1, args.book_boost)
            book_boosted += 1
        elif "wire" in b_cls:
            repeat = max(1, args.wire_boost)
            wire_boosted += 1
        elif "carpet" in b_cls:
            repeat = max(1, args.carpet_boost)
            carpet_boosted += 1
        elif any(c in ("feces", "socks") for c in b_cls):
            repeat = max(1, args.hazard_boost)
            hazard_boosted += 1
        train_out.append({"stem": stem, "image": str(ip), "mask": str(mp), "domain": "robot6000", "repeat": repeat})

    for split_name, dst_list, use_golden in (("val", val_out, False), ("blind", blind_out, True)):
        for rec in man[split_name]:
            stem = rec["stem"]
            ip = img_dir / rec["file"]
            gp = golden_dir / f"{stem}.png"
            mp = gp if (use_golden and gp.exists()) else (masks_dir / f"{stem}.png")
            if not mp.exists() or (args.require_images and not ip.exists()):
                continue
            dst_list.append({
                "stem": stem,
                "image": str(ip),
                "mask": str(mp),
                "domain": f"r6k_{split_name}",
                "boxes": rec.get("boxes", []),
            })

    payload = {
        "source_pack": pack.name,
        "stats": {
            "train_unique": len(train_out),
            "train_effective_with_boost": sum(r["repeat"] for r in train_out),
            "val": len(val_out),
            "blind_golden": len(blind_out),
            "excluded_poison_train": skipped_poison,
            "c4_boosted": c4_boosted,
            "book_boosted": book_boosted,
            "wire_boosted": wire_boosted,
            "carpet_boosted": carpet_boosted,
            "hazard_boosted": hazard_boosted,
            "skipped_missing": skipped_missing,
        },
        "train": train_out,
        "val": val_out,
        "blind": blind_out,
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("PREPARED_MANIFEST:", json.dumps(payload["stats"], indent=2))


if __name__ == "__main__":
    main()
