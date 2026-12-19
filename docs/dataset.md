# Purified 5-Class Floor Segmentation Dataset Guide

## Overview & Licensing Boundary

To respect third-party image copyrights and privacy while openly sharing our highest-value engineering work, **`rockchip-floor-seg` releases ONLY our original derivative pixel-level segmentation masks, purification lists, Golden Blind GT overrides, and zero-leakage split manifests** — **no third-party raw RGB images are redistributed**.

Download **`robot6000_floor5_purified_masks_v4_2.tar.gz`** (`8.90 MB`, Apache-2.0) from [GitHub Release `v4.2.0`](https://github.com/ArseneWg/rockchip-floor-seg/releases/tag/v4.2.0).

## Archive Contents

| Path Inside Archive | Count / Details | Purpose |
| :--- | :--- | :--- |
| `masks_5c/*.png` | `5,989` PNGs (`256×192`, `uint8`) | Grounded-SAM2 + Two-Gate purified 5-class semantic masks |
| `masks_5c_golden_blind500/*.png` | `500` PNGs (`256×192`, `uint8`) | Hand-audited Golden Blind GT (`15` glossy-tile reflection GT bugs fixed) |
| `r6k_poison_excluded_v4_1.json` | `60` poison stems + `103` clean `Class 4` stems | Automated Gate-1 exclusion list + verified dynamic oversampling list |
| `robot6000_v4_manifest.json` | `train=5,239` / `val=250` / `blind=500` | Strict zero-leakage split + normalized 14-class hazard bounding boxes |

## 5-Class Pixel ID Schema

| Pixel Value | Class Name | Navigation Role (`ProbabilitySum`) | Notes |
| :---: | :--- | :--- | :--- |
| `0` | `traversable_floor` | `TraversableFloor` | Open floor & flat traversable rugs/carpets |
| `1` | `rigid_obstacle` | `StaticObstacle` | Furniture, boxes, shoes, flat books, cushions, appliances |
| `2` | `thin_hazard` | `StaticObstacle` | Wires/cables, chair/stool legs, feces, socks, thin hazards |
| `3` | `wall_background` | `StaticObstacle` | Walls, baseboards, closed doors, curtains (unified across domains) |
| `4` | `dynamic_person_pet` | `DynamicObject` | Humans, feet/legs, pets (purified to remove `88` false-dynamic furniture frames) |
| `255` | `ignore` | Excluded from loss | Unlabeled/invalid boundary pixels |

## Purification Summary Applied to `v4.2` / `v4.3`

Before training `v4.2` and `v4.3`:
- **`60` poison training frames excluded** (high-zone wall/window false-green & severe mask corruption).
- **`355` curtain masks unified** (`Class 1 → Class 3` for cross-domain semantic consistency).
- **`88` false-dynamic furniture masks fixed** (chairs/stools mislabeled as `Class 4`).
- **`346 / 346` flat `book` boxes verified 100% clean** and oversampled `3×` (`v4.3` additionally boosts `wire` to `3×` and `carpet` to `2×`).
- **`15` Golden Blind-500 GT errors corrected** (`14` SAM2 glossy-tile mirror reflections mistakenly labeled as solid obstacles + `1` missed flat red carpet).

## Pairing With Locally Obtained Raw Images

1. Obtain the public low-angle sweeping-robot 6,000-image indoor dataset (`JPEGImages/000001.jpg ... 006000.jpg`) directly from its original upstream release (no upstream license is attached, so raw images are **not** mirrored in this repository):
   - Upstream archive (`robot6000.zip`, `~1.01 GB`): `https://github.com/MORAN-ASLDK/Pubilc-datasets/releases/download/v1.0/robot6000.zip`
2. Extract our derivative mask archive:
   ```bash
   mkdir -p data/r6k_masks_v42
   tar -xzf robot6000_floor5_purified_masks_v4_2.tar.gz -C data/r6k_masks_v42
   ```
3. Generate a ready-to-train manifest (automatically dropping the `60` poison frames and applying exact `v4.3` `3× book` / `3× wire` / `3× clean dynamic` / `2× carpet-feces-socks` oversampling):
   ```bash
   python training/prepare_robot6000_manifest.py \
     --images-dir /path/to/robot6000/JPEGImages \
     --masks-pack-dir data/r6k_masks_v42 \
     --output-manifest data/r6k_train_val_manifest.json
   ```
4. Launch clean training directly with `training/train.py`:
   ```bash
   python training/train.py \
     --manifest data/r6k_train_val_manifest.json \
     --output-dir outputs/v4_2_repro
   ```
