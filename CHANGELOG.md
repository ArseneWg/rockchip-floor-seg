# Changelog

All notable releases of **rockchip-floor-seg** are documented here, following our symmetric zero-confirmation-bias evaluation standard (reporting both gains and honest residual trade-offs across all blind holdout domains).

---

## [v4.3.0] — 2026-12-20

**Drop-in RV1126B INT8 Upgrade** (identical `12.57 MB` binary size, identical `512×384 NHWC UINT8 → 1×5×192×256 NCHW INT8` I/O tensor contract, zero C++ code changes required, preserves `min_confidence = 0.70`).

### What Changed (Engineering & Algorithmic Upgrades)
1. **Automated Full-Drive Hard-Example Mining + Office-Tuned Gate-1 Purification**:
   - Scanned `23,811` real low-angle color chassis frames (`stride=2`, `11,906` frames) with `v4.2` to uncover long-tail office failure modes hidden behind clean medians: giant glossy-tile ceiling-glare craters (`1,700–4,600 px`), close-up oblique brown wooden baseboard climbs, dark-green frosted glass partition climbs, chrome sleigh-base chair rails, and floor cables.
   - Selected `349` temporally & visually deduplicated hard/diverse frames (`321` train + `300`-frame temporal buffer + `28` tail val), labeled with office-tuned **SAM 2.1 Large + GroundingDINO + Mask R-CNN v2** prompts (`glass wall`, `frosted glass`, `cubicle wall`, `wooden baseboard`, `chrome chair frame`).
   - Added **Gate-1 HSV Poison-Mask X-Ray** (`training/purify_masks.py --office-hsv-check`) to automatically quarantine warm brown baseboard bleed (`11,944 px` worst case caught automatically), dark-green glass bleed, and collapsed chair-shadow floor masks (`14` auto-quarantined + `2` visual-audit exclusions = **`305` ultra-pure office training frames**).
   - Held out an entire 15-minute unseen office drive (`17,885` frames; `1,789` scanned at stride=10 + `193` Gate-1 audited GT frames) and the entire `681`-frame `sc850sl` live recording as **100% untouched zero-leakage blind benchmarks**.
2. **Zero-Shot Glossy-Tile & Camera-Pitch Generalization (`training/train.py`)**:
   - **Floor-Interior Ceiling-LED Specular Glare Augmentation** (`30%` prob): injects soft bright elliptical glare patches strictly inside eroded `GT == 0` floor (never touching walls/baseboards).
   - **Controlled Pitch-Down Crop Augmentation** (`18%` prob): crops the lower `56–78%` of the frame only when `>=14%` non-floor, `>=35%` floor, and `>=65%` top-strip obstacle coverage remain visible—breaking the fixed-horizon prior that caused `v4.2` to collapse on tilted `sc850sl` glossy white tiles without inducing false wall climbs.
   - **Expanded AE Exposure Jitter** (`gain 0.74–1.38`, `bias -20..+34`) spanning bright `luma 155–175` sensors.
   - **Confidence-Aware Epoch Selection**: added `floor_unk70_rate` directly into validation scoring.
3. **Zero-Dilution 6-Domain Sampling + Wire & Carpet Recall Recovery (`training/losses.py`, `training/prepare_robot6000_manifest.py`)**:
   - Clean from-scratch ImageNet-1K ResNet-18 training (`26` epochs, `best_epoch = 21`, `batch = 32`: `home_rgb 14 + legacy_office 4 + mined_office 3 + mono_home 5 + NYUv2 3 + ADE20K 3`) keeping home/monochrome domains 100% undiluted.
   - Restored `Class 2 (ThinHazard)` loss weight (`2.35 → 2.55`, Dice `1.85 → 1.95`, pixel floor `2.7×`) and upgraded `wire` oversampling to `3×` + `carpet` to `2×` alongside `book 3×` and verified-clean `Class 4 3×`.
4. **Zero-Leakage 5-Domain INT8 Calibration**:
   - Quantized on `rknn-toolkit2 2.3.2` using `220` strictly training-domain images (`200` clean 4-domain images + `20` diverse Gate-1 purified office training frames), achieving **`FP32 vs INT8 cos = 0.999667`** and **`argmax agree = 99.62%`** (up from `0.999488 / 99.16%` in `v4.2.0`).

### Verified 5-Domain Blind-Audit Results (`v4.2.0` → `v4.3.0` Real RV1126B INT8)
- **Unseen 15-Min Large Color Office (`1,789` frames full scan / `193` GT frames)**:
  - `mIoU4`: `55.83% → 71.54%` (**`+15.71%`**), `Floor IoU`: `97.39% → 98.64%`.
  - `B1` High-Wall Climb: `6 → 0`; `B2` Baseboard/Glass Climb: `14 → 1` (**`-92.9%`**).
  - Interior glare craters `>= 500 px`: `25 → 0` (`193`-frame GT set, **`-100%`**) and `56 → 7` (`1,789`-frame full drive, **`-87.5%`**); mean `int_unk70` cut `62.8 → 20.4 px` (**`-67.5%`**).
- **100% Zero-Shot `sc850sl` High-Exposure Glossy-Tile Walk (`347` evaluated frames, `0` frames in training)**:
  - Mean `unk70`: `1,063.7 → 272.0 px` (**`-74.4%`**).
  - Giant crater frames `>= 3,000 px`: `25 → 1` (**`-96.0%`**); `>= 1,000 px`: `57 → 6` (**`-89.5%`**).
  - Worst tilted-glare frames: `f249` `14,311 → 176 px` (`-98.8%`), `f236` `13,293 → 166 px` (`-98.8%`), `f252` `12,032 → 274 px` (`-97.7%`), `f370` `7,474 → 451 px` (`-94.0%`), `f488` `5,847 → 275 px` (`-95.3%`).
- **Legacy Office (`IMX586`, `340` frames)**:
  - `Floor IoU = 97.63%`, `mIoU4 = 85.41%`, `grout_cpp12 = 4` (down from ~11), raw-argmax `B1 > 150` cut `30 → 17` (**`-43.3%`**, close-up frosted white wall bleed cut `72–78%`).
- **Home RGB Blind-500 (Golden GT)**:
  - `wire` recall recovered `84.5% → 88.7%` raw / **`71/71 (100.0%)` at `gate = 0.70`**.
  - `carpet` recall recovered `69.8% → 74.4%` (`+4.6%`); `feces` `98.0% (49/50)` at `0.70` (including recovering previously missed `000073`).
  - `B1 = 0/500`, `B2 = 11/500 (2.2%)`, `B3 = 1/500` (worst cabinet bleed shrunk `614 → 414 px`).
- **Home Monochrome Blind-180 & NYUv2 Unseen 545 Apartments**:
  - `Mono Home 180`: `Floor IoU = 98.71%`, `B1 = 0`, `B2 = 0`, 6/6 doorways wide open, temporal IoU `0.9876`.
  - `NYUv2 545`: `Floor IoU = 85.09%`, `Dynamic Person/Pet IoU = 62.14%`.

### Honest Residual Trade-Offs (Zero Sugarcoating)
- **Flat `book` recall (`Home RGB Blind-500`)**: `24/27 (88.9%)` raw / `25/27 (92.6%)` at `gate = 0.70` (down 1–2 hard flat books vs `v4.2`'s `25/27` raw / `27/27` safety: partial detection on angled book `005975` and thin white book under a coffee table `005242`).
- **Zero-shot `sc850sl` extreme glare tail**: 1 single extreme pitch-down frame (`f256`) retains a residual bottom glare patch (`10,362 → 6,767 px`), and 2 upright cubicle-leg shadow corners (`f212`, `f656`) show slightly higher corner `Unknown` (`+550 px`) without blocking the main corridor.

---

## [v4.2.0] — 2026-12-12

Initial public open-source release of `rockchip-floor-seg`:
- `PPLiteSegResNet18Fast` zero-CPU-fallback RV1126B INT8 model (`19.83 FPS` headless, `1.28M+` frames 23h endurance).
- Upward-only `0..22 px` contact-band anti-climb loss (`B2` `-59%`, `B3` `-75%`, `book` `27/27` at `0.70`).
- Standalone C++17 `ProbabilitySum` + bounded-12 stack BFS postprocessor & MIPI-DSI touch HUD lossless recorder.
- Derivative 5-class purified mask pack (`robot6000_floor5_purified_masks_v4_2.tar.gz`, `5,989` masks + `500` Golden Blind GT).
