# Two-Gate Purification & 5-Bucket Adversarial Audit Methodology

## Core Engineering Principle

Never evaluate an indoor navigation segmentation model by eyeballing a few cherry-picked frames or tracking only mIoU. A model with `95%` Floor IoU can still crash a robot into a baseboard, wedge under a TV console, or run over a flat book.

## Gate 1: Label Purification Before GPU Training (`training/purify_masks.py`)

Before launching training:
1. **Cross-Domain Semantic Unification**: Unify class definitions across every dataset (e.g., closed doors and curtains mapped consistently to `wall_background`, low `<15 cm` under-furniture cavities sealed consistently).
2. **Automated Poison-Mask X-Ray**: Scan 100% of masks for high-zone false-green (`GT == 0` above `y = 105`), dark/corrupt ISP frames, and mislabeled `Class 4` furniture blobs. Exclude or correct before training.
3. **Zero-Leakage Split & Calibration**: Holdout sets are strictly excluded from training, epoch selection, AND the 200-image RKNN INT8 quantization calibration list.

## Gate 2: Symmetric 5-Bucket Automated Blind Alarms (`audit/alarms_5bucket.py`)

Every candidate INT8 `.rknn` release is evaluated symmetrically across **both** false-red (floor blockage) and 3-tier false-green (collision risk):

| Bucket | Target Failure Mode | Automated Detection Criterion | Navigation Hazard |
| :--- | :--- | :--- | :--- |
| **`B1`** | High-wall / backlit glare climb | `pred == Floor` & `GT == Wall` at `y < 115`, `>150 px` | Phantom free space through glass/balcony doors |
| **`B2`** | Low-zone baseboard climb | Column-wise `0..25 px` strictly above GT floor: `band_fp >= 400` or `p90_climb >= 6 px` across `>=35` cols | `0.5–1.5 m` IPM wall push-back on glossy tiles |
| **`B3`** | Under-furniture gap bleed | Bottom 30% of `cabinet / bed / sofa` box: `>=250 px` and `>=20%` non-floor swallowed | Robot roof-wedge collision |
| **`B4A`** | Per-category strict box recall | All 14 annotated classes (`book`, `wire`, `feces`, `socks`, `slippers`, `carpet`, furniture); flat rigid objects fail if `>35%` swallowed | Running over low rigid/mess hazards |
| **`B4B`** | Swallowed rigid blobs (incl. unboxed!) | 8-connected components of `(pred == Floor) & (GT in {1,2})` with area `>=250 px` | Catches real obstacles missed by XML boxes |

## Worst-K Disposition Rule

Whenever the automated auditor generates a Worst-K contact sheet, **every single row** must be visually inspected and explicitly classified as either a **Real Model Defect** or a **GT Controversy/Error** before deciding the next training action.
