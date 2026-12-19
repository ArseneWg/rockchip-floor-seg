# rockchip-floor-seg (`v4.3.0`)

**Zero-CPU-Fallback Monocular Floor & Obstacle Semantic Segmentation for Indoor Mobile Robots on Rockchip NPU (Verified on RV1126B)**

[中文文档 (README_CN.md)](README_CN.md) · [Changelog (`v4.3.0`)](CHANGELOG.md) · [Architecture](docs/architecture.md) · [Dataset Masks](docs/dataset.md) · [Audit Methodology](docs/audit_methodology.md) · [Iteration Log](docs/iteration_log.md) · [RV1126B Deployment](docs/rv1126b_deployment.md)

---

## What's New in `v4.3.0` (Drop-In INT8 Upgrade over `v4.2.0`)

`v4.3.0` keeps the **exact same `12.57 MB` RV1126B INT8 binary topology, tensor layout, C++ postprocessor, and `min_confidence = 0.70` safety gate** as `v4.2.0`, while delivering massive robustness gains across unseen glossy-tile offices and cross-camera high-exposure sensors—with zero legacy domain regression:

- **Zero-shot `sc850sl` glossy-tile glare crater elimination** (`0` frames from `sc850sl` ever trained!): powered by floor-interior ceiling-LED specular glare augmentation + `18%` controlled pitch-down crop + wide AE exposure jitter, giant `Unknown` craters (`>=3,000 px`) drop **`25 → 1` (`-96.0%`)** and worst frame `f249` drops **`14,311 → 176 px` (`-98.8%`)**.
- **Unseen 15-minute large color office (`1,789` frames / `193` GT frames)**: `mIoU4` jumps **`55.83% → 71.54%` (`+15.7%`)**, `B2` baseboard/frosted-glass climbs drop **`14 → 1` (`-92.9%`)**, and severe floor craters (`>=500 px`) drop **`-87.5%`** across the full drive (**`25 → 0`** on the 193-frame hard-weighted GT set).
- **Home hazard recall recovery & legacy office boost**: `wire` reaches **`71/71 (100.0%)`** at `gate = 0.70` (`88.7%` raw), `carpet` improves **`+4.6%`**, legacy `IMX586` office `Floor IoU` reaches **`97.63%`** with raw frosted-wall `B1` cut **`30 → 17` (`-43.3%`)** and `grout_cpp12 = 4`.
- **Higher INT8 quantization fidelity**: 5-domain 220-image zero-leakage calibration lifts `FP32 vs INT8` cosine similarity to **`0.999667`** (`argmax agree = 99.62%`).

Full details & honest trade-offs: [CHANGELOG.md](CHANGELOG.md).

---

## Why This Project Exists

Multi-zone ToF sensors such as **ST VL53L8CX** add significant BOM cost to consumer indoor mobile robots. **RV1126B FloorSeg5** replaces expensive multi-zone ToF perception (while keeping a low-cost single-point ToF such as `VL53L1X` as a physical close-range safety fallback) with a **100% NPU-resident INT8 semantic segmentation pipeline** running directly on the **Rockchip RV1126B** SoC:

- **Zero CPU fallback** on RV1126B NPU (`32.19 ms` mean `rknn_run`, **`19.83 FPS`** live headless camera throughput, **`1.28M+` consecutive frames** verified in 23-hour endurance testing).
- **5 semantic classes → 3 navigation roles** via exact C++ `ProbabilitySum` (`Class 1 + 2 + 3 → StaticObstacle`) + zero-allocation `<=12 px` isolated-speck suppression (`7.7–9.4 ms` on ARM64 Cortex-A53).
- **Adversarial, zero-leakage evaluation discipline**: Two-Gate label purification (`Poison-Mask X-Ray` with office HSV baseboard/glass bleed checks), automated 5-bucket blind failure scanners (`B1..B5`), and symmetric confidence-threshold sweeping (`0.80 → 0.70`).
- **On-board touch HUD & lossless forensic recorder**: Captures exact `512×384` RGB inputs + native `5×192×256` INT8 NPU logits + C++ masks asynchronously at `0` dropped frames to diagnose real-world sensor failures offline.

---

## System Pipeline

```mermaid
flowchart LR
    CAM["Camera (IMX586 / sc850sl)\n512x384 NHWC UINT8 RGB"] --> NPU["RV1126B NPU (INT8 RKNN)\nPPLiteSegResNet18Fast\n32.2 ms · 0 CPU fallback"]
    NPU --> LOGITS["Native INT8 Logits\n1x5x192x256 NCHW"]
    LOGITS --> PP["C++17 4-Core exp-LUT\nProbabilitySum (1+2+3)\n+ <=12px Stack BFS (8-9 ms)"]
    PP --> GATE["Confidence Gate (>= 0.70)\nFloor / Static / Dyn / Unknown"]
    GATE --> NAV["Local Avoidance & 2D Mapping"]
    GATE --> HUD["MIPI-DSI Touch HUD\nSTART/STOP Async Recorder"]
```

---

## Visual Verification (100% Blind Holdout)

### 1. 100% Zero-Shot `sc850sl` High-Exposure Glossy Tiles (`v4.2` vs `v4.3 INT8` @ `gate = 0.70`)
With **zero frames from `sc850sl` ever seen in training**, `v4.3` eliminates `96.0%` of giant (`>=3,000 px`) tilted overhead-glare craters (`f249`: `14,311 → 176 px`, `f236`: `13,293 → 166 px`, `f488`: `5,847 → 275 px`):

![Zero-Shot sc850sl Glossy Tile Forensics](assets/sc850sl_zeroshot_v42_vs_v43.jpg)

### 2. Blind Monochrome Doorway Preservation (`v4.2` vs `v4.3 INT8`)
All 6 hard blind home doorways remain wide open and traversable while sealing adjacent closed doors and walls:

![Blind Doorways v4.3](assets/m15_doorways_v43.jpg)

### 3. Confidence Gate Forensics (`0.80 → 0.70 → 0.65 → 0.60`)
Replacing the legacy `0.80` gate with the symmetrically verified `0.70` gate cuts floor `Unknown` holes by **51–56%** while preventing close-range frosted-wall false-greens:

![Threshold Forensics](assets/m15_threshold_forensics_080_to_060.jpg)

---

## Real RV1126B Silicon Benchmarks (`PPLiteSegResNet18Fast INT8`)

`v4.3.0` uses the **exact same ONNX/RKNN graph and `12,567,125`-byte binary footprint** as `v4.2.0` (`0` CPU fallback). Reference on-board measurements on **Rockchip RV1126B EVB1 V12** with live `sc850sl` (`3840×2160@30fps BGGR10 → 640×480 VI`) and `1080×1920` MIPI-DSI panel (`0` timeouts / invalid frames / errors):

| Mode | Display Geometry | Throughput | NPU `rknn_run` (mean / p95) | C++ Postproc | CPU (1-core eq.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Headless Navigation (`--display 0`)** | — | **`19.83 FPS`** | `32.19 ms / 32.31 ms` | `9.40 ms` | `67.6%` |
| **Big-Screen Nav Preview (`--nav-view 1`)** | `1072×1440` (`rot=90`) | **`13.12 FPS`** | `32.84 ms / 33.23 ms` | `9.33 ms` | `79.9%` |
| **Touch HUD + Lossless Recorder Active** | `1072×1792` (`rot=90`) | **`12.17 FPS`** | `33.23 ms / 33.54 ms` | `7.70 ms` | `73.6%` (`0` drops) |
| **23-Hour Endurance Run** | `1080×1920` DSI | Sustained | `32.09 ms` | `7.0–8.4 ms` | **`1,280,670` frames** |

---

## 5-Domain Symmetric Blind-Audit Summary (`v4.2.0` vs `v4.3.0` Real RV1126B INT8)

All metrics below are evaluated on **100% blind holdout datasets** (zero overlap with training, epoch selection, or INT8 calibration) using real `rknn-toolkit2 2.3.2` RV1126B INT8 quantization (`v4.3` `FP32 vs INT8 cos = 0.999667`, `argmax agree = 99.62%`):

| Blind Domain & Automated Alarm Gate | `v4.2.0` | **`v4.3.0` INT8** | Change / Notes |
| :--- | :---: | :---: | :--- |
| **Unseen Large Office (`193` GT)** Floor IoU / `mIoU4` | `97.39% / 55.83%` | **`98.64% / 71.54%`** | **`+15.7%` mIoU4** |
| **Unseen Large Office (`193` GT)** `B1` / `B2` / `intU70>=500` | `6 / 14 / 25` | **`0 / 1 / 0`** | **`B2 -92.9%`, craters `-100%`** |
| **Unseen Large Office (`1,789f` full)** `intU70` mean / `>=500` | `62.8 px / 56f` | **`20.4 px / 7f`** | **`-67.5%` mean, `-87.5%` craters** |
| **Zero-Shot `sc850sl` (`347f`, 0 trained)** `unk70` mean / `>=3000` | `1,063.7 px / 25f` | **`272.0 px / 1f`** | **`-74.4%` mean, `-96.0%` giant craters** |
| **Legacy Office (`IMX586`, `340f`)** Floor IoU / `grout_cpp12` / raw `B1` | `97.00%* / ~11 / 30` | **`97.63% / 4 / 17`** | **Zero regression; frosted-wall `B1 -43%`** |
| **Home RGB (`500f`, Golden GT)** `wire` (raw / `@0.70`) / `carpet` | `84.5% / 98.6% / 69.8%` | **`88.7% / 100.0% / 74.4%`** | **`wire 71/71` @ `0.70`, `carpet +4.6%`** |
| **Home RGB (`500f`, Golden GT)** `B1` / `B2` / `B3` / `feces@0.70` | `0 / 11 / 1 (614px) / 98%` | **`0 / 11 / 1 (414px) / 98%`** | **`B3` bleed `-33%`, recovered `000073`** |
| **Home RGB (`500f`, Golden GT)** Flat `book` (raw / `@0.70`) | `92.6% / 100.0%` | `88.9% / 92.6% (25/27)` | *Honest trade-off (-1 raw / -2 `@0.70`)* |
| **Mono Home (`180f`)** Floor IoU / `B1` / `B2` / temporal IoU | `98.72% / 0 / 0 / 0.9878` | **`98.71% / 0 / 0 / 0.9876`** | **Zero regression** |
| **NYUv2 Unseen (`545` apts)** Floor IoU / `Dynamic` IoU | `85%+ / ~62%` | **`85.09% / 62.14%`** | **Zero cross-domain regression** |

---

## Pretrained Weights & Purified Dataset Masks (`GitHub Releases`)

Binary weights and derivative 5-class purified masks are hosted in **GitHub Releases** (not tracked in Git history) with full SHA-256 verification:

| Release | Artifact | Size | SHA-256 |
| :---: | :--- | :---: | :--- |
| **`v4.3.0`** | `pp_liteseg_r18_floor5_v4_3_512x384_rv1126b_int8.rknn` *(Recommended)* | `12.57 MB` | `b9d5a2c59e34188aaf958ae76f17096966a7db062416867c499ba356cdd6227b` |
| **`v4.3.0`** | `pp_liteseg_r18_floor5_v4_3_512x384_opset12.onnx` | `45.34 MB` | `c52b3bcae372fbdd57e31c09b91ba7d1ec09cf7a92b775ae43a09aa14c2ce5e4` |
| `v4.2.0` | `pp_liteseg_r18_floor5_v4_2_512x384_rv1126b_int8.rknn` | `12.57 MB` | `f21240b0376924922572e8f462df9f8cba5eabe1165830c3cdcc82ceccc7dbaf` |
| `v4.2.0` | `robot6000_floor5_purified_masks_v4_2.tar.gz` *(5,989 masks + 500 Golden GT)* | `8.90 MB` | `7d0f52f8a82fae4ad1cb4f87ed1b3cbb57bf7878e7ca4ce2749b048b5239c6db` |

Contract metadata: [`v4.3.0` JSON](rknn/contracts/pp_liteseg_r18_floor5_v4_3_512x384_rv1126b_int8.json) · [`v4.2.0` JSON](rknn/contracts/pp_liteseg_r18_floor5_v4_2_512x384_rv1126b_int8.json) · Dataset pairing guide: [`docs/dataset.md`](docs/dataset.md)

---

## Quick Start

### 1. Build & Test Standalone C++17 Postprocessor + HUD Recorder (Linux / ARM64)
```bash
cmake -S edge_cpp -B edge_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build edge_cpp/build -j
ctest --test-dir edge_cpp/build --output-on-failure
```

### 2. Gate-1 Poison-Mask X-Ray & Clean From-Scratch Training (`v4.3` Recipe)
```bash
pip install -r requirements.txt

# Step 1: Scan masks for high-zone false-green, dark frames, and office baseboard/glass HSV bleed
python training/purify_masks.py \
  --images-dir data/images \
  --masks-dir data/masks_5c \
  --office-hsv-check \
  --output-json outputs/purify_report.json \
  --contact-sheet outputs/poison_audit.jpg

# Step 2: Train clean from-scratch PPLiteSegResNet18Fast & export static opset-12 ONNX
python training/train.py \
  --manifest data/manifest.json \
  --data-root data \
  --output-dir outputs/v4_3_run
```

### 3. Export Zero-Leakage RV1126B INT8 `.rknn`
```bash
# Run on x86_64 Linux with rknn-toolkit2==2.3.2
python rknn/export_rknn_int8.py \
  --onnx outputs/v4_3_run/pp_liteseg_r18_floor5_512x384_opset12.onnx \
  --calib-list data/calib_220_5domain_zeroleak.txt \
  --output-rknn outputs/pp_liteseg_r18_floor5_512x384_rv1126b_int8.rknn \
  --verify-dir data/val_images
```

### 4. Symmetric Audit, Threshold Sweep & Board Forensic Replay
```bash
# Run 5-bucket blind audit
python audit/alarms_5bucket.py \
  --onnx pp_liteseg_r18_floor5_v4_3_512x384_opset12.onnx \
  --images-dir data/blind/images \
  --masks-dir data/blind/masks \
  --min-confidence 0.70 \
  --output-json outputs/audit_5bucket.json

# Analyze lossless recordings pulled from RV1126B board HUD recorder
python audit/analyze_board_recording.py \
  --clip-dir recordings/rec_YYYYMMDD_HHMMSS_01 \
  --output-dir outputs/field_forensics \
  --onnx pp_liteseg_r18_floor5_v4_3_512x384_opset12.onnx
```

---

## Honest Known Limitations (`v4.3.0`)

In line with our zero-confirmation-bias engineering standard, we document the exact residual edge cases observed in `v4.3.0`:

1. **Extreme flat white books (`Home RGB Blind-500`)**: `book` recall at `gate = 0.70` is `25/27 (92.6%)` (`24/27` raw), trading 1–2 extreme low-contrast flat books (`005975` angled spine, `005242` thin white cover under a table) for `100%` wire recall (`71/71`) and `+4.6%` carpet recovery.
2. **Extreme downward-pitch clipped-white reflections (`sc850sl` zero-shot)**: Although `>=3,000 px` craters fell `25 → 1`, one extreme downward-pitch frame (`f256`) still retains a residual bottom-center glare patch (`6,767 px`), and two upright cubicle-leg shadow corners show slightly elevated corner `Unknown` (`~900–1,200 px`).
3. **Ultra-low `2–4 cm` flush black iron bars & mirror-black baseboards**: Rare monochrome angles remain challenging at `256×192` output resolution; keeping a low-cost single-point ToF or bumper fallback is still recommended.

---

## License & Third-Party Notices

Code in this repository is licensed under the **Apache License 2.0** ([LICENSE](LICENSE)).  
Training and quantization workflows interoperate with third-party projects under their own respective licenses (PyTorch/torchvision ResNet-18 ImageNet weights, Grounded-SAM2, NYUv2 / ADE20K public datasets, and Rockchip `rknn-toolkit2` / `librknnrt` SDK — no proprietary Rockchip binaries or private datasets are distributed in this repository).
