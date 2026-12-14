# rockchip-floor-seg (`v4.2.0`)

**Zero-CPU-Fallback Monocular Floor & Obstacle Semantic Segmentation for Indoor Mobile Robots on Rockchip NPU (Verified on RV1126B)**

[中文文档 (README_CN.md)](README_CN.md) · [Architecture](docs/architecture.md) · [Dataset Masks](docs/dataset.md) · [Audit Methodology](docs/audit_methodology.md) · [Iteration Log](docs/iteration_log.md) · [RV1126B Deployment](docs/rv1126b_deployment.md)

---

## Why This Project Exists

Multi-zone ToF sensors such as **ST VL53L8CX** add significant BOM cost to consumer indoor mobile robots. **RV1126B FloorSeg5** replaces expensive multi-zone ToF perception (while keeping a low-cost single-point ToF such as `VL53L1X` as a physical close-range safety fallback) with a **100% NPU-resident INT8 semantic segmentation pipeline** running directly on the **Rockchip RV1126B** SoC:

- **Zero CPU fallback** on RV1126B NPU (`32.19 ms` mean `rknn_run`, **`19.83 FPS`** live headless camera throughput, **`1.28M+` consecutive frames** verified in 23-hour endurance testing).
- **5 semantic classes → 3 navigation roles** via exact C++ `ProbabilitySum` (`Class 1 + 2 + 3 → StaticObstacle`) + zero-allocation `<=12 px` isolated-speck suppression (`7.7–9.4 ms` on ARM64 Cortex-A53).
- **Adversarial, zero-leakage evaluation discipline**: Two-Gate label purification (`Poison-Mask X-Ray`), automated 5-bucket blind failure scanners (`B1..B5`), and symmetric confidence-threshold sweeping (`0.80 → 0.70`).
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

### 1. Threshold Forensics (`0.80 → 0.70 → 0.65 → 0.60` on Blind Monochrome Home Footage)
Replacing the legacy `0.80` gate with the symmetrically verified `0.70` gate cuts floor `Unknown` holes by **51–56%** across all three blind domains while protecting against close-range frosted white wall false-greens:

![Threshold Forensics](assets/m15_threshold_forensics_080_to_060.jpg)

### 2. Blind Doorway Preservation (`v4.1` vs `v4.2 INT8`)
All 6 hard blind home doorways stay open and traversable while sealing adjacent closed doors and walls:

![Blind Doorways](assets/m15_doorways_v42.jpg)

---

## Real RV1126B Silicon Benchmarks (`v4.2.0 INT8`)

Measured on **Rockchip RV1126B EVB1 V12** with live `sc850sl` (`3840×2160@30fps BGGR10 → 640×480 VI`) and `1080×1920` MIPI-DSI panel (`0` timeouts, `0` invalid frames, `0` errors):

| Mode | Display Geometry | Throughput | NPU `rknn_run` (mean / p95) | C++ Postproc | CPU (1-core eq.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Headless Navigation (`--display 0`)** | — | **`19.83 FPS`** | `32.19 ms / 32.31 ms` | `9.40 ms` | `67.6%` |
| **Big-Screen Nav Preview (`--nav-view 1`)** | `1072×1440` (`rot=90`) | **`13.12 FPS`** | `32.84 ms / 33.23 ms` | `9.33 ms` | `79.9%` |
| **Touch HUD + Lossless Recorder Active** | `1072×1792` (`rot=90`) | **`12.17 FPS`** | `33.23 ms / 33.54 ms` | `7.70 ms` | `73.6%` (`0` drops) |
| **23-Hour Endurance Run** | `1080×1920` DSI | Sustained | `32.09 ms` | `7.0–8.4 ms` | **`1,280,670` frames** |

---

## Symmetric Blind-Audit Summary (`v4.2.0` Real RV1126B INT8)

All numbers below are measured on **100% blind holdout datasets** (zero overlap with training, epoch selection, or INT8 calibration) using exact `v4.2` RKNN INT8 quantization (`FP32 vs INT8 cos = 0.999488`, `argmax agree = 99.16%`):

| Metric / Automated Alarm Bucket | `v4.1 INT8` | `v4.2 INT8` (argmax) | `v4.2 INT8` (`gate = 0.70`) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **B1** High-Wall Glare (`M15 + Home500`, `y<115`) | `0 / 760` | **`0 / 760`** | **`0 / 760`** (`0/4365` full video) | PASS |
| **B2** Baseboard Climb (`Home500`, Golden GT) | `24 / 500` | **`11 / 500`** (**-54%**) | **`4 / 500`** (`M15: 0/180`) | Improved |
| **B3** Under-Furniture Bleed (`Home500`) | `4 / 500` | **`1 / 500`** (**-75%**) | **`1 / 500`** | PASS |
| **B4B** Swallowed Rigid Blob (`Home500`, Golden GT) | — | **`7 / 500` (1.4%)** | **`4 / 500` (0.8%)** | PASS |
| **Flat Books** (`Home500`, 27 boxes) | `88.9%` | **`92.6%` (`25/27`)** | **`27/27 (100% safety)`** | PASS |
| **Wires / Feces** (`Home500`, valid obs) | `88.7% / 96.0%` | `83.1% / 98.0%` | **`98.6% (70/71)` / `98.0% (49/50)`** | PASS |
| **Mono Home 180** Floor IoU | `98.70%` | `98.72%` | **`98.22%`** (`FlUnk: -51%` vs `0.80`) | PASS |
| **Legacy Office 340** Floor IoU | `96.16%` | `95.48%` | **`97.00%`** (global peak, `B2=0`) | PASS |
| **RGB Home 500 (Golden)** Floor IoU | `95.00%` | `94.55%` | **`92.60%`** (`+2.70%` vs `0.80`) | PASS |

---

## Pretrained Weights & Purified Dataset Masks (`Release v4.2.0`)

Binary weights and derivative 5-class purified masks are hosted in **GitHub Releases** (not tracked in Git history) with full SHA-256 verification:

| Artifact | Size | SHA-256 |
| :--- | :---: | :--- |
| `pp_liteseg_r18_floor5_v4_2_512x384_rv1126b_int8.rknn` | `12.57 MB` | `f21240b0376924922572e8f462df9f8cba5eabe1165830c3cdcc82ceccc7dbaf` |
| `pp_liteseg_r18_floor5_v4_2_512x384_opset12.onnx` | `45.34 MB` | `677dcaca84878c50db2849a8e55d7c12769a843082fd27e78499bf0f8a2e4fdd` |
| `robot6000_floor5_purified_masks_v4_2.tar.gz` *(5,989 masks + 500 Golden Blind GT + split, no raw images)* | `8.90 MB` | `7d0f52f8a82fae4ad1cb4f87ed1b3cbb57bf7878e7ca4ce2749b048b5239c6db` |

Contract metadata: [`rknn/contracts/pp_liteseg_r18_floor5_v4_2_512x384_rv1126b_int8.json`](rknn/contracts/pp_liteseg_r18_floor5_v4_2_512x384_rv1126b_int8.json) · Dataset alignment guide: [`docs/dataset.md`](docs/dataset.md)

---

## Quick Start

### 1. Build & Test Standalone C++17 Postprocessor + HUD Recorder (Linux / ARM64)
```bash
cmake -S edge_cpp -B edge_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build edge_cpp/build -j
ctest --test-dir edge_cpp/build --output-on-failure
```

### 2. Gate-1 Poison-Mask X-Ray & Training
```bash
pip install -r requirements.txt

# Step 1: Scan dataset masks for high-zone glare false-green & dark corrupt frames
python training/purify_masks.py \
  --images-dir data/images \
  --masks-dir data/masks_5c \
  --output-json outputs/purify_report.json \
  --contact-sheet outputs/poison_audit.jpg

# Step 2: Train clean from-scratch PPLiteSegResNet18Fast & export static opset-12 ONNX
python training/train.py \
  --manifest data/manifest.json \
  --data-root data \
  --output-dir outputs/v4_2_run
```

### 3. Export Zero-Leakage RV1126B INT8 `.rknn`
```bash
# Run on x86_64 Linux with rknn-toolkit2==2.3.2
python rknn/export_rknn_int8.py \
  --onnx outputs/v4_2_run/pp_liteseg_r18_floor5_512x384_opset12.onnx \
  --calib-list data/calib_200_zeroleak.txt \
  --output-rknn outputs/pp_liteseg_r18_floor5_512x384_rv1126b_int8.rknn \
  --verify-dir data/val_images
```

### 4. Symmetric Audit, Threshold Sweep & Board Forensic Replay
```bash
# Run 5-bucket blind audit
python audit/alarms_5bucket.py \
  --onnx pp_liteseg_r18_floor5_v4_2_512x384_opset12.onnx \
  --images-dir data/blind/images \
  --masks-dir data/blind/masks \
  --min-confidence 0.70 \
  --output-json outputs/audit_5bucket.json

# Symmetric confidence gate sweep (0.80 -> 0.50)
python audit/sweep_threshold.py \
  --onnx pp_liteseg_r18_floor5_v4_2_512x384_opset12.onnx \
  --images-dir data/blind/images \
  --masks-dir data/blind/masks \
  --output-json outputs/threshold_sweep.json

# Analyze lossless recordings pulled from RV1126B board HUD recorder
python audit/analyze_board_recording.py \
  --clip-dir recordings/rec_YYYYMMDD_HHMMSS_01 \
  --output-dir outputs/field_forensics \
  --onnx pp_liteseg_r18_floor5_v4_2_512x384_opset12.onnx
```

---

## Honest Known Limitations & `v4.3` Roadmap

In line with our zero-confirmation-bias engineering standard, we document the exact residual failure modes observed on real hardware in `v4.2.0`:

1. **High-exposure glossy white office tiles under fluorescent glare (`sc850sl` downward pitch)**: Live field recordings (`681` frames) revealed `p_floor` dropping to `0.60–0.69` on clipped-white overhead fluorescent reflections, causing `Unknown` craters under `gate = 0.70`.
2. **Ultra-low flat dark metal bars (`2–4 cm`) & pitch-black under-bed cavities**: Monochrome low-angle scenes can partially swallow thin flush-mounted black iron desk bases.
3. **High-gloss black mirror baseboards**: Rare monochrome angles with near-1:1 mirror floor reflections still punch through `0.70`.

**Planned for `v4.3`**: Incorporate purified real `sc850sl` glossy-white-tile walks + hard negative close-up frosted walls + low dark metal bars into both training and zero-leakage INT8 calibration, lifting glossy-tile floor confidence back to `0.95+` without relaxing the `0.70` safety gate.

---

## License & Third-Party Notices

Code in this repository is licensed under the **Apache License 2.0** ([LICENSE](LICENSE)).  
Training and quantization workflows interoperate with third-party projects under their own respective licenses (PyTorch/torchvision ResNet-18 ImageNet weights, Grounded-SAM2, NYUv2 / ADE20K public datasets, and Rockchip `rknn-toolkit2` / `librknnrt` SDK — no proprietary Rockchip binaries or private datasets are distributed in this repository).
