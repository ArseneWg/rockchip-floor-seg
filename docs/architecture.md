# Architecture & Postprocessing Contract

## 1. Zero-CPU-Fallback Network (`PPLiteSegResNet18Fast`)

Running semantic segmentation smoothly on Rockchip RV1126B requires keeping **100% of graph operators on the NPU**. Earlier experiments with SegFormer / heavy transformer attention or unsupported dynamic normalization triggered severe CPU fallbacks and frame-rate collapse.

`PPLiteSegResNet18Fast` (`training/models/pp_liteseg_r18_fast.py`) uses strictly NPU-native ops:
- **Encoder**: Standard `ResNet-18` (`Conv2d`, `BatchNorm2d`, `ReLU`, `MaxPool2d`, residual `Add`) initialized cleanly from ImageNet-1K.
- **Context Head (`SPPMFast`)**: Fixed-stride `AvgPool2d(3, s=2)`, `AvgPool2d(5, s=4)`, and `AdaptiveAvgPool2d(1)` projected via `1x1 ConvBNReLU`, bilinear upsampled (`align_corners=False`), and fused via element-wise `Add`.
- **Decoder (`UAFMFast` × 4)**: Progressive `1/32 → 1/16 → 1/8 → 1/4 → 1/2` fusion using `1x1 Conv + Sigmoid` attention gates (`up * a + low * (1 - a)`).
- **Output Geometry**: `1 × 5 × 192 × 256` NCHW INT8 logits from `1 × 3 × 384 × 512` NHWC UINT8 RGB input (ImageNet mean/std folded into RKNN input preprocessing).

## 2. 5-Class Training → 3-Class Navigation `ProbabilitySum`

Training with 5 semantically distinct classes gives sharp supervision gradients (especially on thin cables/chair legs and dynamic humans/pets), while navigation merges all static obstacle subtypes mathematically via `ProbabilitySum`:

| Class ID | Training Semantics | Navigation Role | Reduction Formula |
| :---: | :--- | :--- | :--- |
| `0` | `traversable_floor` | `TraversableFloor` | $p_{\text{floor}} = p_0$ |
| `1` | `rigid_obstacle` | `StaticObstacle` | $p_{\text{static}} = p_1 + p_2 + p_3$ |
| `2` | `thin_hazard` (wire/legs/feces) | `StaticObstacle` | included in $p_{\text{static}}$ |
| `3` | `wall_background` (walls/doors/curtains) | `StaticObstacle` | included in $p_{\text{static}}$ |
| `4` | `dynamic_person_pet` | `DynamicObject` | $p_{\text{dyn}} = p_4$ |

Why `ProbabilitySum` beats `ClassArgmax`: when a monochrome door or cabinet sits at `p_floor=0.38, p_rigid=0.31, p_wall=0.31`, naive 5-class argmax falsely outputs `Floor`, whereas `ProbabilitySum` correctly yields `p_static = 0.62 > p_floor = 0.38` AND eliminates visual/map flicker between `rigid_obstacle` and `wall_background`.

## 3. Native INT8 `exp-LUT` & Bounded-12 Stack BFS (`edge_cpp/`)

To keep ARM64 postprocessing under `10 ms` on RV1126B:
1. Request **native affine INT8 output** (`want_float = 0`) from `rknn_outputs_get`.
2. Precompute a 256-entry `float exp_lut[delta] = exp(-delta * scale)` once per frame (the quantization `zero_point` cancels identically in `max_q - q_c`).
3. Parallelize pixel ranges across 4 threads directly over flat NCHW planes (`edge_cpp/src/postprocess.cpp`).
4. Run a **zero-allocation lexicographic-seed bounded-12 stack BFS** (8-connected): every interior isolated non-floor component has a lexicographically first pixel whose 3 top neighbors and left neighbor are all `TraversableFloor`. Launching a tiny fixed-stack BFS only at those seeds skips >99.9% of wall/furniture pixels, removes isolated floor grout specks (`<=12 px`), and strictly preserves every border-touching or `>12 px` obstacle.

## 4. Symmetric Confidence Gate Selection (`0.80 → 0.70`)

A full 1,020-frame real-INT8 sweep (`audit/sweep_threshold.py`) across monochrome home, RGB home, and legacy office domains showed:
- **`0.80` (legacy default)**: Discarded `1.9%–7.4%` of true floor pixels into `Unknown`, creating floorboard seam cracks and doorway holes.
- **`0.60`**: Erased floor cracks on monochrome wood floors, **but caused a 10× false-green regression on close-range frosted white office walls (`B1: 0 → 30`)** and doubled baseboard climb (`B2: 4 → 8`).
- **`0.70` (recommended `v4.2` default)**: Simultaneously cut floor `Unknown` holes by **51–56%**, peaked legacy office Floor IoU at **`97.00%`**, kept close-up frosted walls safe, and preserved `book` safety at **`27/27 (100%)`**.
