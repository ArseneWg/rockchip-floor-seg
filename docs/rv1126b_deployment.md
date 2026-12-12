# RV1126B Deployment & On-Board Forensic Recording Guide

## 1. Compiling `.onnx` to RV1126B INT8 `.rknn`

Run on an `x86_64` Linux host with Rockchip `rknn-toolkit2==2.3.2`:

```bash
python rknn/export_rknn_int8.py \
  --onnx pp_liteseg_r18_floor5_v4_2_512x384_opset12.onnx \
  --calib-list calib_200_zeroleak.txt \
  --output-rknn pp_liteseg_r18_floor5_v4_2_512x384_rv1126b_int8.rknn \
  --platform rv1126b \
  --verify-dir val_images_sample
```

**Zero-Leakage Rule**: Build `calib_200_zeroleak.txt` strictly from purified training-domain `512×384` RGB images—never include blind evaluation images or unpurified glare frames. Verify `FP32 vs INT8` cosine similarity `> 0.999` before deploying to silicon.

## 2. Building C++17 Edge Modules

### Host Build & Unit Tests (No Rockchip SDK Required)
```bash
cmake -S edge_cpp -B edge_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build edge_cpp/build -j
ctest --test-dir edge_cpp/build --output-on-failure
```

### ARM64 Cross-Compilation with Rockchip Buildroot SDK
Pass your RV1126B Buildroot toolchain file and enable `BUILD_RKNN_DEMO=ON` to link against your local `librknnrt.so`:
```bash
cmake -S edge_cpp -B edge_cpp/build_rv1126b \
  -DCMAKE_TOOLCHAIN_FILE=/path/to/rv1126b-buildroot/toolchainfile.cmake \
  -DBUILD_RKNN_DEMO=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build edge_cpp/build_rv1126b -j
```

## 3. Multi-Sensor & MIPI-DSI Board Checklist (RV1126B EVB)

- **Release factory `rkipc` cleanly** before claiming VI/VO hardware: `killall rkipc`, wait up to 3 s, fallback `killall -9 rkipc`, then `export rt_vo_disable_vop=0`.
- **Sensor Bayer formats**: Verify raw format matches hardware (`sc850sl` uses `BGGR10` at `3840×2160@30fps`; `imx586` uses `RGGB10` at `4000×3000`).
- **RGA & VOP alignment**: Keep MIPI-DSI bypass scanout buffers 16-pixel aligned (e.g., `1072×1440` or `1072×1792` on a `1080×1920` panel at `rot=90`).
- **Touchscreen calibration**: Goodix `gt1x` controllers on RV1126B EVB report native `0..720 × 0..1280` coordinates over `/dev/input/event1`; `live_hud::TouchInputMonitor` dynamically queries `EVIOCGABS` and maps coordinates inversely across `0°/90°/180°/270°`.

## 4. On-Board Lossless Forensic Recording & Offline Diagnosis

`edge_cpp/include/floor_seg/live_preview_hud_recorder.hpp` writes a self-contained session folder (`rec_YYYYMMDD_HHMMSS_XX/`) asynchronously on a background writer thread (bounded 16-frame queue, `< 2 GB` disk guard, `0` dropped frames at `12+ FPS`):

- `frames_rgb_512x384.bin` — exact `512×384` RGB888 fed into the NPU
- `logits_i8_5x192x256.bin` — exact native `int8_t` NPU output logits
- `masks_u8_2x192x256.bin` — C++ postprocessed `NavLabel` + quantized confidence
- `frames.jsonl` & `session.json` — per-frame `scale`, `zp`, latency, and model SHA-256

Pull the session folder off the board and replay with `audit/analyze_board_recording.py` to immediately isolate NPU/INT8 parity vs threshold drops vs sensor domain gaps.
