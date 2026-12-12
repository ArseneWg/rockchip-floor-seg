#!/usr/bin/env python3
"""
Zero-Leakage ONNX -> Rockchip RV1126B INT8 RKNN Compiler & FP32 Parity Verifier.

Requires Rockchip rknn-toolkit2 (tested with v2.3.2) on an x86_64 Linux host.
The calibration list (--calib-list) MUST strictly contain purified training-domain RGB
images (512x384) with zero overlap with blind holdout sets.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

INPUT_W, INPUT_H = 512, 384
OUT_W, OUT_H = 256, 192
IMAGENET_MEAN = [123.675, 116.28, 103.53]
IMAGENET_STD = [58.395, 57.12, 57.375]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_fp32_vs_int8(rknn, onnx_path: Path, verify_dir: Path, max_images: int = 32) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)

    imgs = sorted(list(verify_dir.glob("*.jpg")) + list(verify_dir.glob("*.png")))[:max_images]
    cos_list, agree_list = [], []
    for p in imgs:
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (INPUT_H, INPUT_W):
            rgb = cv2.resize(rgb, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
        x = ((rgb.astype(np.float32) - mean) / std).transpose(2, 0, 1)[None]
        lg_fp = sess.run(["logits"], {"input_rgb": x})[0][0]
        lg_q = rknn.inference(inputs=[rgb[None]], data_format=["nhwc"])[0]
        if lg_q.shape == (1, OUT_H, OUT_W, 5):
            lg_q = lg_q.transpose(0, 3, 1, 2)
        lg_q = lg_q[0]
        a, b = lg_fp.ravel().astype(np.float64), lg_q.ravel().astype(np.float64)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        agree = float((lg_fp.argmax(axis=0) == lg_q.argmax(axis=0)).mean())
        cos_list.append(cos)
        agree_list.append(agree)
    return {
        "samples": len(cos_list),
        "cos_sim_mean": round(float(np.mean(cos_list)), 6) if cos_list else 0.0,
        "argmax_agree_mean": round(float(np.mean(agree_list)), 5) if agree_list else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="Export ONNX to RV1126B INT8 RKNN")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--calib-list", type=Path, required=True, help="Text file listing 512x384 calibration image paths")
    ap.add_argument("--output-rknn", type=Path, required=True)
    ap.add_argument("--platform", type=str, default="rv1126b")
    ap.add_argument("--verify-dir", type=Path, default=None, help="Optional folder to verify FP32 vs INT8 parity")
    args = ap.parse_args()

    from rknn.api import RKNN

    args.output_rknn.parent.mkdir(parents=True, exist_ok=True)
    rknn = RKNN(verbose=False)
    assert rknn.config(
        mean_values=[IMAGENET_MEAN],
        std_values=[IMAGENET_STD],
        target_platform=args.platform,
        optimization_level=3,
    ) == 0
    assert rknn.load_onnx(model=str(args.onnx)) == 0
    assert rknn.build(do_quantization=True, dataset=str(args.calib_list)) == 0
    assert rknn.export_rknn(str(args.output_rknn)) == 0

    print(f"Exported: {args.output_rknn} ({args.output_rknn.stat().st_size:,} bytes)")
    print(f"SHA256:   {sha256_file(args.output_rknn)}")

    if args.verify_dir is not None:
        assert rknn.init_runtime() == 0
        parity = verify_fp32_vs_int8(rknn, args.onnx, args.verify_dir)
        print(f"FP32 vs INT8 Parity ({parity['samples']} imgs): cos={parity['cos_sim_mean']:.6f} | agree={parity['argmax_agree_mean']*100:.2f}%")
    rknn.release()


if __name__ == "__main__":
    main()
