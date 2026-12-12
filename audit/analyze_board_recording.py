#!/usr/bin/env python3
"""
4-Panel Board Recording Forensic Analyzer & FP32-ONNX vs Live-INT8 Parity Checker.

Decodes lossless sessions produced by `edge_cpp/include/floor_seg/live_preview_hud_recorder.hpp`:
  - frames_rgb_512x384.bin
  - logits_i8_5x192x256.bin
  - masks_u8_2x192x256.bin
  - frames.jsonl + session.json
Generates a timeline sheet, Worst-8 anomaly sheet, optional 4-panel MP4, and JSON forensic report.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
PALETTE5 = np.array([
    [45, 215, 80],    # 0 Floor
    [225, 60, 45],    # 1 Rigid
    [250, 215, 25],   # 2 Thin
    [85, 120, 180],   # 3 Wall
    [210, 60, 235],   # 4 Dynamic
], dtype=np.uint8)


def dequant_softmax(logits_i8: np.ndarray, scale: float, zp: int) -> tuple[np.ndarray, np.ndarray]:
    f = (logits_i8.astype(np.float32) - float(zp)) * float(scale)
    fm = f - f.max(axis=0, keepdims=True)
    ex = np.exp(fm)
    return f, ex / np.maximum(ex.sum(axis=0, keepdims=True), 1e-12)


def render_4panel(rgb, cpp_lbl, cpp_conf, raw5, thr, m, idx, n, pw=320, ph=240):
    mh, mw = cpp_lbl.shape
    p1 = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (pw, ph), interpolation=cv2.INTER_AREA)

    nav = np.zeros((mh, mw), dtype=np.uint8)
    ok = cpp_conf >= thr
    nav[ok & (cpp_lbl == 1)] = 1
    nav[ok & (cpp_lbl == 2)] = 2
    nav[ok & (cpp_lbl == 3)] = 3
    nav_up = cv2.resize(nav, (pw, ph), interpolation=cv2.INTER_NEAREST)
    o2 = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
    o2[nav_up == 1] = o2[nav_up == 1] * 0.56 + np.array([45, 215, 80]) * 0.44
    o2[nav_up == 2] = o2[nav_up == 2] * 0.64 + np.array([220, 65, 50]) * 0.36
    o2[nav_up == 3] = o2[nav_up == 3] * 0.40 + np.array([210, 60, 235]) * 0.60
    fl_u8 = (nav_up == 1).astype(np.uint8)
    edge = fl_u8 & (~cv2.erode(fl_u8, np.ones((3, 3), np.uint8)))
    o2[edge > 0] = [255, 0, 255]
    p2 = cv2.cvtColor(np.clip(o2, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    r5_up = cv2.resize(raw5, (pw, ph), interpolation=cv2.INTER_NEAREST)
    o3 = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
    for cid, al in ((0, 0.44), (1, 0.50), (2, 0.65), (3, 0.32), (4, 0.60)):
        sel = r5_up == cid
        if sel.any():
            o3[sel] = o3[sel] * (1.0 - al) + PALETTE5[cid].astype(np.float32) * al
    p3 = cv2.cvtColor(np.clip(o3, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    unk_fl = (cpp_lbl == 1) & (cpp_conf < thr)
    unk_st = (cpp_lbl == 2) & (cpp_conf < thr)
    o4 = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
    o4[nav_up == 1] = o4[nav_up == 1] * 0.75 + np.array([40, 210, 80]) * 0.25
    o4[cv2.resize(unk_fl.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST) > 0] = [0, 240, 255]
    o4[cv2.resize(unk_st.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST) > 0] = [255, 225, 0]
    p4 = cv2.cvtColor(np.clip(o4, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    def tag(im, txt):
        cv2.rectangle(im, (0, 0), (pw, 20), (16, 16, 16), -1)
        cv2.putText(im, txt[:44], (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 255, 255), 1, cv2.LINE_AA)
        return im

    uf_px = int(unk_fl.sum())
    us_px = int(unk_st.sum())
    row = np.hstack([
        tag(p1, f"RAW f={idx:04d}/{n} (lum={rgb.mean():.0f})"),
        tag(p2, f"LIVE NAV@{thr:.2f} Fl={m['floor_pct']:.1f}% Unk={m['unk_pct']:.1f}%"),
        tag(p3, "RAW 5-CLS ARGMAX (no gate)"),
        tag(p4, f"XRAY CyanFl={uf_px} YelObs={us_px}"),
    ])
    return row, nav, uf_px


def analyze_session(clip_dir: Path, out_dir: Path, onnx_path: Path | None = None, write_mp4: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = json.loads((clip_dir / "session.json").read_text(encoding="utf-8"))
    metas = [json.loads(ln) for ln in (clip_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    w, h = int(sess["input_w"]), int(sess["input_h"])
    mw, mh, nc = int(sess["mask_w"]), int(sess["mask_h"]), int(sess["num_classes"])
    thr = float(sess["min_confidence"])

    rgb_raw = np.fromfile(str(clip_dir / "frames_rgb_512x384.bin"), dtype=np.uint8)
    lgt_raw = np.fromfile(str(clip_dir / "logits_i8_5x192x256.bin"), dtype=np.int8)
    msk_raw = np.fromfile(str(clip_dir / "masks_u8_2x192x256.bin"), dtype=np.uint8)
    n = min(len(metas), rgb_raw.size // (h * w * 3), lgt_raw.size // (nc * mh * mw), msk_raw.size // (2 * mh * mw))
    rgb_all = rgb_raw[:n * h * w * 3].reshape(n, h, w, 3)
    lgt_all = lgt_raw[:n * nc * mh * mw].reshape(n, nc, mh, mw)
    msk_all = msk_raw[:n * 2 * mh * mw].reshape(n, 2, mh, mw)

    ort_sess = None
    if onnx_path is not None and onnx_path.exists():
        import onnxruntime as ort
        ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    ff = None
    if write_mp4 and shutil.which("ffmpeg"):
        fps = max(5.0, min(15.0, n / max(0.5, float(sess.get("duration_s", n / 12.0)))))
        ff = subprocess.Popen([
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", "1280x240", "-r", f"{fps:.2f}", "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_dir / f"{clip_dir.name}_4panel.mp4"),
        ], stdin=subprocess.PIPE)

    tl_idx = set(int(x) for x in np.linspace(0, max(0, n - 1), min(12, n), dtype=int))
    tl_rows, stats, cos_list, ag_list = [], [], [], []
    prev_fl = None
    step = max(1, n // 15)

    for i in range(n):
        m = metas[i]
        rgb = rgb_all[i]
        f_lgt, _ = dequant_softmax(lgt_all[i], m["scale"], m["zp"])
        raw5 = lgt_all[i].argmax(axis=0).astype(np.uint8)
        cpp_lbl = msk_all[i, 0]
        cpp_conf = msk_all[i, 1].astype(np.float32) / 255.0

        row, nav, uf70 = render_4panel(rgb, cpp_lbl, cpp_conf, raw5, thr, m, i, n)
        if ff is not None:
            ff.stdin.write(row.tobytes())
        if i in tl_idx:
            tl_rows.append(row)

        fl_bin = (nav == 1).astype(np.uint8)
        fl_closed = cv2.morphologyEx(fl_bin, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        hole_px = int(((fl_closed == 1) & (fl_bin == 0)).sum())
        uf60 = int(((cpp_lbl == 1) & (cpp_conf < 0.60)).sum())

        cur_fl = nav == 1
        fl_iou = 1.0
        if prev_fl is not None and int((cur_fl | prev_fl).sum()) > 300:
            fl_iou = float((cur_fl & prev_fl).sum()) / float((cur_fl | prev_fl).sum())
        prev_fl = cur_fl

        if ort_sess is not None and (i % step == 0):
            x = ((rgb.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
            lg_fp = ort_sess.run(["logits"], {"input_rgb": x})[0][0]
            a, b = lg_fp.ravel().astype(np.float64), f_lgt.ravel().astype(np.float64)
            cos_list.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
            ag_list.append(float((lg_fp.argmax(axis=0) == raw5).mean()))

        stats.append({"i": i, "hole_px": hole_px, "uf70": uf70, "uf60": uf60, "fl_iou": round(fl_iou, 4)})

    if ff is not None:
        ff.stdin.close()
        ff.wait()
    if tl_rows:
        cv2.imwrite(str(out_dir / f"{clip_dir.name}_timeline.jpg"), np.vstack(tl_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    rep = {
        "clip": clip_dir.name,
        "frames": n,
        "dropped": sess.get("frames_dropped", 0),
        "mean_hole_px": round(float(np.mean([d["hole_px"] for d in stats])), 1) if stats else 0.0,
        "max_hole_px": int(max(d["hole_px"] for d in stats)) if stats else 0,
        "unk_fl_mean_070": round(float(np.mean([d["uf70"] for d in stats])), 1) if stats else 0.0,
        "unk_fl_mean_060": round(float(np.mean([d["uf60"] for d in stats])), 1) if stats else 0.0,
        "fp32_vs_board_int8_cos": round(float(np.mean(cos_list)), 6) if cos_list else None,
        "fp32_vs_board_int8_agree": round(float(np.mean(ag_list)), 5) if ag_list else None,
    }
    (out_dir / f"{clip_dir.name}_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main():
    ap = argparse.ArgumentParser(description="Analyze lossless board recording sessions")
    ap.add_argument("--clip-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, default=None, help="Optional FP32 ONNX for live INT8 parity check")
    ap.add_argument("--no-mp4", action="store_true")
    args = ap.parse_args()

    rep = analyze_session(args.clip_dir, args.output_dir, onnx_path=args.onnx, write_mp4=(not args.no_mp4))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
