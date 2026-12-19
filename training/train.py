#!/usr/bin/env python3
"""
Clean From-Scratch Training & Opset-12 ONNX Export for PPLiteSegResNet18Fast (v4.3).

Manifest JSON format (--manifest):
{
  "train": [
    {"image": "rel/or/abs/path.jpg", "mask": "rel/or/abs/path.png", "domain": "robot6000", "repeat": 1}
  ],
  "val": [
    {"image": "...", "mask": "...", "domain": "val_home"}
  ]
}
Supports multi-domain stratified sampling, synthetic fisheye / curved grout / backlit glare /
floor-interior ceiling-LED specular glare / controlled pitch-down crop / wide AE jitter
augmentations, 0..22 px upward contact-band anti-climb loss, baseboard- & confidence-aware
checkpoint selection, idempotency guard, and direct static batch-1 ONNX opset-12 export.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from models.pp_liteseg_r18_fast import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_H,
    INPUT_W,
    OUT_H,
    OUT_W,
    PPLiteSegResNet18Fast,
    export_to_onnx,
    init_from_imagenet_resnet18,
)
from losses import ContactBandFloorLoss, K_UP22, make_contact_weight, verify_upward_kernels

MEAN_ARR = np.array(IMAGENET_MEAN, dtype=np.float32)
STD_ARR = np.array(IMAGENET_STD, dtype=np.float32)


def _build_fisheye_luts():
    luts = []
    for k1 in (0.14, 0.24, 0.34):
        def _mk(w, h):
            yy, xx = np.meshgrid(
                np.linspace(-1.0, 1.0, h, dtype=np.float32),
                np.linspace(-1.0, 1.0, w, dtype=np.float32),
                indexing="ij",
            )
            sc = 1.0 + k1 * (xx * xx + yy * yy)
            mx = ((xx / sc) * 0.5 + 0.5) * (w - 1)
            my = ((yy / sc) * 0.5 + 0.5) * (h - 1)
            return mx.astype(np.float32), my.astype(np.float32)
        luts.append((_mk(INPUT_W, INPUT_H), _mk(OUT_W, OUT_H)))
    return luts


FISHEYE_LUTS = _build_fisheye_luts()


class FloorSeg5Dataset(Dataset):
    def __init__(self, records: list[dict], data_root: Path, augment: bool = False, seed: int = 20261224):
        self.records = records
        self.data_root = data_root
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def _resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (self.data_root / path)

    def _curved_and_cross_grout(self, rgb_in: np.ndarray, mask_out: np.ndarray) -> np.ndarray:
        out = rgb_in.copy()
        fl = cv2.resize((mask_out == 0).astype(np.uint8), (INPUT_W, INPUT_H), interpolation=cv2.INTER_NEAREST)
        fl_safe = cv2.erode(fl, np.ones((9, 9), np.uint8))
        ys, _ = np.where(fl_safe > 0)
        if ys.size < 2500:
            return out
        canvas = np.zeros((INPUT_H, INPUT_W), dtype=np.uint8)
        for _ in range(self.rng.randint(1, 2)):
            y_base = self.rng.uniform(float(ys.min() + 18), float(min(INPUT_H - 12, ys.max() - 10)))
            arch = self.rng.uniform(-22.0, 26.0)
            xs = np.linspace(0, INPUT_W - 1, 25)
            xn = (xs - INPUT_W * 0.5) / (INPUT_W * 0.5)
            yy = np.clip(y_base + arch * (1.0 - xn * xn), 0, INPUT_H - 1)
            pts = np.stack([xs, yy], axis=1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], False, 1, thickness=self.rng.choice([1, 2]), lineType=cv2.LINE_AA)
        if self.rng.random() < 0.60:
            x_top = self.rng.uniform(110.0, 402.0)
            x_bot = x_top + self.rng.uniform(-160.0, 160.0)
            cv2.line(
                canvas,
                (int(x_top), int(ys.min())),
                (int(np.clip(x_bot, 0, INPUT_W - 1)), INPUT_H - 1),
                1,
                thickness=self.rng.choice([1, 2]),
                lineType=cv2.LINE_AA,
            )
        v = (canvas > 0) & (fl_safe > 0)
        if v.any():
            out[v] = np.clip(out[v].astype(np.float32) * self.rng.uniform(0.62, 0.88), 0, 255).astype(np.uint8)
        return out

    def _backlit_window_glare(self, rgb_in: np.ndarray) -> np.ndarray:
        f = rgb_in.astype(np.float32)
        if self.rng.random() < 0.55:
            gamma = self.rng.uniform(0.55, 0.82)
            f = 255.0 * np.power(np.clip(f / 255.0, 0.0, 1.0), gamma)
        else:
            yy, xx = np.mgrid[0:INPUT_H, 0:INPUT_W].astype(np.float32)
            cx = self.rng.uniform(0.05, 0.30) * INPUT_W if self.rng.random() < 0.5 else self.rng.uniform(0.70, 0.95) * INPUT_W
            cy = self.rng.uniform(0.25, 0.68) * INPUT_H
            sx, sy = self.rng.uniform(45.0, 110.0), self.rng.uniform(75.0, 150.0)
            flare = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
            f = f + self.rng.uniform(70.0, 155.0) * flare[:, :, None]
        return np.clip(f, 0, 255).astype(np.uint8)

    def _floor_specular_ceiling_glare(self, rgb_in: np.ndarray, mask_out: np.ndarray) -> np.ndarray:
        """Inject soft ceiling-LED / window specular reflections strictly inside eroded GT floor."""
        fl = cv2.resize((mask_out == 0).astype(np.uint8), (INPUT_W, INPUT_H), interpolation=cv2.INTER_NEAREST)
        fl_safe = cv2.erode(fl, np.ones((11, 11), np.uint8))
        ys, xs = np.where(fl_safe > 0)
        if ys.size < 3000:
            return rgb_in
        f = rgb_in.astype(np.float32)
        glow = np.zeros((INPUT_H, INPUT_W), dtype=np.float32)
        for _ in range(self.rng.randint(1, 3)):
            idx = self.rng.randint(0, ys.size - 1)
            cy, cx = int(ys[idx]), int(xs[idx])
            rx, ry = self.rng.randint(14, 58), self.rng.randint(10, 42)
            cv2.ellipse(glow, (cx, cy), (rx, ry), self.rng.uniform(-20.0, 20.0), 0, 360, self.rng.uniform(45.0, 105.0), -1)
        glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=self.rng.uniform(6.0, 16.0))
        soft_mask = cv2.GaussianBlur(fl_safe.astype(np.float32), (9, 9), 0)
        f = f + (glow * soft_mask)[:, :, None]
        return np.clip(f, 0, 255).astype(np.uint8)

    def _controlled_pitch_down_crop(self, rgb_in: np.ndarray, mask_out: np.ndarray):
        """
        Simulate downward camera pitch (e.g. handheld/tilted glossy-tile views) by cropping the
        lower 56..78% of the frame, strictly requiring >=14% non-floor, >=35% floor, and >=65%
        top-strip obstacle coverage so wall/baseboard boundary cues are never lost.
        """
        sc = self.rng.uniform(0.56, 0.78)
        ch, cw = int(round(INPUT_H * sc)), int(round(INPUT_W * sc))
        y0 = INPUT_H - ch
        x0 = self.rng.randint(0, max(0, INPUT_W - cw))
        cm = mask_out[y0 // 2 : OUT_H, x0 // 2 : x0 // 2 + cw // 2]
        if cm.size < 400:
            return rgb_in, mask_out
        fl_r = float((cm == 0).sum()) / float(cm.size)
        nf_r = float(((cm != 0) & (cm != 255)).sum()) / float(cm.size)
        top_nf = float((cm[: max(4, cm.shape[0] // 6), :] != 0).mean())
        if fl_r >= 0.35 and nf_r >= 0.14 and top_nf >= 0.65:
            rgb_c = cv2.resize(rgb_in[y0:INPUT_H, x0 : x0 + cw], (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
            msk_c = cv2.resize(cm, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST)
            return rgb_c, msk_c
        return rgb_in, mask_out

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        dom = rec.get("domain", "generic")
        rgb_in = cv2.cvtColor(cv2.imread(str(self._resolve(rec["image"]))), cv2.COLOR_BGR2RGB)
        if rgb_in.shape[:2] != (INPUT_H, INPUT_W):
            rgb_in = cv2.resize(rgb_in, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
        mask_out = cv2.imread(str(self._resolve(rec["mask"])), cv2.IMREAD_UNCHANGED)
        if mask_out.shape[:2] != (OUT_H, OUT_W):
            mask_out = cv2.resize(mask_out, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            if self.rng.random() < 0.5:
                rgb_in = np.ascontiguousarray(rgb_in[:, ::-1])
                mask_out = np.ascontiguousarray(mask_out[:, ::-1])
            if self.rng.random() < 0.30:
                (mx5, my5), (mx2, my2) = self.rng.choice(FISHEYE_LUTS)
                rgb_in = cv2.remap(rgb_in, mx5, my5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                mask_out = cv2.remap(mask_out, mx2, my2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
            if self.rng.random() < 0.18:
                rgb_in, mask_out = self._controlled_pitch_down_crop(rgb_in, mask_out)
            elif self.rng.random() < 0.22 and (mask_out == 0).sum() > 800:
                sc = self.rng.uniform(0.84, 0.97)
                ch, cw = int(round(INPUT_H * sc)), int(round(INPUT_W * sc))
                y0, x0 = self.rng.randint(0, INPUT_H - ch), self.rng.randint(0, INPUT_W - cw)
                rgb_in = cv2.resize(rgb_in[y0:y0 + ch, x0:x0 + cw], (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
                mask_out = cv2.resize(mask_out[y0 // 2:y0 // 2 + ch // 2, x0 // 2:x0 // 2 + cw // 2], (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST)
            if self.rng.random() < 0.45:
                rgb_in = self._curved_and_cross_grout(rgb_in, mask_out)
            if self.rng.random() < 0.30:
                rgb_in = self._floor_specular_ceiling_glare(rgb_in, mask_out)
            if self.rng.random() < 0.22:
                rgb_in = self._backlit_window_glare(rgb_in)
            if dom != "mono" and self.rng.random() < 0.35:
                g = cv2.cvtColor(rgb_in, cv2.COLOR_RGB2GRAY)
                rgb_in = np.stack([g, g, g], axis=-1)
            if self.rng.random() < 0.65:
                f = rgb_in.astype(np.float32) * self.rng.uniform(0.74, 1.38) + self.rng.uniform(-20.0, 34.0)
                rgb_in = np.clip(f, 0, 255).astype(np.uint8)

        pw = make_contact_weight(mask_out)
        x = np.transpose((rgb_in.astype(np.float32) - MEAN_ARR) / STD_ARR, (2, 0, 1))
        return torch.from_numpy(x), torch.from_numpy(mask_out.astype(np.int64)), torch.from_numpy(pw)


class StratifiedDomainSampler(Sampler):
    """Balanced multi-domain batch sampler supporting arbitrary domain quotas."""

    def __init__(self, domain_indices: dict[str, list[int]], batch_size: int = 32, num_batches: int = 230, seed: int = 20261224):
        self.pools = {k: list(v) for k, v in domain_indices.items() if v}
        assert self.pools, "No non-empty domain pools"
        self.live = {k: [] for k in self.pools}
        self.num_batches = num_batches
        self.rng = random.Random(seed)
        # Allocate per-domain batch slots proportional to sqrt(pool_size) with at least 1 slot each.
        weights = {k: max(1.0, float(len(v)) ** 0.5) for k, v in self.pools.items()}
        w_sum = sum(weights.values())
        self.quotas = {k: max(1, int(round(batch_size * weights[k] / w_sum))) for k in self.pools}

    def _draw(self, k: str, n: int) -> list[int]:
        out = []
        while len(out) < n:
            p = self.live[k]
            if not p:
                p = list(self.pools[k])
                self.rng.shuffle(p)
                self.live[k] = p
            take = min(n - len(out), len(p))
            out.extend(p[:take])
            del p[:take]
        return out

    def __iter__(self):
        for _ in range(self.num_batches):
            b = []
            for k, q in self.quotas.items():
                b.extend(self._draw(k, q))
            self.rng.shuffle(b)
            yield b

    def __len__(self) -> int:
        return self.num_batches


def _baseboard_stats(pred: np.ndarray, gt: np.ndarray, band_h: int = 25) -> tuple[bool, int, int]:
    _, w = gt.shape
    band_fp = 0
    wide_cols = 0
    climbs = []
    for u in range(w):
        ys = np.flatnonzero(gt[:, u] == 0)
        if ys.size < 5 or int(ys[0]) <= 2:
            continue
        y_top = int(ys[0])
        above = gt[max(0, y_top - 4):y_top, u]
        if int((above == 3).sum()) < max(1, len(above) // 2):
            continue
        y0 = max(0, y_top - band_h)
        band_fp += int(((pred[y0:y_top, u] == 0) & (gt[y0:y_top, u] == 3)).sum())
        c = 0
        for y in range(y_top - 1, y0 - 1, -1):
            if pred[y, u] == 0 and gt[y, u] == 3:
                c += 1
            elif gt[y, u] == 3:
                break
        climbs.append(c)
        if c >= 4:
            wide_cols += 1
    p90 = float(np.percentile(climbs, 90)) if climbs else 0.0
    trig = (band_fp >= 400 and wide_cols >= 35) or (p90 >= 6.0 and wide_cols >= 35)
    fl_up = cv2.dilate((gt == 0).astype(np.uint8), K_UP22) > 0
    c_nf = fl_up & ((gt == 1) | (gt == 2) | (gt == 3))
    return trig, int(((pred == 0) & c_nf).sum()), int(c_nf.sum())


@torch.no_grad()
def evaluate(model: PPLiteSegResNet18Fast, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    conf = np.zeros((5, 5), dtype=np.int64)
    bb_trig = cfg_sum = ctot_sum = tot = 0
    unk70_gtfl = gtfl_tot = 0
    for x, y, _ in loader:
        with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
            lg = model(x.to(device)).float()
            probs = torch.softmax(lg, dim=1)
        pr = lg.argmax(dim=1).cpu().numpy().astype(np.uint8)
        pfl = probs[:, 0].cpu().numpy()
        gt = y.numpy()
        v = (gt >= 0) & (gt < 5)
        conf += np.bincount(5 * gt[v].astype(int) + pr[v].astype(int), minlength=25).reshape(5, 5)
        gf = (gt == 0) & v
        unk70_gtfl += int((gf & (pfl < 0.70)).sum())
        gtfl_tot += int(gf.sum())
        for b in range(pr.shape[0]):
            tot += 1
            tr, cfg, ctot = _baseboard_stats(pr[b], gt[b])
            bb_trig += int(tr)
            cfg_sum += cfg
            ctot_sum += ctot
    ious = [float(conf[c, c] / max(1, conf[c, :].sum() + conf[:, c].sum() - conf[c, c])) for c in range(5)]
    fl_fp = float(conf[1:, 0].sum() / max(1, conf[:, 0].sum()))
    fl_fn = float(conf[0, 1:].sum() / max(1, conf[0, :].sum()))
    return {
        "miou4": round(float(np.mean(ious[:4])), 5),
        "ious5": [round(v, 5) for v in ious],
        "floor_iou": round(ious[0], 5),
        "floor_fp_rate": round(fl_fp, 5),
        "floor_fn_rate": round(fl_fn, 5),
        "floor_unk70_rate": round(unk70_gtfl / max(1, gtfl_tot), 5),
        "baseboard_climb_rate": round(bb_trig / max(1, tot), 5),
        "contact_fg_rate": round(cfg_sum / max(1, ctot_sum), 5),
        "total_frames": tot,
    }


def main():
    ap = argparse.ArgumentParser(description="Train PPLiteSegResNet18Fast (v4.3 recipe)")
    ap.add_argument("--manifest", type=Path, required=True, help="JSON with train/val lists")
    ap.add_argument("--data-root", type=Path, default=Path("."))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=26)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--batches-per-epoch", type=int, default=240)
    ap.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 2))
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--force", action="store_true", help="Overwrite if training summary already exists")
    args = ap.parse_args()

    verify_upward_kernels()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_out = args.output_dir / "training_summary.json"
    if summary_out.exists() and not args.force:
        print(f"Summary already exists at {summary_out}; pass --force to retrain.")
        return

    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    train_recs = man["train"]
    val_recs = man["val"]
    domain_pools: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(train_recs):
        rep = max(1, int(r.get("repeat", 1)))
        domain_pools[r.get("domain", "default")].extend([idx] * rep)

    train_loader = DataLoader(
        FloorSeg5Dataset(train_recs, args.data_root, augment=True, seed=args.seed),
        batch_sampler=StratifiedDomainSampler(domain_pools, args.batch_size, args.batches_per_epoch, seed=args.seed),
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        FloorSeg5Dataset(val_recs, args.data_root, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PPLiteSegResNet18Fast(num_classes=5)
    copied = init_from_imagenet_resnet18(model)
    print(f"Initialized ResNet-18 backbone from ImageNet-1K ({copied} tensors) on {device}")
    model = model.to(device)
    criterion = ContactBandFloorLoss(num_classes=5).to(device)

    enc_p, dec_p = [], []
    for n, p in model.named_parameters():
        (enc_p if n.startswith(("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")) else dec_p).append(p)
    opt = torch.optim.AdamW([
        {"params": enc_p, "lr": 3.5e-4, "weight_decay": 1e-4},
        {"params": dec_p, "lr": 1.2e-3, "weight_decay": 2e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-5)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    best_score = -1e9
    ckpt_out = args.output_dir / "best_pp_liteseg_r18_floor5.pt"
    history = []

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        rl = 0.0
        for x, y, pw in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pw = pw.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
                logits, aux8 = model(x)
                loss = criterion(logits.float(), y, pw) + 0.25 * criterion(aux8.float(), y, pw)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            rl += float(loss.item())
        sched.step()

        vm = evaluate(model, val_loader, device)
        score = (
            vm["miou4"]
            - 0.65 * vm["floor_fn_rate"]
            - 0.45 * vm["floor_fp_rate"]
            - 0.35 * vm["floor_unk70_rate"]
            - 0.45 * vm["baseboard_climb_rate"]
            - 0.50 * vm["contact_fg_rate"]
        )
        rec = {"epoch": ep, "loss": round(rl / len(train_loader), 4), "val": vm, "score": round(score, 5), "sec": round(time.time() - t0, 1)}
        history.append(rec)
        mark = ""
        if score > best_score:
            best_score = score
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "metrics": rec}, ckpt_out)
            mark = " *BEST*"
        print(
            f"[Ep {ep:02d}/{args.epochs}] ({rec['sec']:.1f}s) loss={rec['loss']:.4f} "
            f"mIoU4={vm['miou4']*100:.2f}% Fl={vm['floor_iou']*100:.2f}% u70={vm['floor_unk70_rate']*100:.2f}% "
            f"BB={vm['baseboard_climb_rate']*100:.1f}% cFG={vm['contact_fg_rate']*100:.2f}%{mark}",
            flush=True,
        )

    best_sd = torch.load(ckpt_out, map_location="cpu", weights_only=False)
    model.load_state_dict(best_sd["model"], strict=True)
    onnx_out = export_to_onnx(model, args.output_dir / "pp_liteseg_r18_floor5_512x384_opset12.onnx")
    summary = {"best_epoch": best_sd["metrics"]["epoch"], "best_val": best_sd["metrics"]["val"], "onnx": str(onnx_out), "history": history}
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete. Best epoch={summary['best_epoch']} | ONNX={onnx_out}")


if __name__ == "__main__":
    main()
