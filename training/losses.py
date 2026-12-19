"""
Contact-Band Asymmetric Anti-Climb Loss & Pixel Weighting (v4.3).

Targets the #1 failure mode of indoor low-angle robot segmentation:
glossy-tile mirror reflections causing traversable-floor green predictions to climb
0..22 px upward onto baseboards, cabinet toe-kicks, flat books, and door rails.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KERNEL_5 = np.ones((5, 5), dtype=np.uint8)
# Upward-only 22 px dilation kernel at output resolution (256x192):
# In cv2.dilate(src, K), dst(y, x) = max_{(dy,dx) in K} src(y + dy, x + dx).
# Setting bottom half rows [22..44] (dy = 0..+22) marks pixel (y, x) iff GT floor exists 0..22 px BELOW it.
K_UP22 = np.zeros((45, 5), dtype=np.uint8)
K_UP22[22:, :] = 1


def verify_upward_kernels() -> None:
    """Self-test ensuring OpenCV K_UP22 and PyTorch max_pool2d shift strictly UPWARD."""
    test = np.zeros((60, 20), dtype=np.uint8)
    test[40:, :] = 1
    up = cv2.dilate(test, K_UP22)
    assert up[18, 10] == 1 and up[39, 10] == 1 and up[17, 10] == 0, "K_UP22 direction bug"
    t = torch.from_numpy(test).float()[None, None]
    tb = F.max_pool2d(F.pad(t, (1, 1, 0, 22)), kernel_size=(23, 3), stride=1)[0, 0]
    assert tb[18, 10].item() > 0.5 and tb[39, 10].item() > 0.5 and tb[17, 10].item() < 0.5, "PyTorch fl_below bug"


def make_contact_weight(mask: np.ndarray) -> np.ndarray:
    """
    Build per-pixel CE weight map emphasizing the floor/obstacle contact band:
      - Symmetric 2 px floor/non-floor edge guard: 2.8x
      - 0..22 px strictly ABOVE GT floor where GT == 3 (baseboards/door rails): 2.8x
      - 0..22 px strictly ABOVE GT floor where GT in {1, 2} (cabinet bottoms, books, wires): 3.0x
      - Thin hazards (Class 2): >= 2.7x; Dynamic person/pet (Class 4): >= 2.5x
    """
    fl = (mask == 0).astype(np.uint8)
    nf = ((mask != 0) & (mask != 255)).astype(np.uint8)
    edge = (cv2.dilate(fl, KERNEL_5) & cv2.dilate(nf, KERNEL_5)) > 0
    fl_up22 = cv2.dilate(fl, K_UP22) > 0
    contact_c3 = fl_up22 & (mask == 3)
    contact_c12 = fl_up22 & ((mask == 1) | (mask == 2))

    w = np.ones(mask.shape, dtype=np.float32)
    w[edge] = 2.8
    w[contact_c3] = np.maximum(w[contact_c3], 2.8)
    w[contact_c12] = np.maximum(w[contact_c12], 3.0)
    w[mask == 2] = np.maximum(w[mask == 2], 2.7)
    w[mask == 4] = np.maximum(w[mask == 4], 2.5)
    return w


class ContactBandFloorLoss(nn.Module):
    """Combined weighted CE + class-weighted soft Dice + floor/non-floor margins + contact-band margin."""

    def __init__(
        self,
        num_classes: int = 5,
        class_weights=(1.38, 1.78, 2.55, 1.38, 2.45),
        dice_weights=(1.35, 1.52, 1.95, 1.30, 1.90),
        lambda_dice: float = 0.50,
        lambda_floor_margin: float = 0.95,
        lambda_nonfloor_margin: float = 1.00,
        lambda_contact_fg: float = 0.80,
        contact_band_px: int = 22,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.register_buffer("cw", torch.tensor(class_weights, dtype=torch.float32))
        self.register_buffer("dw", torch.tensor(dice_weights, dtype=torch.float32))
        self.lambda_dice = lambda_dice
        self.lambda_fm = lambda_floor_margin
        self.lambda_nfm = lambda_nonfloor_margin
        self.lambda_contact_fg = lambda_contact_fg
        self.contact_band_px = contact_band_px

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, pixel_weights: torch.Tensor) -> torch.Tensor:
        valid = targets != 255
        fv = valid.float()
        safe_t = torch.where(valid, targets, torch.zeros_like(targets))

        ce = F.cross_entropy(logits, targets, weight=self.cw, ignore_index=255, reduction="none")
        w_ce = (ce * pixel_weights * fv).sum() / (fv.sum() + 1.0)

        probs = F.softmax(logits, dim=1) * fv.unsqueeze(1)
        oh = F.one_hot(safe_t, self.num_classes).permute(0, 3, 1, 2).float() * fv.unsqueeze(1)
        inter = (probs * oh).sum((0, 2, 3))
        card = (probs + oh).sum((0, 2, 3))
        l_dice = ((1.0 - (2.0 * inter + 1.0) / (card + 1.0)) * self.dw).sum() / self.dw.sum()

        max_nf = logits[:, 1:].max(dim=1).values
        fm = (targets == 0).float()
        nfm = ((targets != 0) & valid).float()
        l_fm = (F.relu(max_nf - logits[:, 0] + 0.90) * fm).sum() / (fm.sum() + 1.0)
        l_nfm = (F.relu(logits[:, 0] - max_nf + 0.95) * nfm).sum() / (nfm.sum() + 1.0)

        fl_bin = fm.unsqueeze(1)
        pad_b = self.contact_band_px
        fl_below = F.max_pool2d(F.pad(fl_bin, (1, 1, 0, pad_b)), kernel_size=(pad_b + 1, 3), stride=1).squeeze(1)
        contact_nf = ((fl_below > 0.5) & (targets >= 1) & (targets <= 3)).float()
        l_contact_fg = (F.relu(logits[:, 0] - max_nf + 1.05) * contact_nf).sum() / (contact_nf.sum() + 1.0)

        return (
            w_ce
            + self.lambda_dice * l_dice
            + self.lambda_fm * l_fm
            + self.lambda_nfm * l_nfm
            + self.lambda_contact_fg * l_contact_fg
        )
