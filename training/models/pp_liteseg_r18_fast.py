"""
PPLiteSegResNet18Fast: Zero-CPU-Fallback Semantic Segmentation Architecture for Rockchip RV1126B NPU.

Design choices for 100% NPU residency on RKNN-Toolkit2 (RV1126B INT8):
  - Standard ResNet-18 encoder (Conv2d, BatchNorm2d, ReLU, MaxPool2d, residual Add).
  - SPPMFast multi-scale context module using fixed-stride AvgPool2d + AdaptiveAvgPool2d(1)
    and bilinear Resize (align_corners=False) fused by element-wise Add.
  - UAFMFast attention fusion using 1x1 Conv + Sigmoid channel/spatial gates (zero unsupported
    GroupNorm, LayerNorm, Attention matmul, or dynamic ReduceMean ops that trigger CPU fallback).
  - Input:  1 x 3 x 384 x 512 (RGB, ImageNet-normalized; RKNN compiles NHWC UINT8 RGB natively).
  - Output: 1 x 5 x 192 x 256 (half-resolution logits; 5 semantic classes reduced on-device to 3 nav roles).
"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_W, INPUT_H = 512, 384
OUT_W, OUT_H = 256, 192
IMAGENET_MEAN = (123.675, 116.28, 103.53)
IMAGENET_STD = (58.395, 57.12, 57.375)

CLASS_NAMES = (
    "traversable_floor",   # 0 -> TraversableFloor
    "rigid_obstacle",      # 1 -> StaticObstacle (ProbabilitySum 1+2+3)
    "thin_hazard",         # 2 -> StaticObstacle (wires, chair legs, small low hazards)
    "wall_background",     # 3 -> StaticObstacle (walls, baseboards, doors, curtains)
    "dynamic_person_pet",  # 4 -> DynamicObject
)


class ConvBNReLU(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__(
            nn.Conv2d(c_in, c_out, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )


class BasicBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.downsample = None
        if stride != 1 or c_in != c_out:
            self.downsample = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class SPPMFast(nn.Module):
    def __init__(self, c_in: int, inter_ch: int = 96, out_ch: int = 128):
        super().__init__()
        self.b1 = nn.Sequential(nn.AvgPool2d(3, stride=2, padding=1), ConvBNReLU(c_in, inter_ch, 1, 1, 0))
        self.b2 = nn.Sequential(nn.AvgPool2d(5, stride=4, padding=2), ConvBNReLU(c_in, inter_ch, 1, 1, 0))
        self.b3 = nn.Sequential(nn.AdaptiveAvgPool2d(1), ConvBNReLU(c_in, inter_ch, 1, 1, 0))
        self.out = ConvBNReLU(inter_ch, out_ch, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sz = x.shape[2:]
        s = (
            F.interpolate(self.b1(x), size=sz, mode="bilinear", align_corners=False)
            + F.interpolate(self.b2(x), size=sz, mode="bilinear", align_corners=False)
            + F.interpolate(self.b3(x), size=sz, mode="bilinear", align_corners=False)
        )
        return self.out(s)


class UAFMFast(nn.Module):
    def __init__(self, hi_ch: int, lo_ch: int, out_ch: int):
        super().__init__()
        self.proj_lo = ConvBNReLU(lo_ch, out_ch, 1, 1, 0)
        self.proj_hi = ConvBNReLU(hi_ch, out_ch, 1, 1, 0)
        mid = max(16, out_ch // 2)
        self.attn = nn.Sequential(
            nn.Conv2d(out_ch * 2, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_ch, 1),
            nn.Sigmoid(),
        )
        self.out = ConvBNReLU(out_ch, out_ch, 3, 1, 1)

    def forward(self, hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(self.proj_hi(hi), size=lo.shape[2:], mode="bilinear", align_corners=False)
        low = self.proj_lo(lo)
        a = self.attn(torch.cat([up, low], dim=1))
        return self.out(up * a + low * (1.0 - a))


class PPLiteSegResNet18Fast(nn.Module):
    """5-class indoor traversable-floor & obstacle segmentation model for RV1126B."""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = nn.Sequential(BasicBlock(64, 64, 1), BasicBlock(64, 64, 1))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128, 1))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256, 1))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512, 1))
        self.sppm = SPPMFast(512, 96, 128)
        self.uafm16 = UAFMFast(128, 256, 128)
        self.uafm8 = UAFMFast(128, 128, 96)
        self.uafm4 = UAFMFast(96, 64, 64)
        self.uafm2 = UAFMFast(64, 64, 48)
        self.head = nn.Sequential(ConvBNReLU(48, 48, 3, 1, 1), nn.Conv2d(48, num_classes, 1))
        self.aux8 = nn.Sequential(ConvBNReLU(96, 48, 3, 1, 1), nn.Conv2d(48, num_classes, 1))

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        f2 = self.relu(self.bn1(self.conv1(x)))
        f4 = self.layer1(self.maxpool(f2))
        f8 = self.layer2(f4)
        f16 = self.layer3(f8)
        f32 = self.layer4(f16)
        d16 = self.uafm16(self.sppm(f32), f16)
        d8 = self.uafm8(d16, f8)
        d4 = self.uafm4(d8, f4)
        d2 = self.uafm2(d4, f2)
        logits = self.head(d2)
        if self.training:
            aux = F.interpolate(self.aux8(d8), size=logits.shape[2:], mode="bilinear", align_corners=False)
            return logits, aux
        return logits


def init_from_imagenet_resnet18(model: PPLiteSegResNet18Fast) -> int:
    """Load clean ImageNet-1K pretrained weights into the ResNet-18 encoder."""
    from torchvision.models import ResNet18_Weights, resnet18

    tv = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    src = tv.state_dict()
    dst = model.state_dict()
    copied = 0
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            dst[k].copy_(v)
            copied += 1
    model.load_state_dict(dst, strict=True)
    return copied


def export_to_onnx(
    model: PPLiteSegResNet18Fast,
    onnx_path: Union[str, Path],
    input_h: int = INPUT_H,
    input_w: int = INPUT_W,
    opset: int = 12,
) -> Path:
    """Export eval-mode model to static batch-1 ONNX opset-12 ready for RKNN-Toolkit2."""
    import onnx

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = PPLiteSegResNet18Fast(num_classes=model.num_classes).eval()
    model_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()}, strict=True)

    kw = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input_rgb"],
        output_names=["logits"],
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False

    torch.onnx.export(model_cpu, torch.randn(1, 3, input_h, input_w), str(onnx_path), **kw)
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    return onnx_path
