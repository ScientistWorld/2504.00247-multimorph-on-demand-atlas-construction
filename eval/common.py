"""Shared data and tensor utilities for method-agnostic evaluation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform


def load_reoriented_ras(filename: str) -> np.ndarray:
    img = nib.load(filename)
    orig_ornt = io_orientation(img.affine)
    target_ornt = axcodes2ornt(("R", "A", "S"))
    transform_ornt = ornt_transform(orig_ornt, target_ornt)
    return apply_orientation(img.get_fdata(), transform_ornt).copy()


def clip_unit(image: torch.Tensor, pct: float = 0.998) -> torch.Tensor:
    img_min = torch.min(image)
    img_max = torch.quantile(image, pct)
    clipped = (image - img_min) / torch.clamp(img_max - img_min, min=1e-6)
    return torch.clamp(clipped, 0, 1)


def pad_to_divisible(img: torch.Tensor, divisor: int = 16) -> torch.Tensor:
    if img.ndim != 5:
        raise ValueError(f"expected (G,C,H,W,D), got {tuple(img.shape)}")
    _, _, h, w, d = img.shape
    pad_h = (divisor - h % divisor) % divisor
    pad_w = (divisor - w % divisor) % divisor
    pad_d = (divisor - d % divisor) % divisor
    padding = [
        pad_d // 2,
        pad_d - pad_d // 2,
        pad_w // 2,
        pad_w - pad_w // 2,
        pad_h // 2,
        pad_h - pad_h // 2,
    ]
    return F.pad(img, padding, mode="constant", value=0)
