#!/usr/bin/env python3
"""Sanity check: neurite-oasis volumes cropped by data/oasis1_gym.py land on the
grid of the demo volumes shipped with the released checkpoint (same subjects
OAS1_0001-0004 exist in both releases)."""

from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))
from data.oasis1_gym import load_subject  # noqa: E402

DEMO = WS / "data/downloads/oasis3d_demo/data/oasis_3d_data"


def ras(path: Path) -> np.ndarray:
    img = nib.load(str(path))
    t = ornt_transform(io_orientation(img.affine), axcodes2ornt(("R", "A", "S")))
    return apply_orientation(np.asarray(img.dataobj), t)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


for k in range(1, 5):
    sub = f"OASIS_OAS1_000{k}_MR1"
    img, seg = load_subject(sub)
    demo_img = ras(DEMO / sub / "aligned_t1w.nii.gz").astype(np.float32)
    demo_seg = ras(DEMO / sub / "aligned_t1w_seg_seg35.nii.gz").astype(np.int32)
    brain_n = seg > 0
    brain_d = demo_seg > 0
    overlap = 2 * (brain_n & brain_d).sum() / (brain_n.sum() + brain_d.sum())
    shifts = {}
    for axis in range(3):
        for s in (-2, -1, 1, 2):
            shifts[(axis, s)] = ncc(np.roll(img, s, axis=axis), demo_img)
    best = max(shifts, key=shifts.get)
    print(f"{sub}: shape {img.shape} vs demo {demo_img.shape}; image NCC {ncc(img, demo_img):.4f} "
          f"(best 1-axis shift {best} -> {shifts[best]:.4f}); brain-mask Dice {overlap:.4f}; "
          f"brain voxels at grid border {int(brain_n[[0, -1]].sum() + brain_n[:, [0, -1]].sum() + brain_n[:, :, [0, -1]].sum())}")
