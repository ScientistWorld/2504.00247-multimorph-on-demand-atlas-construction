#!/usr/bin/env python3
"""Optimization-based group atlas baseline for the MultiMorph benchmark.

This implements a scaled iterative deformable atlas construction procedure:
optimize one dense displacement field per subject, repeatedly build the atlas
as the mean of warped images, and regularize the transforms for smoothness.
It is the same computational family as the iterative atlas-construction
baseline described in the paper (ANTs SyGN), reduced in scale.

Usage: python baseline/iterative_atlas.py --group-dir GROUP_DIR --output-dir OUT_DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from data.oasis1_gym import load_group_dir


def clip_unit(image: torch.Tensor, pct: float = 0.998) -> torch.Tensor:
    img_min = torch.min(image)
    img_max = torch.quantile(image, pct)
    clipped = (image - img_min) / torch.clamp(img_max - img_min, min=1e-6)
    return torch.clamp(clipped, 0, 1)


def _load_group(group_dir: Path) -> tuple[torch.Tensor, dict]:
    images, spec = load_group_dir(group_dir)
    tensor = torch.stack([clip_unit(torch.from_numpy(img)) for img in images]).unsqueeze(1)
    return tensor, spec


def _make_base_grid(h: int, w: int, d: int, device: torch.device) -> torch.Tensor:
    zz, yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, d, device=device),
        torch.linspace(-1, 1, h, device=device),
        torch.linspace(-1, 1, w, device=device),
        indexing="ij",
    )
    return torch.stack([xx, yy, zz], dim=-1)


def warp_tensor(
    tensor: torch.Tensor,
    displacement: torch.Tensor,
    *,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Warp `(N,C,H,W,D)` tensors by voxel displacements `(N,3,H,W,D)`."""
    n, _, h, w, d = tensor.shape
    base = _make_base_grid(h, w, d, tensor.device).unsqueeze(0).expand(n, -1, -1, -1, -1)
    disp = displacement
    disp_x = 2.0 * disp[:, 1].permute(0, 3, 1, 2) / max(w - 1, 1)
    disp_y = 2.0 * disp[:, 0].permute(0, 3, 1, 2) / max(h - 1, 1)
    disp_z = 2.0 * disp[:, 2].permute(0, 3, 1, 2) / max(d - 1, 1)
    grid = base + torch.stack([disp_x, disp_y, disp_z], dim=-1)
    warped = F.grid_sample(
        tensor.permute(0, 1, 4, 2, 3),
        grid,
        mode=mode,
        padding_mode="border",
        align_corners=True,
    )
    return warped.permute(0, 1, 3, 4, 2)


def smoothness_loss(displacement: torch.Tensor) -> torch.Tensor:
    terms = []
    for axis in (2, 3, 4):
        terms.append(torch.mean(torch.diff(displacement, dim=axis) ** 2))
    return sum(terms) / len(terms)


def optimize_fields(
    images: torch.Tensor,
    *,
    steps: int,
    lr: float,
    smooth_weight: float,
    downsample: int,
) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_images = images.to(device)
    if downsample > 1:
        opt_images = F.avg_pool3d(
            full_images.permute(0, 1, 4, 2, 3),
            kernel_size=downsample,
            stride=downsample,
            ceil_mode=False,
        ).permute(0, 1, 3, 4, 2)
    else:
        opt_images = full_images

    displacement = torch.zeros(
        (opt_images.shape[0], 3, *opt_images.shape[-3:]),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    optimizer = torch.optim.Adam([displacement], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        centered = displacement - displacement.mean(dim=0, keepdim=True)
        warped = warp_tensor(opt_images, centered, mode="bilinear")
        atlas = warped.mean(dim=0, keepdim=True)
        alignment = torch.mean((warped - atlas) ** 2)
        loss = alignment + smooth_weight * smoothness_loss(centered)
        loss.backward()
        optimizer.step()

    final = (displacement - displacement.mean(dim=0, keepdim=True)).detach()
    if downsample > 1:
        final = F.interpolate(
            final,
            size=full_images.shape[-3:],
            mode="trilinear",
            align_corners=True,
        ) * float(downsample)
    return final.cpu()


def run(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    images, spec = _load_group(args.group_dir)
    if images.shape[0] < 2:
        raise ValueError("Iterative atlas baseline requires at least two images")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    displacement = optimize_fields(
        images,
        steps=args.steps,
        lr=args.lr,
        smooth_weight=args.smooth_weight,
        downsample=args.downsample,
    )
    np.save(output_dir / "displacement.npy", displacement.numpy().astype(np.float32))
    with torch.no_grad():
        atlas = warp_tensor(images, displacement, mode="bilinear").mean(dim=0)[0]
    affine = nib.load(str(args.group_dir / spec["images"][0])).affine
    nib.save(nib.Nifti1Image(atlas.numpy().astype(np.float32), affine), str(output_dir / "atlas.nii.gz"))
    metadata = {
        "method": "iterative_atlas",
        "algorithm": "optimization-based iterative deformable group atlas construction",
        "n_images": int(images.shape[0]),
        "optimization_steps": args.steps,
        "downsample": args.downsample,
        "seed": args.seed,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.8)
    parser.add_argument("--smooth-weight", type=float, default=0.08)
    parser.add_argument("--downsample", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
