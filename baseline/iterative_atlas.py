#!/usr/bin/env python3
"""Optimization-based group atlas baseline for the MultiMorph benchmark.

This implements a scaled iterative deformable atlas construction procedure:
optimize one dense displacement field per subject, repeatedly build the atlas
as the mean of warped images, and regularize the transforms for smoothness.
It is the same computational family as the iterative atlas-construction
baseline described in the paper, but reduced for the released demo volumes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from eval.common import clip_unit, load_reoriented_ras, pad_to_divisible


def _resolve_csv(csv_path: Path, release_root: Path) -> pd.DataFrame:
    data = pd.read_csv(csv_path)
    for column in ("img_path", "segmentation_path"):
        if column in data.columns:
            data[column] = [
                str((release_root / value).resolve()) if not Path(value).is_absolute() else value
                for value in data[column]
            ]
    return data


def _load_group(csv_data: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    images = []
    segmentations = []
    for _, row in csv_data.iterrows():
        images.append(clip_unit(torch.from_numpy(load_reoriented_ras(row["img_path"])).float()))
        segmentations.append(torch.from_numpy(load_reoriented_ras(row["segmentation_path"])).float())
    image_tensor = pad_to_divisible(torch.stack(images).unsqueeze(1), divisor=16)
    seg_tensor = pad_to_divisible(torch.stack(segmentations).unsqueeze(1), divisor=16)
    return image_tensor, seg_tensor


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

    release_root = args.release_root.resolve()
    csv_data = _resolve_csv(args.csv_path.resolve(), release_root)
    if args.offset:
        csv_data = csv_data.iloc[args.offset :].reset_index(drop=True)
    if args.limit is not None:
        csv_data = csv_data.iloc[: args.limit].reset_index(drop=True)
    if len(csv_data) < 2:
        raise ValueError("Iterative atlas baseline requires at least two images")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    images, segmentations = _load_group(csv_data)
    start = time.perf_counter()
    displacement = optimize_fields(
        images,
        steps=args.steps,
        lr=args.lr,
        smooth_weight=args.smooth_weight,
        downsample=args.downsample,
    )
    elapsed = time.perf_counter() - start

    warped_images = warp_tensor(images, displacement, mode="bilinear")
    warped_segmentations = warp_tensor(segmentations, displacement, mode="nearest")
    atlas = warped_images.mean(dim=0, keepdim=True).unsqueeze(0)
    atlas_segmentation = torch.mode(warped_segmentations, dim=0, keepdim=True).values.unsqueeze(0)

    np.savez_compressed(
        output_dir / "artifacts.npz",
        atlas=atlas.numpy(),
        displacement=displacement.numpy(),
        velocity=displacement.numpy(),
        warped_images=warped_images.numpy(),
        warped_segmentations=warped_segmentations.numpy(),
        atlas_segmentation=atlas_segmentation.numpy(),
    )
    nib.save(nib.Nifti1Image(atlas.squeeze().numpy(), np.eye(4)), output_dir / "atlas.nii.gz")
    nib.save(
        nib.Nifti1Image(atlas_segmentation.squeeze().numpy(), np.eye(4)),
        output_dir / "atlas_segmentation.nii.gz",
    )

    metadata = {
        "method": "iterative_atlas",
        "algorithm": "optimization-based iterative deformable group atlas construction",
        "n_images": int(images.shape[0]),
        "offset": args.offset,
        "limit": args.limit,
        "image_shape": list(map(int, images.shape[-3:])),
        "transform_count": int(images.shape[0]),
        "optimization_steps": args.steps,
        "downsample": args.downsample,
        "elapsed_seconds": elapsed,
        "seed": args.seed,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, default=WORKSPACE / "data/downloads/multimorph_release")
    parser.add_argument("--csv-path", type=Path, default=WORKSPACE / "data/downloads/multimorph_release/data/oasis_3d_data/metadata.csv")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "outputs/iterative_baseline")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.8)
    parser.add_argument("--smooth-weight", type=float, default=0.08)
    parser.add_argument("--downsample", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
