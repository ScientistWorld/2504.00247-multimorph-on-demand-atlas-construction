#!/usr/bin/env python3
"""No-registration mean atlas baseline for the MultiMorph demo data."""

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


def run(args: argparse.Namespace) -> None:
    start = time.perf_counter()
    release_root = args.release_root.resolve()
    csv_data = _resolve_csv(args.csv_path.resolve(), release_root)
    if args.offset:
        csv_data = csv_data.iloc[args.offset :].reset_index(drop=True)
    if args.limit is not None:
        csv_data = csv_data.iloc[: args.limit].reset_index(drop=True)
    if len(csv_data) < 2:
        raise ValueError("Identity atlas baseline requires at least two images")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    images = []
    segmentations = []
    for _, row in csv_data.iterrows():
        images.append(clip_unit(torch.from_numpy(load_reoriented_ras(row["img_path"])).float()))
        segmentations.append(torch.from_numpy(load_reoriented_ras(row["segmentation_path"])).float())
    image_tensor = pad_to_divisible(torch.stack(images).unsqueeze(1), divisor=16).unsqueeze(0)
    seg_tensor = pad_to_divisible(torch.stack(segmentations).unsqueeze(1), divisor=16).unsqueeze(0)

    atlas = torch.mean(image_tensor, dim=1, keepdim=True)
    atlas_segmentation = torch.mode(seg_tensor, dim=1, keepdim=True).values
    zeros = torch.zeros((image_tensor.shape[1], 3, *image_tensor.shape[-3:]), dtype=torch.float32)

    np.savez_compressed(
        output_dir / "artifacts.npz",
        atlas=atlas.squeeze(0).numpy(),
        displacement=zeros.numpy(),
        velocity=zeros.numpy(),
        warped_images=image_tensor.squeeze(0).numpy(),
        warped_segmentations=seg_tensor.squeeze(0).numpy(),
        atlas_segmentation=atlas_segmentation.squeeze(0).numpy(),
    )
    nib.save(nib.Nifti1Image(atlas.squeeze().numpy(), np.eye(4)), output_dir / "atlas.nii.gz")
    nib.save(
        nib.Nifti1Image(atlas_segmentation.squeeze().numpy(), np.eye(4)),
        output_dir / "atlas_segmentation.nii.gz",
    )
    metadata = {
        "method": "identity_mean",
        "algorithm": "unregistered mean image and voxelwise mode segmentation",
        "n_images": int(image_tensor.shape[1]),
        "offset": args.offset,
        "limit": args.limit,
        "image_shape": list(map(int, image_tensor.shape[-3:])),
        "transform_count": 0,
        "optimization_steps": 0,
        "elapsed_seconds": time.perf_counter() - start,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, default=WORKSPACE / "data/downloads/multimorph_release")
    parser.add_argument("--csv-path", type=Path, default=WORKSPACE / "data/downloads/multimorph_release/data/oasis_3d_data/metadata.csv")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "outputs/identity_baseline")
    parser.add_argument("--offset", type=int, default=0, help="Skip this many rows from the metadata CSV.")
    parser.add_argument("--limit", type=int, default=None, help="Use at most this many rows from the metadata CSV.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
