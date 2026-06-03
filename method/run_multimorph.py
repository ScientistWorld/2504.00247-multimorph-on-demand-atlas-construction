#!/usr/bin/env python3
"""Run the released MultiMorph 3D inference model and save eval artifacts."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NEURITE_BACKEND", "pytorch")
os.environ.setdefault("VXM_BACKEND", "pytorch")

import nibabel as nib
import numpy as np
import pandas as pd
import torch


WORKSPACE = Path(__file__).resolve().parents[1]
UPSTREAM_SRC = WORKSPACE / "method" / "multimorph_upstream" / "src"
sys.path.insert(0, str(UPSTREAM_SRC))

from build_atlas_inference import load_model, warp_segmentation  # noqa: E402
from dataloader import PadtoDivisible, SubGroupLoader3D  # noqa: E402
import layers  # noqa: E402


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
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    release_root = args.release_root.resolve()
    csv_path = args.csv_path.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_data = _resolve_csv(csv_path, release_root)
    if args.offset:
        csv_data = csv_data.iloc[args.offset :].reset_index(drop=True)
    if args.limit is not None:
        csv_data = csv_data.iloc[: args.limit].reset_index(drop=True)
    if len(csv_data) < 2:
        raise ValueError("MultiMorph atlas construction requires at least two images")
    segmentations = csv_data["segmentation_path"].tolist() if "segmentation_path" in csv_data else None
    dataset = SubGroupLoader3D(
        data=csv_data["img_path"].tolist(),
        labels=None,
        segmentations=segmentations,
        file_names=csv_data["img_path"].tolist(),
        segmentation_to_one_hot=False,
        transform=PadtoDivisible(),
    )

    img_size = dataset._get_img_size()
    model = load_model(str(args.model_path.resolve()), img_size)
    model.eval()

    warp_layer = layers.group.Warp3d(img_size)
    sample = dataset[0]
    image = sample["image"].unsqueeze(0)
    segmentation = sample["segmentation"].unsqueeze(0) if sample["segmentation"] is not None else None

    start = time.perf_counter()
    with torch.no_grad():
        displacement = model(image)
        velocity = model.velocity_field
        warped_images = warp_layer(image, displacement)
        atlas = torch.mean(warped_images, dim=1, keepdim=True)
        if segmentation is not None:
            warped_segmentations, atlas_segmentation = warp_segmentation(
                segmentation,
                displacement,
                interpolation_mode="nearest",
            )
        else:
            warped_segmentations = None
            atlas_segmentation = None
    elapsed = time.perf_counter() - start

    np.savez_compressed(
        output_dir / "artifacts.npz",
        atlas=atlas.squeeze(0).cpu().numpy(),
        displacement=displacement.squeeze(0).cpu().numpy(),
        velocity=velocity.squeeze(0).cpu().numpy(),
        warped_images=warped_images.squeeze(0).cpu().numpy(),
        warped_segmentations=(
            warped_segmentations.squeeze(0).cpu().numpy()
            if warped_segmentations is not None
            else np.empty((0,), dtype=np.float32)
        ),
        atlas_segmentation=(
            atlas_segmentation.squeeze(0).cpu().numpy()
            if atlas_segmentation is not None
            else np.empty((0,), dtype=np.float32)
        ),
    )

    nib.save(
        nib.Nifti1Image(atlas.squeeze().cpu().numpy(), np.eye(4)),
        output_dir / "atlas.nii.gz",
    )
    if atlas_segmentation is not None:
        nib.save(
            nib.Nifti1Image(atlas_segmentation.squeeze().cpu().numpy(), np.eye(4)),
            output_dir / "atlas_segmentation.nii.gz",
        )

    metadata = {
        "method": "multimorph",
        "algorithm": "GroupNet3D GroupBlock mean feature sharing with centered SVF integration",
        "model_path": str(args.model_path),
        "csv_path": str(csv_path),
        "n_images": int(image.shape[1]),
        "offset": args.offset,
        "limit": args.limit,
        "image_shape": list(map(int, image.shape[-3:])),
        "elapsed_seconds": elapsed,
        "transform_count": int(image.shape[1]),
        "seed": args.seed,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, default=WORKSPACE / "data/downloads/multimorph_release")
    parser.add_argument("--csv-path", type=Path, default=WORKSPACE / "data/downloads/multimorph_release/data/oasis_3d_data/metadata.csv")
    parser.add_argument("--model-path", type=Path, default=WORKSPACE / "data/downloads/multimorph_release/models/model_cvpr.pt")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "outputs/multimorph_demo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0, help="Skip this many rows from the metadata CSV.")
    parser.add_argument("--limit", type=int, default=None, help="Use at most this many rows from the metadata CSV.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
