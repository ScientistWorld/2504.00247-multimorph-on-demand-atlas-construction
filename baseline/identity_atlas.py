#!/usr/bin/env python3
"""No-registration baseline: every subject keeps the identity transform.

Usage: python baseline/identity_atlas.py --group-dir GROUP_DIR --output-dir OUT_DIR
Writes zero displacement fields and the voxelwise mean image as the atlas.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from data.oasis1_gym import load_group_dir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    images, spec = load_group_dir(args.group_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "displacement.npy",
            np.zeros((images.shape[0], 3, *images.shape[1:]), dtype=np.float32))
    affine = nib.load(str(args.group_dir / spec["images"][0])).affine
    nib.save(nib.Nifti1Image(images.mean(axis=0).astype(np.float32), affine),
             str(args.output_dir / "atlas.nii.gz"))
    (args.output_dir / "metadata.json").write_text(
        json.dumps({"method": "identity_mean", "n_images": int(images.shape[0])}, indent=2) + "\n")


if __name__ == "__main__":
    main()
