#!/usr/bin/env python3
"""Build the hidden test set in eval/test/data/ (run once; outputs are committed).

Input: the raw neurite-oasis v1.0 folders of the subjects listed in
eval/test/data/subjects.json (aligned_norm.nii.gz, aligned_seg35.nii.gz), e.g.
extracted with

  curl -L "https://huggingface.co/datasets/DalcaLab/neurite-oasis/resolve/main/neurite-oasis.v1.0.tar?download=true" \
    | tar -x --wildcards '*/aligned_norm.nii.gz' '*/aligned_seg35.nii.gz'

Each subject is cropped onto the canonical RAS grid (160, 192, 160) without
resampling, its image quantised to uint8 (stored scale 1/255), and its label
map compressed and encrypted. The raw folders must be deleted afterwards so
the answers exist only here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import DATA, GRID_SHAPE, LABELS, encrypt_labels  # noqa: E402

GRID_AFFINE = np.array([[1.0, 0, 0, -80.0], [0, 1.0, 0, -104.0], [0, 0, 1.0, -80.0], [0, 0, 0, 1.0]])


def lia_to_canonical(volume: np.ndarray) -> np.ndarray:
    vol = np.asarray(volume)
    assert vol.shape == (160, 192, 224), vol.shape
    crop = np.zeros((160, 160, 192), dtype=vol.dtype)
    crop[:159] = vol[1:160, 17:177, 8:200]
    return np.ascontiguousarray(np.transpose(crop, (0, 2, 1))[::-1, :, ::-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    args = parser.parse_args()

    subjects = json.loads((DATA / "subjects.json").read_text())["test"]
    (DATA / "images").mkdir(parents=True, exist_ok=True)
    (DATA / "labels").mkdir(parents=True, exist_ok=True)
    label_sha, volumes = [], []
    for index, subject in enumerate(subjects):
        image = nib.load(str(args.raw_dir / subject / "aligned_norm.nii.gz")).get_fdata(dtype=np.float32)
        seg = np.asarray(nib.load(str(args.raw_dir / subject / "aligned_seg35.nii.gz")).dataobj)
        image = lia_to_canonical(np.clip(image, 0.0, 1.0))
        seg = lia_to_canonical(seg).astype(np.uint8)
        assert image.shape == GRID_SHAPE and seg.shape == GRID_SHAPE
        image_u8 = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
        nii = nib.Nifti1Image(image_u8, GRID_AFFINE)
        nii.header.set_slope_inter(1.0 / 255.0, 0.0)
        nii.header.set_xyzt_units("mm")
        nib.save(nii, str(DATA / "images" / f"{index:03d}.nii.gz"))
        (DATA / "labels" / f"{index:03d}.bin").write_bytes(encrypt_labels(seg, index))
        label_sha.append(hashlib.sha256(seg.tobytes()).hexdigest())
        volumes.append({str(lab): int((seg == lab).sum()) for lab in LABELS})
        print(f"{index:03d} {subject}: brain voxels={int((seg > 0).sum())}", flush=True)

    manifest = {
        "n_subjects": len(subjects),
        "grid_shape": list(GRID_SHAPE),
        "label_sha256": label_sha,
        "median_label_volume": {
            str(lab): float(np.median([v[str(lab)] for v in volumes])) for lab in LABELS
        },
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
