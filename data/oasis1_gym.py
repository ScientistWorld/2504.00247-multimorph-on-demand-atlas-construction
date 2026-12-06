"""Data utilities for the OASIS-1 group-atlas gym (visible fit/dev subjects).

The gym's volumes come from the public neurite-oasis v1.0 release (414 OASIS-1
subjects, FreeSurfer-processed, affinely aligned, skull-stripped, scaled to
[0, 1], with a 35-structure segmentation). `scripts/download.sh` extracts the
fit and dev subjects listed in `data/oasis1_gym_subjects.json` into
`data/downloads/neurite_oasis/<subject>/aligned_{norm,seg35}.nii.gz`.

Every volume the gym hands to a method is on one canonical grid:
RAS voxel order, 1 mm isotropic, shape (160, 192, 160). It is the grid of the
OASIS demo volumes shipped with the released atlas-construction checkpoint;
the neurite-oasis volumes (LIA, 160 x 192 x 224) map onto it by a pure crop
and axis reordering, with no resampling.

This module does not import from `method/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

DATA_DIR = Path(__file__).resolve().parent
WORKSPACE = DATA_DIR.parent
NEURITE_DIR = DATA_DIR / "downloads" / "neurite_oasis"
SUBJECTS_FILE = DATA_DIR / "oasis1_gym_subjects.json"

GRID_SHAPE = (160, 192, 160)
# RAS affine of the canonical grid (world mm = voxel index + offset).
GRID_AFFINE = np.array(
    [
        [1.0, 0.0, 0.0, -80.0],
        [0.0, 1.0, 0.0, -104.0],
        [0.0, 0.0, 1.0, -80.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)

# neurite-oasis aligned volumes are LIA (i -> left, j -> inferior, k -> anterior)
# with world x = 80 - i, z = 96 - j, y = -112 + k. The canonical grid in LIA
# terms has x = 79 - i', z = 79 - j', y = -104 + k', so i = i' + 1, j = j' + 17,
# k = k' + 8.
_LIA_OFFSETS = (1, 17, 8)
_LIA_CROP_SHAPE = (160, 160, 192)


def lia_to_canonical(volume: np.ndarray) -> np.ndarray:
    """Crop a neurite-oasis LIA (160, 192, 224) volume to the canonical RAS grid."""
    vol = np.asarray(volume)
    if vol.shape != (160, 192, 224):
        raise ValueError(f"expected neurite-oasis aligned shape (160, 192, 224), got {vol.shape}")
    crop = np.zeros(_LIA_CROP_SHAPE, dtype=vol.dtype)
    oi, oj, ok = _LIA_OFFSETS
    i_end = min(vol.shape[0], oi + _LIA_CROP_SHAPE[0])
    crop[: i_end - oi] = vol[oi:i_end, oj : oj + _LIA_CROP_SHAPE[1], ok : ok + _LIA_CROP_SHAPE[2]]
    # LIA (i, j, k) -> RAS (a, b, c): a = 159 - i, b = k, c = 159 - j
    ras = np.transpose(crop, (0, 2, 1))[::-1, :, ::-1]
    return np.ascontiguousarray(ras)


def subject_lists() -> dict[str, list[str]]:
    return json.loads(SUBJECTS_FILE.read_text())


def fit_subjects() -> list[str]:
    return list(subject_lists()["fit"])


def dev_subjects() -> list[str]:
    return list(subject_lists()["dev"])


def load_subject(subject: str, root: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (image float32 in [0, 1], segmentation uint8) on the canonical grid."""
    base = (root or NEURITE_DIR) / subject
    image = nib.load(str(base / "aligned_norm.nii.gz")).get_fdata(dtype=np.float32)
    seg = np.asarray(nib.load(str(base / "aligned_seg35.nii.gz")).dataobj)
    image = np.clip(lia_to_canonical(image), 0.0, 1.0).astype(np.float32)
    seg = lia_to_canonical(seg).astype(np.uint8)
    return image, seg


def quantize_image(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(image, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)


def save_canonical_image(path: Path, image_u8: np.ndarray) -> None:
    """Save a uint8 volume whose stored intensity scale maps 255 -> 1.0."""
    img = nib.Nifti1Image(np.asarray(image_u8, dtype=np.uint8), GRID_AFFINE)
    img.header.set_slope_inter(1.0 / 255.0, 0.0)
    img.header.set_xyzt_units("mm")
    nib.save(img, str(path))


def save_canonical_labels(path: Path, seg_u8: np.ndarray) -> None:
    img = nib.Nifti1Image(np.asarray(seg_u8, dtype=np.uint8), GRID_AFFINE)
    img.header.set_xyzt_units("mm")
    nib.save(img, str(path))


def load_group_dir(group_dir: Path) -> tuple[np.ndarray, dict]:
    """Load the images of a gym group directory as float32 (m, H, W, D) in [0, 1]."""
    group_dir = Path(group_dir)
    spec = json.loads((group_dir / "group.json").read_text())
    images = [
        nib.load(str(group_dir / rel)).get_fdata(dtype=np.float32) for rel in spec["images"]
    ]
    return np.stack(images, axis=0), spec
