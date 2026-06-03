#!/usr/bin/env python3
"""Evaluate atlas-construction artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

import numpy as np


def _normalize_warped_segmentations(warped_segmentations: np.ndarray) -> np.ndarray:
    warped = np.asarray(warped_segmentations)
    if warped.ndim == 6 and warped.shape[0] == 1 and warped.shape[2] == 1:
        warped = warped[0, :, 0]
    elif warped.ndim == 5 and warped.shape[1] == 1:
        warped = warped[:, 0]
    elif warped.ndim == 4:
        pass
    elif warped.ndim == 3:
        warped = warped[None, ...]
    else:
        raise ValueError(f"expected warped segmentations as (G,1,H,W,D), got {warped.shape}")
    if warped.ndim != 4:
        raise ValueError(f"expected normalized warped segmentations as (G,H,W,D), got {warped.shape}")
    return warped.astype(int, copy=False)


def _normalize_atlas_segmentation(atlas_segmentation: np.ndarray) -> np.ndarray:
    atlas = np.asarray(atlas_segmentation)
    if atlas.ndim == 6 and atlas.shape[0] == 1 and atlas.shape[1] == 1 and atlas.shape[2] == 1:
        atlas = atlas[0, 0, 0]
    elif atlas.ndim == 5 and atlas.shape[0] == 1 and atlas.shape[1] == 1:
        atlas = atlas[0, 0]
    elif atlas.ndim == 4 and atlas.shape[0] == 1:
        atlas = atlas[0]
    elif atlas.ndim == 3:
        pass
    else:
        raise ValueError(f"expected atlas segmentation as (1,1,H,W,D) or (H,W,D), got {atlas.shape}")
    if atlas.ndim != 3:
        raise ValueError(f"expected normalized atlas segmentation as (H,W,D), got {atlas.shape}")
    return atlas.astype(int, copy=False)


def _dice_to_atlas_with_labels(
    warped_segmentations: np.ndarray,
    atlas_segmentation: np.ndarray,
    labels: list[int] | None = None,
) -> float:
    warped = _normalize_warped_segmentations(warped_segmentations)
    atlas = _normalize_atlas_segmentation(atlas_segmentation)
    if labels is None:
        labels = sorted(set(np.unique(warped).tolist()) | set(np.unique(atlas).tolist()))
    labels = [int(label) for label in labels if int(label) != 0]
    scores = []
    for subject in warped:
        subject_scores = []
        for label in labels:
            a = subject == label
            b = atlas == label
            denom = int(a.sum() + b.sum())
            if denom > 0:
                subject_scores.append((2.0 * int(np.logical_and(a, b).sum())) / denom)
        if subject_scores:
            scores.append(float(np.mean(subject_scores)))
    return float(np.mean(scores)) if scores else 0.0


def dice_to_atlas(warped_segmentations: np.ndarray, atlas_segmentation: np.ndarray) -> float:
    return _dice_to_atlas_with_labels(warped_segmentations, atlas_segmentation)


def split_dice_transfer(warped_segmentations: np.ndarray) -> float:
    """Dice from atlas labels built on one split to held-out warped labels."""
    warped = _normalize_warped_segmentations(warped_segmentations)
    midpoint = warped.shape[0] // 2
    if midpoint == 0 or midpoint == warped.shape[0]:
        return 0.0
    train = warped[:midpoint]
    labels = np.unique(train)
    counts = np.stack([(train == label).sum(axis=0) for label in labels], axis=0)
    atlas_segmentation = labels[np.argmax(counts, axis=0)]
    return _dice_to_atlas_with_labels(
        warped[midpoint:],
        atlas_segmentation,
        labels=[int(label) for label in labels if int(label) != 0],
    )


def jacobian_fold_count(displacement: np.ndarray) -> float:
    disp = np.asarray(displacement)
    if disp.size == 0:
        return 0.0
    if disp.ndim == 6:
        disp = disp.squeeze(0)
    if disp.ndim != 5 or disp.shape[1] != 3:
        raise ValueError(f"expected displacement shape (G,3,H,W,D), got {disp.shape}")
    fold_counts = []
    for field in disp:
        gradients = [np.gradient(field[c]) for c in range(3)]
        j00 = 1.0 + gradients[0][0]
        j01 = gradients[0][1]
        j02 = gradients[0][2]
        j10 = gradients[1][0]
        j11 = 1.0 + gradients[1][1]
        j12 = gradients[1][2]
        j20 = gradients[2][0]
        j21 = gradients[2][1]
        j22 = 1.0 + gradients[2][2]
        det = (
            j00 * (j11 * j22 - j12 * j21)
            - j01 * (j10 * j22 - j12 * j20)
            + j02 * (j10 * j21 - j11 * j20)
        )
        fold_counts.append(float(np.sum(det < 0)))
    return float(np.mean(fold_counts)) if fold_counts else 0.0


def centrality_x1e2(displacement: np.ndarray) -> float:
    disp = np.asarray(displacement)
    if disp.size == 0:
        return 0.0
    if disp.ndim == 6:
        disp = disp.squeeze(0)
    mean_disp = np.mean(disp, axis=0)
    return float(np.mean(np.sum(mean_disp * mean_disp, axis=0)) * 100.0)


def nonbackground_label_count(segmentation: np.ndarray) -> int:
    return len([label for label in np.unique(segmentation).tolist() if int(label) != 0])


def subject_label_count(warped_segmentations: np.ndarray) -> float:
    warped = _normalize_warped_segmentations(warped_segmentations)
    return float(np.mean([nonbackground_label_count(subject) for subject in warped]))


def atlas_label_count(atlas_segmentation: np.ndarray) -> float:
    return float(nonbackground_label_count(_normalize_atlas_segmentation(atlas_segmentation)))


def label_volume_similarity(warped_segmentations: np.ndarray, atlas_segmentation: np.ndarray) -> float:
    warped = _normalize_warped_segmentations(warped_segmentations)
    atlas = _normalize_atlas_segmentation(atlas_segmentation)
    labels = [
        int(label)
        for label in sorted(set(np.unique(warped).tolist()) | set(np.unique(atlas).tolist()))
        if int(label) != 0
    ]
    if not labels:
        return 0.0

    atlas_volumes = np.array([np.sum(atlas == label) for label in labels], dtype=np.float64)
    if float(atlas_volumes.sum()) <= 0.0:
        return 0.0
    atlas_distribution = atlas_volumes / atlas_volumes.sum()

    similarities = []
    for subject in warped:
        subject_volumes = np.array([np.sum(subject == label) for label in labels], dtype=np.float64)
        if float(subject_volumes.sum()) <= 0.0:
            similarities.append(0.0)
            continue
        subject_distribution = subject_volumes / subject_volumes.sum()
        similarities.append(1.0 - 0.5 * float(np.abs(subject_distribution - atlas_distribution).sum()))
    return float(np.mean(similarities)) if similarities else 0.0


def evaluate_run(run_dir: Path) -> dict[str, float]:
    artifacts = np.load(run_dir / "artifacts.npz")
    metadata = json.loads((run_dir / "metadata.json").read_text())
    return {
        "dice_transfer": dice_to_atlas(artifacts["warped_segmentations"], artifacts["atlas_segmentation"]),
        "split_dice_transfer": split_dice_transfer(artifacts["warped_segmentations"]),
        "label_volume_similarity": label_volume_similarity(
            artifacts["warped_segmentations"],
            artifacts["atlas_segmentation"],
        ),
        "subject_label_count": subject_label_count(artifacts["warped_segmentations"]),
        "atlas_label_count": atlas_label_count(artifacts["atlas_segmentation"]),
        "folds": jacobian_fold_count(artifacts["displacement"]),
        "centrality_x1e2": centrality_x1e2(artifacts["displacement"]),
        "transform_count": float(metadata.get("transform_count", 0)),
        "optimization_steps": float(metadata.get("optimization_steps", 0)),
        "construction_time_min": float(metadata.get("elapsed_seconds", 0.0)) / 60.0,
    }


def run(args: argparse.Namespace) -> None:
    results = {}
    for method_name, run_dir in args.run:
        results[method_name] = evaluate_run(Path(run_dir))

    scores = {"experiments": {args.experiment: {"results": results}}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="oasis3_t1_atlas")
    parser.add_argument("--output", type=Path, default=WORKSPACE / "scoring/scores.json")
    parser.add_argument(
        "--run",
        action="append",
        nargs=2,
        metavar=("METHOD_NAME", "RUN_DIR"),
        required=True,
        help="Method name and directory containing artifacts.npz/metadata.json.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
