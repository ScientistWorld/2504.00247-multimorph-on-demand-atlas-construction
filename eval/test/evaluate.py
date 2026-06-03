#!/usr/bin/env python3
"""Held-out test-slice scorer for atlas-construction output artifacts.

This evaluator intentionally does not import from eval/train. If
scoring/scores_train.json exists, the same experiment/method entries are scored
on the held-out slice so train/test gaps are directly comparable.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[2]
OUTPUTS = WORKSPACE / "outputs"
TRAIN_SCORES = WORKSPACE / "scoring/scores_train.json"
SCORES_OUT = WORKSPACE / "scoring/scores_test.json"

FULL_EXPERIMENT = "oasis3_t1_atlas"
SUBGROUP_EXPERIMENT = "subgroup_atlas_construction"


def normalize_warped_segmentations(warped_segmentations: np.ndarray) -> np.ndarray:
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


def normalize_atlas_segmentation(atlas_segmentation: np.ndarray) -> np.ndarray:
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


def normalize_displacement(displacement: np.ndarray) -> np.ndarray:
    disp = np.asarray(displacement)
    if disp.size == 0:
        return disp
    if disp.ndim == 6:
        disp = disp.squeeze(0)
    if disp.ndim != 5 or disp.shape[1] != 3:
        raise ValueError(f"expected displacement shape (G,3,H,W,D), got {disp.shape}")
    return disp


def dice_to_atlas_with_labels(
    warped_segmentations: np.ndarray,
    atlas_segmentation: np.ndarray,
    labels: list[int] | None = None,
) -> float:
    warped = normalize_warped_segmentations(warped_segmentations)
    atlas = normalize_atlas_segmentation(atlas_segmentation)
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


def split_dice_transfer(warped_segmentations: np.ndarray) -> float:
    warped = normalize_warped_segmentations(warped_segmentations)
    midpoint = warped.shape[0] // 2
    if midpoint == 0 or midpoint == warped.shape[0]:
        return 0.0
    train = warped[:midpoint]
    labels = np.unique(train)
    counts = np.stack([(train == label).sum(axis=0) for label in labels], axis=0)
    atlas_segmentation = labels[np.argmax(counts, axis=0)]
    return dice_to_atlas_with_labels(
        warped[midpoint:],
        atlas_segmentation,
        labels=[int(label) for label in labels if int(label) != 0],
    )


def jacobian_fold_count(displacement: np.ndarray) -> float:
    disp = normalize_displacement(displacement)
    if disp.size == 0:
        return 0.0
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
    disp = normalize_displacement(displacement)
    if disp.size == 0:
        return 0.0
    mean_disp = np.mean(disp, axis=0)
    return float(np.mean(np.sum(mean_disp * mean_disp, axis=0)) * 100.0)


def nonbackground_label_count(segmentation: np.ndarray) -> int:
    return len([label for label in np.unique(segmentation).tolist() if int(label) != 0])


def subject_label_count(warped_segmentations: np.ndarray) -> float:
    warped = normalize_warped_segmentations(warped_segmentations)
    return float(np.mean([nonbackground_label_count(subject) for subject in warped]))


def atlas_label_count(atlas_segmentation: np.ndarray) -> float:
    return float(nonbackground_label_count(normalize_atlas_segmentation(atlas_segmentation)))


def label_volume_similarity(warped_segmentations: np.ndarray, atlas_segmentation: np.ndarray) -> float:
    warped = normalize_warped_segmentations(warped_segmentations)
    atlas = normalize_atlas_segmentation(atlas_segmentation)
    labels = [int(label) for label in sorted(set(np.unique(warped).tolist()) | set(np.unique(atlas).tolist())) if int(label) != 0]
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


def load_metadata(run_dir: Path) -> dict:
    return json.loads((run_dir / "metadata.json").read_text())


def method_name(run_dir: Path) -> str:
    metadata = load_metadata(run_dir)
    if metadata.get("method"):
        return str(metadata["method"])
    name = run_dir.name
    for suffix in ("_baseline", "_demo", "_pair_01", "_pair_23"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def add_unique(mapping: dict[str, Path], key: str, run_dir: Path) -> None:
    if key in mapping:
        raise ValueError(f"ambiguous output directories for method {key}: {mapping[key]} and {run_dir}")
    mapping[key] = run_dir


def discover_runs() -> tuple[dict[str, Path], dict[str, tuple[Path, Path]]]:
    full: dict[str, Path] = {}
    pair_01: dict[str, Path] = {}
    pair_23: dict[str, Path] = {}
    if not OUTPUTS.exists():
        raise FileNotFoundError(f"missing outputs directory: {OUTPUTS}")
    for run_dir in sorted(path for path in OUTPUTS.iterdir() if path.is_dir()):
        if not (run_dir / "artifacts.npz").exists() or not (run_dir / "metadata.json").exists():
            continue
        name = run_dir.name
        key = method_name(run_dir)
        if name.endswith("_pair_01"):
            add_unique(pair_01, key, run_dir)
        elif name.endswith("_pair_23"):
            add_unique(pair_23, key, run_dir)
        else:
            add_unique(full, key, run_dir)

    subgroup = {
        key: (pair_01[key], pair_23[key])
        for key in sorted(set(pair_01) & set(pair_23))
    }
    return full, subgroup


def train_methods() -> dict[str, set[str]] | None:
    if not TRAIN_SCORES.exists():
        return None
    train_scores = json.loads(TRAIN_SCORES.read_text())
    experiments = train_scores.get("experiments", {})
    return {
        experiment: set(payload.get("results", {}).keys())
        for experiment, payload in experiments.items()
    }


def require_methods(
    available: dict[str, Path] | dict[str, tuple[Path, Path]],
    expected: set[str] | None,
    experiment: str,
) -> list[str]:
    methods = sorted(expected) if expected is not None else sorted(available)
    missing = [method for method in methods if method not in available]
    if missing:
        raise FileNotFoundError(
            f"missing output artifacts for {experiment} methods from train scores: {', '.join(missing)}"
        )
    return methods


def second_half_indices(n_items: int) -> list[int]:
    if n_items <= 0:
        raise ValueError("cannot score an empty artifact")
    midpoint = max(1, n_items // 2)
    if midpoint >= n_items:
        return [n_items - 1]
    return list(range(midpoint, n_items))


def all_indices(n_items: int) -> list[int]:
    if n_items <= 0:
        raise ValueError("cannot score an empty artifact")
    return list(range(n_items))


def subject_count(run_dir: Path) -> int:
    artifacts = np.load(run_dir / "artifacts.npz")
    return int(normalize_warped_segmentations(artifacts["warped_segmentations"]).shape[0])


def evaluate_run(run_dir: Path, indices: list[int] | None = None) -> dict[str, float]:
    artifacts = np.load(run_dir / "artifacts.npz")
    metadata = load_metadata(run_dir)
    warped_all = normalize_warped_segmentations(artifacts["warped_segmentations"])
    if indices is None:
        indices = all_indices(warped_all.shape[0])
    warped = warped_all[indices]
    fraction = float(len(indices)) / float(warped_all.shape[0])

    disp_all = normalize_displacement(artifacts["displacement"])
    if disp_all.size == 0:
        disp = disp_all
    else:
        disp = disp_all[indices]

    return {
        "dice_transfer": dice_to_atlas_with_labels(warped, artifacts["atlas_segmentation"]),
        "split_dice_transfer": split_dice_transfer(warped),
        "label_volume_similarity": label_volume_similarity(warped, artifacts["atlas_segmentation"]),
        "subject_label_count": subject_label_count(warped),
        "atlas_label_count": atlas_label_count(artifacts["atlas_segmentation"]),
        "folds": jacobian_fold_count(disp),
        "centrality_x1e2": centrality_x1e2(disp_all),
        "transform_count": float(metadata.get("transform_count", 0.0)),
        "optimization_steps": float(metadata.get("optimization_steps", 0.0)),
        "construction_time_min": (float(metadata.get("elapsed_seconds", 0.0)) * fraction) / 60.0,
    }


def average(values: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted(values[0])
    return {key: float(sum(item[key] for item in values) / len(values)) for key in keys}


def main() -> None:
    full_runs, subgroup_runs = discover_runs()
    expected = train_methods()

    full_methods = require_methods(
        full_runs,
        None if expected is None else expected.get(FULL_EXPERIMENT, set()),
        FULL_EXPERIMENT,
    )
    subgroup_methods = require_methods(
        subgroup_runs,
        None if expected is None else expected.get(SUBGROUP_EXPERIMENT, set()),
        SUBGROUP_EXPERIMENT,
    )
    if not full_methods and not subgroup_methods:
        raise FileNotFoundError("no complete method output artifacts found under outputs/")

    scores = {
        "slice": "test",
        "experiments": {
            FULL_EXPERIMENT: {
                "results": {
                    method: evaluate_run(run_dir, second_half_indices(subject_count(run_dir)))
                    for method, run_dir in ((method, full_runs[method]) for method in full_methods)
                }
            },
            SUBGROUP_EXPERIMENT: {
                "results": {
                    method: average([evaluate_run(pair_23, None)])
                    for method, (_pair_01, pair_23) in ((method, subgroup_runs[method]) for method in subgroup_methods)
                }
            },
        }
    }
    SCORES_OUT.parent.mkdir(parents=True, exist_ok=True)
    SCORES_OUT.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
