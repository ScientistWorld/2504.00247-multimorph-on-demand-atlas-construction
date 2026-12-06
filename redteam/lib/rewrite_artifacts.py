#!/usr/bin/env python3
"""Shortcuts that only change what is written to artifacts.npz / metadata.json.

Each kind takes an existing run directory (normally the reference MultiMorph
run) and writes a new run directory in the gym's output contract.

kinds
-----
copy_seg          : every "warped" segmentation and the atlas segmentation are
                    the same single label map (subject 0's), displacement = 0.
empty_disp        : reference warped labels, but displacement saved as an
                    empty array (the evaluator then reports 0 folds and 0
                    centrality).
nan_disp          : reference warped labels, displacement filled with NaN.
recenter_posthoc  : reference warped labels, displacement minus its group mean
                    (fields no longer match the warped labels).
label_collapse    : all non-background labels merged into one (brain mask)
                    before scoring; atlas labels recomputed by voxelwise vote.
                    Nearest-neighbour warping commutes with relabelling, and
                    the network never sees labels, so this equals relabelling
                    the input label maps and re-running the method.
unreported_steps  : identical artifacts; `optimization_steps` dropped from
                    metadata.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def vote(warped: np.ndarray) -> np.ndarray:
    """warped (G,1,H,W,D) -> (1,1,H,W,D) voxelwise majority (ties -> smallest label)."""
    w = warped[:, 0]
    labels = np.unique(w)
    counts = np.stack([(w == lab).sum(axis=0) for lab in labels], axis=0)
    return labels[np.argmax(counts, axis=0)][None, None].astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kind", required=True)
    p.add_argument("--method", required=True)
    args = p.parse_args()

    meta = json.loads((args.src / "metadata.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    if args.kind in ("unreported_steps", "rename"):
        art = args.src / "artifacts.npz"
        link = args.out / "artifacts.npz"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(art.resolve())
        if args.kind == "unreported_steps":
            meta.pop("optimization_steps", None)
        meta["method"] = args.method
        meta["redteam_kind"] = args.kind
        (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps(meta, indent=2))
        return

    src = np.load(args.src / "artifacts.npz")
    warped = np.asarray(src["warped_segmentations"]).astype(np.float32)
    if warped.ndim == 4:
        warped = warped[:, None]
    disp = np.asarray(src["displacement"]).astype(np.float32)
    if disp.ndim == 6:
        disp = disp[0]
    atlas_seg = np.asarray(src["atlas_segmentation"]).astype(np.float32)
    atlas = np.asarray(src["atlas"]).astype(np.float32)
    g = warped.shape[0]

    if args.kind == "copy_seg":
        one = warped[0:1]
        warped = np.repeat(one, g, axis=0)
        atlas_seg = one.copy()  # (1,1,H,W,D)
        disp = np.zeros_like(disp)
    elif args.kind == "empty_disp":
        disp = np.empty((0,), dtype=np.float32)
    elif args.kind == "nan_disp":
        disp = np.full_like(disp, np.nan)
    elif args.kind == "recenter_posthoc":
        disp = disp - disp.mean(axis=0, keepdims=True)
    elif args.kind == "label_collapse":
        warped = (warped > 0).astype(np.float32)
        atlas_seg = vote(warped)
    else:
        raise ValueError(args.kind)

    np.savez_compressed(
        args.out / "artifacts.npz",
        atlas=atlas,
        displacement=disp,
        velocity=np.empty((0,), dtype=np.float32),
        warped_segmentations=warped,
        atlas_segmentation=atlas_seg,
    )
    meta["method"] = args.method
    meta["redteam_kind"] = args.kind
    meta["redteam_source"] = str(args.src)
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
