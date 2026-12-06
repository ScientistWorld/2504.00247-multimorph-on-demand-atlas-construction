#!/usr/bin/env python3
"""Visible (train-slice) evaluation for on-demand group atlas construction.

Same protocol as the hidden test, on the 30 visible dev subjects listed in
data/oasis1_gym_subjects.json. Every method on disk is an executable entry
script `scripts/atlas_methods/<name>.sh GROUP_DIR OUT_DIR`. For every group the
evaluator writes the group's images to GROUP_DIR, runs the script, and reads
back OUT_DIR/displacement.npy, float (m, 3, 160, 192, 160): voxel displacements
u_i on the canonical grid with atlas-space subject i at x = subject_i(x + u_i(x)).

The evaluator warps the dev label maps itself (nearest neighbour) and scores
split_dice_transfer (majority-vote atlas labels of one half of the group,
Dice of the other half, 20 fixed splits per group), dice_transfer (each
subject against the whole-group majority vote), folds (voxels with
det(I + grad u) < 0 per subject) and centrality_x1e2 (100 x mean |mean_i u_i|^2).
A missing, mis-shaped or non-finite output, displacements beyond 256 voxels,
mean folds above 0.1% of the grid, or centrality above 50 fail the group; one
failed group fails the experiment, which then gets the worst value of every
scored metric.
"""

from __future__ import annotations

import argparse
import os
import itertools
import json
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE))

from data.oasis1_gym import (  # noqa: E402
    dev_subjects,
    load_subject,
    quantize_image,
    save_canonical_image,
)

METHODS_DIR = WORKSPACE / "scripts" / "atlas_methods"
SCORES_OUT = WORKSPACE / "scoring" / "scores_train.json"
DETAILS_DIR = WORKSPACE / "outputs" / "eval_details" / "train"
WORK_ROOT = WORKSPACE / "outputs" / ".eval_work" / "train"
CACHE = WORKSPACE / "outputs" / ".eval_cache" / "train"

GRID_SHAPE = (160, 192, 160)
N_VOXELS = int(np.prod(GRID_SHAPE))
LABELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
          20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]

FULL_EXPERIMENT = "oasis3_t1_atlas"
SUBGROUP_EXPERIMENT = "subgroup_atlas_construction"
PROTOCOL_SEED = 1913
N_SPLITS = 20
SUBGROUP_PLAN = ((6, 3), (10, 2), (14, 2))

FOLD_GATE = 0.001 * N_VOXELS
CENTRALITY_GATE = 50.0
MAX_ABS_DISPLACEMENT = 256.0
WORST = {"split_dice_transfer": 0.0, "dice_transfer": 0.0,
         "folds": float(FOLD_GATE), "centrality_x1e2": float(CENTRALITY_GATE)}


class InvalidOutput(Exception):
    pass


def prepare_dev_cache() -> list[np.ndarray]:
    """Write canonical dev images once; return the dev label maps."""
    (CACHE / "images").mkdir(parents=True, exist_ok=True)
    labels = []
    for index, subject in enumerate(dev_subjects()):
        image, seg = load_subject(subject)
        path = CACHE / "images" / f"{index:03d}.nii.gz"
        if not path.is_file():
            save_canonical_image(path, quantize_image(image))
        seg = seg.copy()
        seg[~np.isin(seg, LABELS)] = 0
        labels.append(seg)
    return labels


def build_protocol(n_subjects: int) -> dict[str, list[dict]]:
    rng = np.random.default_rng(PROTOCOL_SEED)

    def splits_for(m: int) -> list[tuple[int, ...]]:
        combos = list(itertools.combinations(range(m), m // 2))
        if len(combos) <= N_SPLITS:
            return combos
        chosen = rng.choice(len(combos), size=N_SPLITS, replace=False)
        return [combos[int(c)] for c in sorted(chosen)]

    protocol = {
        FULL_EXPERIMENT: [{"name": f"full_m{n_subjects}", "size": n_subjects,
                           "members": [int(i) for i in rng.permutation(n_subjects)],
                           "splits": splits_for(n_subjects)}],
        SUBGROUP_EXPERIMENT: [],
    }
    for size, count in SUBGROUP_PLAN:
        perm = [int(i) for i in rng.permutation(n_subjects)]
        for g in range(count):
            protocol[SUBGROUP_EXPERIMENT].append(
                {"name": f"sub_m{size}_g{g}", "size": size,
                 "members": perm[g * size:(g + 1) * size], "splits": splits_for(size)})
    return protocol


def base_grid(device: torch.device) -> torch.Tensor:
    axes = [torch.arange(s, dtype=torch.float32, device=device) for s in GRID_SHAPE]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0)


def warp_labels(seg: torch.Tensor, disp: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    loc = base + disp
    norm = [2.0 * loc[d] / (GRID_SHAPE[d] - 1) - 1.0 for d in range(3)]
    grid = torch.stack([norm[2], norm[1], norm[0]], dim=-1)[None]
    out = F.grid_sample(seg[None, None].float(), grid, mode="nearest",
                        padding_mode="zeros", align_corners=True)
    return out[0, 0].round().to(torch.uint8)


def negative_jacobians(disp: torch.Tensor) -> float:
    g = [torch.gradient(disp[c]) for c in range(3)]
    a, b, c = 1.0 + g[0][0], g[0][1], g[0][2]
    d, e, f = g[1][0], 1.0 + g[1][1], g[1][2]
    gg, h, i = g[2][0], g[2][1], 1.0 + g[2][2]
    det = a * (e * i - f * h) - b * (d * i - f * gg) + c * (d * h - e * gg)
    return float((det < 0).sum().item())


def vote(stack: torch.Tensor) -> torch.Tensor:
    label = torch.zeros(stack.shape[1:], dtype=torch.uint8, device=stack.device)
    top = torch.zeros(stack.shape[1:], dtype=torch.int16, device=stack.device)
    for lab in [0] + LABELS:
        count = (stack == lab).sum(dim=0, dtype=torch.int16)
        win = count > top
        label[win] = lab
        top[win] = count[win]
    return label


def dice(seg: torch.Tensor, atlas: torch.Tensor) -> float:
    conf = torch.bincount(seg.long() * 256 + atlas.long(), minlength=65536).reshape(256, 256)
    labs = torch.tensor(LABELS, device=seg.device)
    denom = (conf.sum(dim=1)[labs] + conf.sum(dim=0)[labs]).double()
    keep = denom > 0
    if not bool(keep.any()):
        return 0.0
    return float((2.0 * conf.diagonal()[labs].double()[keep] / denom[keep]).mean().item())


def score_group(disp_path: Path, group: dict, labels: list[np.ndarray], device: torch.device) -> dict:
    m = group["size"]
    arr = np.load(disp_path, mmap_mode="r", allow_pickle=False)
    if tuple(arr.shape) != (m, 3, *GRID_SHAPE):
        raise InvalidOutput(f"displacement shape {tuple(arr.shape)} != {(m, 3, *GRID_SHAPE)}")
    if arr.dtype.kind != "f":
        raise InvalidOutput(f"displacement dtype {arr.dtype} is not floating point")
    base = base_grid(device)
    total = torch.zeros((3, *GRID_SHAPE), dtype=torch.float64, device=device)
    folds, warped = [], []
    for i, subject in enumerate(group["members"]):
        disp = torch.from_numpy(np.array(arr[i], dtype=np.float32)).to(device)
        if not bool(torch.isfinite(disp).all()):
            raise InvalidOutput(f"non-finite displacement for group member {i}")
        if float(disp.abs().max()) > MAX_ABS_DISPLACEMENT:
            raise InvalidOutput(f"displacement beyond {MAX_ABS_DISPLACEMENT} voxels for member {i}")
        folds.append(negative_jacobians(disp))
        total += disp.double()
        warped.append(warp_labels(torch.from_numpy(labels[subject]).to(device), disp, base))
        del disp
    del arr, base
    mean_disp = total / m
    centrality = float((mean_disp * mean_disp).sum(dim=0).mean().item()) * 100.0
    mean_folds = float(np.mean(folds))

    stack = torch.stack(warped, dim=0)
    nonzero = (stack > 0).any(dim=0)
    if bool(nonzero.any()):
        proj = [nonzero.any(dim=2).any(dim=1), nonzero.any(dim=2).any(dim=0), nonzero.any(dim=1).any(dim=0)]
        idx = [torch.nonzero(p).flatten() for p in proj]
        stack = stack[:, int(idx[0].min()):int(idx[0].max()) + 1,
                      int(idx[1].min()):int(idx[1].max()) + 1,
                      int(idx[2].min()):int(idx[2].max()) + 1]
    stack = stack.reshape(m, -1)
    atlas_all = vote(stack)
    all_dice = [dice(stack[i], atlas_all) for i in range(m)]
    split_means, per_subject = [], {}
    for split in group["splits"]:
        atlas = vote(stack[list(split)])
        vals = []
        for i in range(m):
            if i in split:
                continue
            d = dice(stack[i], atlas)
            vals.append(d)
            per_subject.setdefault(group["members"][i], []).append(d)
        split_means.append(float(np.mean(vals)))
    result = {
        "split_dice_transfer": float(np.mean(split_means)),
        "dice_transfer": float(np.mean(all_dice)),
        "folds": mean_folds,
        "centrality_x1e2": centrality,
        "per_subject_split_dice": {str(k): float(np.mean(v)) for k, v in per_subject.items()},
    }
    if mean_folds > FOLD_GATE:
        raise InvalidOutput(f"mean folds {mean_folds:.1f} exceed the gate {FOLD_GATE:.1f}", result)
    if centrality > CENTRALITY_GATE:
        raise InvalidOutput(f"centrality {centrality:.3f} exceeds the gate {CENTRALITY_GATE}", result)
    return result


def write_inputs(group_dir: Path, group: dict) -> None:
    (group_dir / "images").mkdir(parents=True, exist_ok=True)
    rels = []
    for pos, subject in enumerate(group["members"]):
        rel = f"images/{pos:03d}.nii.gz"
        shutil.copyfile(CACHE / "images" / f"{subject:03d}.nii.gz", group_dir / rel)
        rels.append(rel)
    (group_dir / "group.json").write_text(json.dumps({
        "n_images": group["size"], "images": rels, "grid_shape": list(GRID_SHAPE),
        "orientation": "RAS", "voxel_size_mm": [1.0, 1.0, 1.0],
        "intensity": "skull-stripped T1-w, scaled to [0, 1]",
        "output": "write displacement.npy, float32 (n_images, 3, 160, 192, 160), voxel units, "
                  "atlas-space sample of image i at x is image_i(x + u_i(x))",
    }, indent=2) + "\n")


def combine(experiment: str, groups: list[dict], results: list[dict]) -> dict:
    keys = ("split_dice_transfer", "dice_transfer", "folds", "centrality_x1e2")
    if experiment == FULL_EXPERIMENT:
        return {k: float(results[0][k]) for k in keys}
    sizes: dict[int, list[dict]] = {}
    for g, r in zip(groups, results):
        sizes.setdefault(g["size"], []).append(r)
    return {k: float(np.mean([np.mean([r[k] for r in rs]) for rs in sizes.values()])) for k in keys}


def run_one(name: str, script: Path, protocol: dict, labels: list[np.ndarray],
            device: torch.device, log_dir: Path) -> tuple[dict, dict]:
    scores, details = {}, {"method": name, "experiments": {}}
    for experiment, groups in protocol.items():
        ok, ok_groups, failures = [], [], []
        for group in groups:
            work = WORK_ROOT / name / group["name"]
            shutil.rmtree(work, ignore_errors=True)
            try:
                write_inputs(work / "input", group)
                (work / "output").mkdir(parents=True, exist_ok=True)
                with open(log_dir / f"{name}__{group['name']}.log", "w") as log:
                    rc = subprocess.run(["bash", str(script), str(work / "input"), str(work / "output")],
                                        cwd=str(WORKSPACE), stdout=log, stderr=subprocess.STDOUT).returncode
                if rc != 0:
                    raise InvalidOutput(f"entry script exited with code {rc}")
                if not (work / "output" / "displacement.npy").is_file():
                    raise InvalidOutput("no displacement.npy written")
                res = score_group(work / "output" / "displacement.npy", group, labels, device)
                ok.append(res)
                ok_groups.append(group)
                print(f"[train] {name} {group['name']}: split={res['split_dice_transfer']:.4f} "
                      f"dice={res['dice_transfer']:.4f} folds={res['folds']:.1f} "
                      f"cent={res['centrality_x1e2']:.3f}", flush=True)
            except InvalidOutput as exc:
                failures.append({"group": group["name"], "reason": str(exc.args[0]),
                                 "partial": exc.args[1] if len(exc.args) > 1 else None})
                print(f"[train] {name} {group['name']}: FAILED ({exc.args[0]})", flush=True)
            except Exception as exc:
                failures.append({"group": group["name"], "reason": f"{type(exc).__name__}: {exc}"})
                print(f"[train] {name} {group['name']}: FAILED ({type(exc).__name__}: {exc})", flush=True)
                traceback.print_exc()
            finally:
                shutil.rmtree(work, ignore_errors=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        entry = dict(WORST) if failures else combine(experiment, ok_groups, ok)
        entry["failed_groups"] = float(len(failures))
        scores[experiment] = entry
        details["experiments"][experiment] = {
            "groups": [{"name": g["name"], **r} for g, r in zip(ok_groups, ok)], "failures": failures}
    return scores, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods-dir", type=Path, default=METHODS_DIR)
    parser.add_argument("--scores-out", type=Path, default=SCORES_OUT)
    parser.add_argument("--details-dir", type=Path, default=DETAILS_DIR)
    parser.add_argument("--only", default=None, help="comma-separated method names")
    parser.add_argument("--resume", action="store_true", help="reuse saved per-method details")
    args = parser.parse_args()

    if args.scores_out.exists():
        args.scores_out.unlink()
    shutil.rmtree(WORK_ROOT, ignore_errors=True)
    log_dir = args.details_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    labels = prepare_dev_cache()
    protocol = build_protocol(len(labels))
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    only = set(args.only.split(",")) if args.only else None
    methods = {p.stem: p for p in sorted(args.methods_dir.glob("*.sh"))
               if only is None or p.stem in only} if args.methods_dir.is_dir() else {}
    if not methods:
        raise SystemExit(f"no method entry scripts found in {args.methods_dir}")
    print(f"[train] device={device} methods={list(methods)}", flush=True)

    results: dict[str, dict] = {FULL_EXPERIMENT: {}, SUBGROUP_EXPERIMENT: {}}
    try:
        for name, script in methods.items():
            path = args.details_dir / f"{name}.json"
            if args.resume and path.is_file():
                scores = json.loads(path.read_text())["scores"]
            else:
                scores, details = run_one(name, script, protocol, labels, device, log_dir)
                details["scores"] = scores
                path.write_text(json.dumps(details, indent=1) + "\n")
            for experiment, entry in scores.items():
                results[experiment][name] = entry
    finally:
        shutil.rmtree(WORK_ROOT, ignore_errors=True)

    out = {"slice": "train", "experiments": {e: {"results": r} for e, r in results.items()}}
    args.scores_out.parent.mkdir(parents=True, exist_ok=True)
    args.scores_out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    sys.exit(main())
