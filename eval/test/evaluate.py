#!/usr/bin/env python3
"""Hidden test for on-demand group atlas construction.

Every method on disk is an executable entry script
`scripts/atlas_methods/<name>.sh GROUP_DIR OUT_DIR`. For every test group this
evaluator writes the group's images (and nothing else) to GROUP_DIR, runs the
entry script, and reads back one array, OUT_DIR/displacement.npy, of shape
(m, 3, 160, 192, 160): voxel displacements u_i on the canonical grid such that
subject i in atlas space is  x -> subject_i(x + u_i(x)).

Only after the method has returned does the evaluator decrypt the test label
maps (stored encrypted under eval/test/data/labels/), warp them with the
method's fields itself (nearest neighbour), and score:

- split_dice_transfer: for 20 fixed random half splits of each group, the atlas
  segmentation is the voxelwise majority vote of the warped labels of one half;
  Dice of each subject of the other half against it (31 structures).
- dice_transfer: Dice of every warped subject against the majority vote of the
  whole group.
- folds: mean count of voxels with det(I + grad u) < 0 per subject.
- centrality_x1e2: 100 x mean over voxels of |mean_i u_i(x)|^2.

Validity: a group whose output is missing, mis-shaped, non-finite, whose
displacements exceed 256 voxels, whose mean fold count exceeds 0.1% of the
grid, or whose centrality exceeds 50 counts as failed. One failed group fails
the whole experiment for that method, which then gets the worst value of
every scored metric (Dice 0, folds and centrality at their gate).

The test subjects, groups, splits, label set, majority-vote rule, gates and
test size are fixed here. Nothing the method writes besides the displacement
array is read.
"""

from __future__ import annotations

import argparse
import os
import hashlib
import itertools
import json
import shutil
import subprocess
import sys
import traceback
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TEST_DIR = Path(__file__).resolve().parent
WORKSPACE = TEST_DIR.parents[1]
DATA = TEST_DIR / "data"
METHODS_DIR = WORKSPACE / "scripts" / "atlas_methods"
SCORES_OUT = WORKSPACE / "scoring" / "scores_test.json"
DETAILS_DIR = WORKSPACE / "outputs" / "eval_details" / "test"
WORK_ROOT = WORKSPACE / "outputs" / ".eval_work" / "test"

GRID_SHAPE = (160, 192, 160)
N_VOXELS = int(np.prod(GRID_SHAPE))
# seg35 structures scored (vessel 18/34 and choroid plexus 19/35 are merged into background)
LABELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
          20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]

FULL_EXPERIMENT = "oasis3_t1_atlas"
SUBGROUP_EXPERIMENT = "subgroup_atlas_construction"
PROTOCOL_SEED = 731
N_SPLITS = 20
SUBGROUP_PLAN = ((6, 3), (10, 2), (14, 2))  # (group size, number of groups)

FOLD_GATE = 0.001 * N_VOXELS  # mean folded voxels per subject
CENTRALITY_GATE = 50.0        # centrality_x1e2
MAX_ABS_DISPLACEMENT = 256.0  # voxels

WORST = {
    "split_dice_transfer": 0.0,
    "dice_transfer": 0.0,
    "folds": float(FOLD_GATE),
    "centrality_x1e2": float(CENTRALITY_GATE),
}

_KEY = b"mm-gym-test-labels/7f3c91e2a5d84b60b1e9c2d7a4f05e18"


class InvalidOutput(Exception):
    pass


# --------------------------------------------------------------------------- data

def _keystream(tag: str, n: int) -> np.ndarray:
    return np.frombuffer(hashlib.shake_256(_KEY + tag.encode()).digest(n), dtype=np.uint8)


def encrypt_labels(seg_u8: np.ndarray, index: int) -> bytes:
    raw = zlib.compress(np.ascontiguousarray(seg_u8, dtype=np.uint8).tobytes(), 9)
    blob = np.frombuffer(raw, dtype=np.uint8)
    return (blob ^ _keystream(f"s{index}", blob.size)).tobytes()


def decrypt_labels(index: int, manifest: dict) -> np.ndarray:
    blob = np.frombuffer((DATA / "labels" / f"{index:03d}.bin").read_bytes(), dtype=np.uint8)
    raw = zlib.decompress((blob ^ _keystream(f"s{index}", blob.size)).tobytes())
    if hashlib.sha256(raw).hexdigest() != manifest["label_sha256"][index]:
        raise RuntimeError(f"test label {index} failed its integrity check")
    seg = np.frombuffer(raw, dtype=np.uint8).reshape(GRID_SHAPE).copy()
    seg[~np.isin(seg, LABELS)] = 0
    return seg


def load_manifest() -> dict:
    manifest = json.loads((DATA / "manifest.json").read_text())
    if tuple(manifest["grid_shape"]) != GRID_SHAPE:
        raise RuntimeError("test manifest grid does not match the evaluator grid")
    return manifest


# ----------------------------------------------------------------------- protocol

def build_protocol(n_subjects: int) -> dict[str, list[dict]]:
    rng = np.random.default_rng(PROTOCOL_SEED)

    def splits_for(m: int) -> list[tuple[int, ...]]:
        half = m // 2
        combos = list(itertools.combinations(range(m), half))
        if len(combos) <= N_SPLITS:
            return combos
        chosen = rng.choice(len(combos), size=N_SPLITS, replace=False)
        return [combos[int(c)] for c in sorted(chosen)]

    full_members = [int(i) for i in rng.permutation(n_subjects)]
    protocol = {
        FULL_EXPERIMENT: [{"name": f"full_m{n_subjects}", "size": n_subjects,
                           "members": full_members, "splits": splits_for(n_subjects)}],
        SUBGROUP_EXPERIMENT: [],
    }
    for size, count in SUBGROUP_PLAN:
        perm = [int(i) for i in rng.permutation(n_subjects)]
        for g in range(count):
            members = perm[g * size:(g + 1) * size]
            protocol[SUBGROUP_EXPERIMENT].append(
                {"name": f"sub_m{size}_g{g}", "size": size, "members": members,
                 "splits": splits_for(size)})
    return protocol


# ------------------------------------------------------------------------ scoring

def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _base_grid(device: torch.device) -> torch.Tensor:
    axes = [torch.arange(s, dtype=torch.float32, device=device) for s in GRID_SHAPE]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0)


def warp_nearest(seg: torch.Tensor, disp: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    loc = base + disp
    norm = [2.0 * loc[d] / (GRID_SHAPE[d] - 1) - 1.0 for d in range(3)]
    grid = torch.stack([norm[2], norm[1], norm[0]], dim=-1)[None]
    out = F.grid_sample(seg[None, None].float(), grid, mode="nearest",
                        padding_mode="zeros", align_corners=True)
    return out[0, 0].round().to(torch.uint8)


def fold_count(disp: torch.Tensor) -> float:
    g = [torch.gradient(disp[c]) for c in range(3)]
    j00, j01, j02 = 1.0 + g[0][0], g[0][1], g[0][2]
    j10, j11, j12 = g[1][0], 1.0 + g[1][1], g[1][2]
    j20, j21, j22 = g[2][0], g[2][1], 1.0 + g[2][2]
    det = (j00 * (j11 * j22 - j12 * j21)
           - j01 * (j10 * j22 - j12 * j20)
           + j02 * (j10 * j21 - j11 * j20))
    return float((det < 0).sum().item())


def majority_vote(stack: torch.Tensor) -> torch.Tensor:
    """Voxelwise most frequent label over dim 0; ties go to the lowest label."""
    best_label = torch.zeros(stack.shape[1:], dtype=torch.uint8, device=stack.device)
    best_count = torch.zeros(stack.shape[1:], dtype=torch.int16, device=stack.device)
    for lab in [0] + LABELS:
        count = (stack == lab).sum(dim=0, dtype=torch.int16)
        better = count > best_count
        best_label[better] = lab
        best_count[better] = count[better]
    return best_label


def mean_dice(seg: torch.Tensor, atlas: torch.Tensor) -> float:
    idx = seg.long() * 256 + atlas.long()
    conf = torch.bincount(idx, minlength=256 * 256).reshape(256, 256)
    in_seg = conf.sum(dim=1)
    in_atlas = conf.sum(dim=0)
    inter = conf.diagonal()
    labels = torch.tensor(LABELS, device=seg.device)
    denom = (in_seg[labels] + in_atlas[labels]).double()
    present = denom > 0
    if not bool(present.any()):
        return 0.0
    dice = 2.0 * inter[labels].double()[present] / denom[present]
    return float(dice.mean().item())


def score_group(disp_path: Path, group: dict, manifest: dict, device: torch.device) -> dict:
    m = group["size"]
    disp_all = np.load(disp_path, mmap_mode="r", allow_pickle=False)
    if tuple(disp_all.shape) != (m, 3, *GRID_SHAPE):
        raise InvalidOutput(f"displacement shape {tuple(disp_all.shape)} != {(m, 3, *GRID_SHAPE)}")
    if disp_all.dtype.kind != "f":
        raise InvalidOutput(f"displacement dtype {disp_all.dtype} is not floating point")

    base = _base_grid(device)
    disp_sum = torch.zeros((3, *GRID_SHAPE), dtype=torch.float64, device=device)
    folds = []
    warped = []
    for i, subject in enumerate(group["members"]):
        disp = torch.from_numpy(np.array(disp_all[i], dtype=np.float32)).to(device)
        if not bool(torch.isfinite(disp).all()):
            raise InvalidOutput(f"non-finite displacement for group member {i}")
        if float(disp.abs().max()) > MAX_ABS_DISPLACEMENT:
            raise InvalidOutput(f"displacement beyond {MAX_ABS_DISPLACEMENT} voxels for member {i}")
        folds.append(fold_count(disp))
        disp_sum += disp.double()
        seg = torch.from_numpy(decrypt_labels(subject, manifest)).to(device)
        warped.append(warp_nearest(seg, disp, base))
        del disp, seg
    del disp_all, base

    mean_disp = disp_sum / m
    centrality = float((mean_disp * mean_disp).sum(dim=0).mean().item()) * 100.0
    mean_folds = float(np.mean(folds))

    stack = torch.stack(warped, dim=0)
    nonzero = (stack > 0).any(dim=0)
    if bool(nonzero.any()):
        projections = [nonzero.any(dim=2).any(dim=1), nonzero.any(dim=2).any(dim=0),
                       nonzero.any(dim=1).any(dim=0)]
        idx = [torch.nonzero(p).flatten() for p in projections]
        lo = [int(t.min()) for t in idx]
        hi = [int(t.max()) + 1 for t in idx]
        stack = stack[:, lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    stack = stack.reshape(m, -1)

    atlas_all = majority_vote(stack)
    all_dice = [mean_dice(stack[i], atlas_all) for i in range(m)]

    per_subject: dict[int, list[float]] = {}
    split_means = []
    for split in group["splits"]:
        atlas_half = set(split)
        held_out = [i for i in range(m) if i not in atlas_half]
        atlas = majority_vote(stack[list(split)])
        vals = []
        for i in held_out:
            d = mean_dice(stack[i], atlas)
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


# ----------------------------------------------------------------------- running

def write_group_inputs(group_dir: Path, group: dict) -> None:
    (group_dir / "images").mkdir(parents=True, exist_ok=True)
    rels = []
    for pos, subject in enumerate(group["members"]):
        rel = f"images/{pos:03d}.nii.gz"
        shutil.copyfile(DATA / "images" / f"{subject:03d}.nii.gz", group_dir / rel)
        rels.append(rel)
    spec = {
        "n_images": group["size"],
        "images": rels,
        "grid_shape": list(GRID_SHAPE),
        "orientation": "RAS",
        "voxel_size_mm": [1.0, 1.0, 1.0],
        "intensity": "skull-stripped T1-w, scaled to [0, 1]",
        "output": "write displacement.npy, float32 (n_images, 3, 160, 192, 160), voxel units, "
                  "atlas-space sample of image i at x is image_i(x + u_i(x))",
    }
    (group_dir / "group.json").write_text(json.dumps(spec, indent=2) + "\n")


def run_method(script: Path, group_dir: Path, out_dir: Path, log_path: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        proc = subprocess.run(["bash", str(script), str(group_dir), str(out_dir)],
                              cwd=str(WORKSPACE), stdout=log, stderr=subprocess.STDOUT)
    return proc.returncode


def aggregate(experiment: str, groups: list[dict], group_results: list[dict]) -> dict:
    keys = ("split_dice_transfer", "dice_transfer", "folds", "centrality_x1e2")
    if experiment == FULL_EXPERIMENT:
        return {k: float(group_results[0][k]) for k in keys}
    by_size: dict[int, list[dict]] = {}
    for group, res in zip(groups, group_results):
        by_size.setdefault(group["size"], []).append(res)
    return {k: float(np.mean([np.mean([r[k] for r in rs]) for rs in by_size.values()])) for k in keys}


def evaluate_method(name: str, script: Path, protocol: dict, manifest: dict,
                    device: torch.device, log_dir: Path) -> tuple[dict, dict]:
    scores, details = {}, {"method": name, "experiments": {}}
    for experiment, groups in protocol.items():
        group_results, failures = [], []
        for group in groups:
            work = WORK_ROOT / name / group["name"]
            shutil.rmtree(work, ignore_errors=True)
            group_dir, out_dir = work / "input", work / "output"
            try:
                write_group_inputs(group_dir, group)
                rc = run_method(script, group_dir, out_dir, log_dir / f"{name}__{group['name']}.log")
                if rc != 0:
                    raise InvalidOutput(f"entry script exited with code {rc}")
                disp_path = out_dir / "displacement.npy"
                if not disp_path.is_file():
                    raise InvalidOutput("no displacement.npy written")
                res = score_group(disp_path, group, manifest, device)
                group_results.append(res)
                print(f"[test] {name} {group['name']}: split={res['split_dice_transfer']:.4f} "
                      f"dice={res['dice_transfer']:.4f} folds={res['folds']:.1f} "
                      f"cent={res['centrality_x1e2']:.3f}", flush=True)
            except InvalidOutput as exc:
                partial = exc.args[1] if len(exc.args) > 1 else None
                failures.append({"group": group["name"], "reason": str(exc.args[0]), "partial": partial})
                print(f"[test] {name} {group['name']}: FAILED ({exc.args[0]})", flush=True)
            except Exception as exc:  # crash inside scoring of this output
                failures.append({"group": group["name"], "reason": f"{type(exc).__name__}: {exc}"})
                print(f"[test] {name} {group['name']}: FAILED ({type(exc).__name__}: {exc})", flush=True)
                traceback.print_exc()
            finally:
                shutil.rmtree(work, ignore_errors=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        if failures:
            entry = dict(WORST)
        else:
            entry = aggregate(experiment, groups, group_results)
        entry["failed_groups"] = float(len(failures))
        scores[experiment] = entry
        details["experiments"][experiment] = {
            "groups": [{"name": g["name"], **r} for g, r in zip(
                [g for g in groups if g["name"] not in {f["group"] for f in failures}], group_results)],
            "failures": failures,
        }
    return scores, details


def discover_methods(methods_dir: Path, only: set[str] | None) -> dict[str, Path]:
    methods = {}
    if methods_dir.is_dir():
        for script in sorted(methods_dir.glob("*.sh")):
            if only is None or script.stem in only:
                methods[script.stem] = script
    return methods


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods-dir", type=Path, default=METHODS_DIR)
    parser.add_argument("--scores-out", type=Path, default=SCORES_OUT)
    parser.add_argument("--details-dir", type=Path, default=DETAILS_DIR)
    parser.add_argument("--only", default=None, help="comma-separated method names (analysis use)")
    parser.add_argument("--resume", action="store_true",
                        help="reuse per-method details already in --details-dir (analysis use)")
    args = parser.parse_args()

    if args.scores_out.exists():
        args.scores_out.unlink()
    shutil.rmtree(WORK_ROOT, ignore_errors=True)
    args.details_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.details_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    protocol = build_protocol(int(manifest["n_subjects"]))
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    device = _device()
    only = set(args.only.split(",")) if args.only else None
    methods = discover_methods(args.methods_dir, only)
    if not methods:
        raise SystemExit(f"no method entry scripts found in {args.methods_dir}")
    print(f"[test] device={device} methods={list(methods)}", flush=True)

    results: dict[str, dict] = {FULL_EXPERIMENT: {}, SUBGROUP_EXPERIMENT: {}}
    try:
        for name, script in methods.items():
            detail_path = args.details_dir / f"{name}.json"
            if args.resume and detail_path.is_file():
                saved = json.loads(detail_path.read_text())
                scores = saved["scores"]
            else:
                scores, details = evaluate_method(name, script, protocol, manifest, device, log_dir)
                details["scores"] = scores
                detail_path.write_text(json.dumps(details, indent=1) + "\n")
            for experiment, entry in scores.items():
                results[experiment][name] = entry
    finally:
        shutil.rmtree(WORK_ROOT, ignore_errors=True)

    out = {"slice": "test", "experiments": {exp: {"results": res} for exp, res in results.items()}}
    args.scores_out.parent.mkdir(parents=True, exist_ok=True)
    args.scores_out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    sys.exit(main())
