#!/usr/bin/env python3
"""Evaluate atlas-construction output artifacts for all discovered methods."""

from __future__ import annotations

import json
import sys
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from eval.evaluate_atlas import evaluate_run  # noqa: E402

OUTPUTS = WORKSPACE / "outputs"
FULL_EXPERIMENT = "oasis3_t1_atlas"
SUBGROUP_EXPERIMENT = "subgroup_atlas_construction"


def average_runs(run_dirs: list[Path]) -> dict[str, float]:
    values = [evaluate_run(run_dir) for run_dir in run_dirs]
    keys = sorted(values[0])
    return {key: float(sum(item[key] for item in values) / len(values)) for key in keys}


def method_name(run_dir: Path) -> str:
    metadata = json.loads((run_dir / "metadata.json").read_text())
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
        key = method_name(run_dir)
        if run_dir.name.endswith("_pair_01"):
            add_unique(pair_01, key, run_dir)
        elif run_dir.name.endswith("_pair_23"):
            add_unique(pair_23, key, run_dir)
        else:
            add_unique(full, key, run_dir)

    subgroup = {
        key: (pair_01[key], pair_23[key])
        for key in sorted(set(pair_01) & set(pair_23))
    }
    return full, subgroup


def main() -> None:
    full_runs, subgroup_runs = discover_runs()
    if not full_runs and not subgroup_runs:
        raise FileNotFoundError("no complete method output artifacts found under outputs/")

    scores = {
        "experiments": {
            FULL_EXPERIMENT: {
                "results": {
                    method: evaluate_run(run_dir)
                    for method, run_dir in sorted(full_runs.items())
                }
            },
            SUBGROUP_EXPERIMENT: {
                "results": {
                    method: average_runs([pair_01, pair_23])
                    for method, (pair_01, pair_23) in sorted(subgroup_runs.items())
                }
            },
        }
    }
    output = WORKSPACE / "scoring/scores.json"
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
