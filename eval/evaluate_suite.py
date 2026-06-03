#!/usr/bin/env python3
"""Evaluate the executable MultiMorph reproduction suite."""

from __future__ import annotations

import json
from pathlib import Path

from evaluate_atlas import evaluate_run


WORKSPACE = Path(__file__).resolve().parents[1]


def average_runs(run_dirs: list[Path]) -> dict[str, float]:
    values = [evaluate_run(run_dir) for run_dir in run_dirs]
    keys = sorted(values[0])
    return {key: float(sum(item[key] for item in values) / len(values)) for key in keys}


def main() -> None:
    scores = {
        "experiments": {
            "oasis3_t1_atlas": {
                "results": {
                    "identity_mean": evaluate_run(WORKSPACE / "outputs/identity_baseline"),
                    "iterative_atlas": evaluate_run(WORKSPACE / "outputs/iterative_baseline"),
                    "multimorph": evaluate_run(WORKSPACE / "outputs/multimorph_demo"),
                }
            },
            "subgroup_atlas_construction": {
                "results": {
                    "identity_mean": average_runs(
                        [
                            WORKSPACE / "outputs/identity_pair_01",
                            WORKSPACE / "outputs/identity_pair_23",
                        ]
                    ),
                    "iterative_atlas": average_runs(
                        [
                            WORKSPACE / "outputs/iterative_pair_01",
                            WORKSPACE / "outputs/iterative_pair_23",
                        ]
                    ),
                    "multimorph": average_runs(
                        [
                            WORKSPACE / "outputs/multimorph_pair_01",
                            WORKSPACE / "outputs/multimorph_pair_23",
                        ]
                    ),
                }
            },
        }
    }
    output = WORKSPACE / "scoring/scores.json"
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
