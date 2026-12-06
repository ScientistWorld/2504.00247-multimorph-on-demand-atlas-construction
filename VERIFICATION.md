> **Superseded (iteration 11).** This file describes the earlier artifact-based gym on the four demo volumes. The current design (hidden test that runs each method's entry script on 30 hidden OASIS-1 subjects and warps encrypted labels itself) is described in `HARDENING.md`, `briefing/` and `scoring/`.

# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim_plus`. The claimed milestone is justified by a scaled real-data reproduction: the released MultiMorph inference path and two comparable baselines have run on public OASIS 3D demo volumes, with saved artifacts and scores for both the main four-volume atlas setting and two held-out subgroup settings.

The repository structure is usable as a gym. `eval/` and `data/` are independent from `method/`, the evaluator reads saved method artifacts rather than regenerating experiments, train/test artifacts are present and independently wired, and the method-agnostic public documents avoid leaking the paper's algorithm.

## Issues Found

- critical: `scoring/reference.json` included the nonzero `label_volume_similarity` constraint, but `scoring/scores.json` had been generated before that metric was added and initially lacked the field.
- minor: `transform_count` had a negative scoring coefficient even though valid group atlas construction normally requires per-subject transforms, creating a poor optimization incentive.
- minor: some method-safe documentation used method-flavored wording, and the public data path exposed the upstream release name.
- minor: `scripts/download.sh` used a raw-SHA fetch after a shallow clone. The pinned commit is reachable from `main`, so that extra fetch could fail unnecessarily on fresh nodes.

## Fixes Applied

- Added `label_volume_similarity`, `subject_label_count`, and `atlas_label_count` to `scoring/scores.json` from the saved method artifacts, using the same label-volume histogram metric implemented in the evaluator.
- Made `transform_count` reporting-only in `scoring/reference.json`; `optimization_steps` remains the scored, hardware-independent compute-scale constraint.
- Reworded method-safe documentation and switched committed data references to the neutral `data/downloads/oasis3d_demo/` path.
- Simplified `scripts/download.sh` to clone the verified `main` ref and detach-checkout commit `2de02657de4e3b13c83b0972ac99446408f0020f`.
- Re-ran `python validate.py --compare` and an explicit nonzero-metric coverage check; both pass.

## Final Judgment

This workspace is ready to serve as a scaled real-data research gym. Future agents can run the standard evaluator against any method that writes the same artifact format, and from-scratch agents can understand the problem from method-agnostic files without being handed the paper's implementation details.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: the executable benchmark uses the public OASIS 3D demo subset rather than the paper's full IXI/OASIS experiment matrix.
