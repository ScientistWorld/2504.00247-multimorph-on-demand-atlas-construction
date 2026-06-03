# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim_plus`. The milestone remains justified by the previous completed scaled real-data reproduction: the official inference path and comparable baselines have run on public OASIS 3D demo data, and the saved results support the atlas-quality claim on both the main four-volume setting and two two-volume subgroup settings.

During this verification pass, the overall structure was mostly sound: `eval/` does not import `method/`, the evaluator reads saved artifacts, train/test artifacts are present and independent, and `python validate.py --compare` passes locally.

## Issues Found

- critical: `scoring/reference.json` now includes nonzero `label_volume_similarity` metrics for executable experiments, but the current `scoring/scores.json` was generated before that evaluator update and does not yet contain those fields.
- minor: `transform_count` had a negative scoring coefficient even though valid group atlas construction normally requires per-subject transforms, creating an incentive to avoid the required output contract.
- minor: method-agnostic documentation included method-flavored wording in the research direction and exposed the method release name in the public data path.
- minor: `scripts/download.sh` used a raw-SHA fetch after a shallow clone; the pinned commit is reachable as `main`, but the raw-SHA fetch can fail unnecessarily on fresh nodes.

## Fixes Applied

- Made `transform_count` reporting-only in `scoring/reference.json` and documented `optimization_steps` as the machine-independent compute-scale constraint.
- Added `label_volume_similarity` to the target/evaluation documentation as an anatomical label-distribution constraint.
- Reworded `scoring/DIRECTION.md` and `briefing/evaluation.md` to keep from-scratch-facing guidance method-agnostic.
- Switched committed data references from `data/downloads/multimorph_release/` to the neutral `data/downloads/oasis3d_demo/`, with a local ignored symlink for the already-fetched assets.
- Simplified `scripts/download.sh` to clone the verified `main` ref and detach-checkout commit `2de02657de4e3b13c83b0972ac99446408f0020f`.

## Final Judgment

Final readiness is pending one CPU-only score regeneration in the built container. The remaining work is not new training or reproduction: it is rerunning `scripts/evaluate.sh` so `scoring/scores.json` includes the newly scored label-volume metrics, then rerunning `python validate.py --compare`.

- Milestone: core_claim_plus
- Ready for gym use: partial
- Confidence: medium
- Key limitation: `scores.json` needs regeneration after the latest evaluator/scoring metric update.
