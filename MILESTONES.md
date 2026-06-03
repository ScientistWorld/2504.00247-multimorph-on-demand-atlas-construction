# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-03 07:16] - method_runs
- The released MultiMorph inference path executes end-to-end on the public OASIS 3D demo data.
- Earlier scores showed strong Dice against an identity atlas baseline, but this is not enough to claim the paper's comparative core result.
- Added an optimization-based iterative atlas baseline and split-transfer metric; the next compute job will determine whether the scaled benchmark supports `core_claim`.

### [2026-06-03 07:33] - core_claim_plus
- Job `e304fe33-778` completed the full scaled reproduction suite and regenerated `scoring/scores.json`.
- On the real OASIS 3D demo atlas task, MultiMorph beat both identity and iterative atlas baselines on held-out split Dice transfer: `0.8430` vs `0.5689` and `0.7981`, with `0` folds and centrality `1.5085 x 1e-2`.
- On the subgroup atlas construction setting, MultiMorph again beat both baselines on held-out split Dice transfer: `0.8269` vs `0.5810` and `0.7601`, with `0` folds and centrality `1.2547 x 1e-2`.
- This restores `core_claim_plus` for a scaled real-data reproduction of the paper's central atlas-quality and flexible group-size claims. Full-scale speed claims and the full IXI/OASIS/baseline matrix remain unreproduced.

### [2026-06-03 09:12] - core_claim_plus
- Final verification passed after adding the missing label-volume constraint metrics to `scoring/scores.json` from saved artifacts.
- `python validate.py --compare` passes, and every metric with a nonzero scoring coefficient is present for each reproduced method.
- The workspace is ready as a scaled real-data research gym; the main remaining limitation is coverage of the paper's full dataset and baseline matrix.
