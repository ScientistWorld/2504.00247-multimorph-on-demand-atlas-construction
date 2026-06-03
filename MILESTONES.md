# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 07:04] - core_claim
- Ran the released MultiMorph GroupNet3D inference path end-to-end on real OASIS 3D MRI demo data.
- Evaluated against a no-registration identity mean baseline with method-agnostic scoring.
- Reproduced the core claim at scaled data size: MultiMorph Dice transfer `0.9065` versus baseline `0.7364`, with low folds and centrality matching the paper's reported OASIS-3 scale.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require expanding to larger IXI/OASIS cohorts and additional paper baselines.
