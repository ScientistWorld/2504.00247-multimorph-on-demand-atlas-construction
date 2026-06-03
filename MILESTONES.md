# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-03 07:04] - core_claim
- Ran the released MultiMorph GroupNet3D inference path end-to-end on real OASIS 3D MRI demo data.
- Evaluated against a no-registration identity mean baseline with method-agnostic scoring.
- Reproduced the core claim at scaled data size: MultiMorph Dice transfer `0.9065` versus baseline `0.7364`, with low folds and centrality matching the paper's reported OASIS-3 scale.

### [2026-06-03 07:12] - core_claim_plus
- Extended the executable reproduction to the paper's subgroup atlas construction setting using two disjoint two-volume OASIS demo subgroups.
- Job `1223f90f-018` completed successfully and validated the expanded score file.
- MultiMorph averaged Dice transfer `0.9101` on subgroup atlases versus identity baseline `0.7576`, with folds `0.0` and centrality `1.2547 x 1e-2`.

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require expanding to larger IXI/OASIS cohorts, implementing additional paper baselines, or reproducing component ablations.
