# Targets

Optimize `split_dice_transfer` for the `oasis3_t1_atlas` and `subgroup_atlas_construction` experiments while preserving deformation quality. `dice_transfer` is retained as an all-to-atlas consistency diagnostic.

Required constraint metrics:
- `folds` should remain low; improvements that increase folding are not valid progress.
- `centrality_x1e2` should remain low; solutions should construct central group atlases rather than biasing toward one subject or an external template.
- `transform_count` should not increase simply to win by brute-force iterative optimization.
- `optimization_steps` should not increase simply to win by brute-force iterative optimization.

The subgroup experiment checks the paper's flexible group-size claim on additional real-image subsets. Future agents may expand to the full IXI and OASIS-3 experiments listed in `scoring/reference.json`, but the same output artifact format must be preserved.
