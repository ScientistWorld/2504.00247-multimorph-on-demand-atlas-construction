# Evaluation

Evaluation reads saved artifacts only. It does not import or call the paper method.

Primary benefit metric:
- `dice_transfer`: mean Dice overlap between each warped subject segmentation and the constructed atlas segmentation, averaged over non-background labels.

Constraint metrics:
- `folds`: mean number of voxels per transform with negative Jacobian determinant, indicating topology-breaking local folding.
- `centrality_x1e2`: mean squared group-average displacement field, multiplied by 100 to match the scale used in the paper's main tables. Lower values indicate a less biased central atlas.
- `transform_count`: number of per-subject transforms produced. It is a hardware-independent proxy for computation scale, included instead of wall-clock runtime.

The packaged executable experiment is `oasis3_t1_atlas`. It uses the released OASIS 3D demo group as a scaled real-data proxy for the paper's OASIS-3 T1-w atlas experiment. The reference file also records the paper's IXI generalization and OASIS-1 ablation numbers for context and future expansion.
