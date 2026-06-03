# Evaluation

Evaluation reads saved artifacts only. It does not import or call any atlas-construction method.

Primary benefit metrics:
- `split_dice_transfer`: mean Dice overlap between held-out warped subject segmentations and atlas labels built from the first half of warped subjects. This is the closest packaged analogue of the paper's segmentation-transfer protocol.
- `dice_transfer`: mean Dice overlap between each warped subject segmentation and the constructed atlas segmentation, averaged over non-background labels. This is retained as an atlas-consistency diagnostic.

Constraint metrics:
- `folds`: mean number of voxels per transform with negative Jacobian determinant, indicating topology-breaking local folding.
- `centrality_x1e2`: mean squared group-average displacement field, multiplied by 100 to match the scale used in the paper's main tables. Lower values indicate a less biased central atlas.
- `label_volume_similarity`: similarity between the constructed atlas label-volume distribution and the input-subject label-volume distribution. Higher values discourage collapsed labels or anatomically implausible atlases.
- `optimization_steps`: number of explicit optimization steps used by iterative baselines. It is a hardware-independent computation-scale proxy.

Reporting-only diagnostics:
- `transform_count`: number of per-subject transforms produced. It is not scored because a valid group atlas normally requires one transform per subject.
- `construction_time_min`: observed runtime, reported only as a diagnostic with zero scoring coefficient because wall-clock time depends on hardware.

The packaged executable experiments are `oasis3_t1_atlas` and `subgroup_atlas_construction`. They use the released OASIS 3D demo group as scaled real-data proxies for the paper's larger OASIS-3 and subgroup experiments. The reference file also records the paper's IXI generalization and OASIS-1 ablation numbers for context and future expansion.
