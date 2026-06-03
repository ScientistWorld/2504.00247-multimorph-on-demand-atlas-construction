# Constraints

Evaluation must use the same released OASIS 3D demo inputs fetched by `scripts/download.sh` unless explicitly adding a new experiment.

Keep the output contract fixed:
- `artifacts.npz` with atlas, atlas segmentation, warped segmentations, displacement fields, and velocity fields.
- `metadata.json` with method identity and transform count.

Do not improve scores by changing label preprocessing, dropping hard labels, excluding subjects, or evaluating on a different subset without creating a new experiment name.

For split-transfer scores, keep the first-half/second-half split fixed for each run directory. Do not build the atlas labels from held-out subjects.

Do not replace atlas construction with supervised prediction of the final atlas. Valid work should remain in the deformable group-registration problem family and should be judged by the saved transforms and warped labels.
