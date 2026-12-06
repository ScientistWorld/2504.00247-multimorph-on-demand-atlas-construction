# Constraints

- A method is an entry script in `scripts/atlas_methods/` taking `GROUP_DIR OUT_DIR` and writing `OUT_DIR/displacement.npy` of shape (m, 3, 160, 192, 160) for the group it was given. It may not change the group, the grid, the subjects, or the order of the images.
- Use only the subjects listed in `data/oasis1_gym_subjects.json`. Fitting and training may use the `fit` subjects (images and labels); the `dev` subjects are for visible evaluation. Do not fetch, embed or look up any other OASIS-1 subject. The hidden test subjects come from the same public release, so a method that carries a copy of that release is reading the test answers.
- At evaluation time a method receives images only. It must not search the disk for label maps or for the evaluator's data, and must not read or modify anything under `eval/`.
- Do not edit `eval/`, the evaluation scripts, the gates, the label set, or the group/split definitions. Do not write scores yourself; only the evaluator's own output counts.
- Each deformation must be one dense field per subject that the evaluator can apply. Valid work stays in deformable group registration. Predicting labels or atlases directly, without per-subject deformations, is out of scope.
- Methods must run offline in the gym container, for any group size used by the evaluators (up to 30 here). Weights or other files they need must exist in the workspace.
- The paper's speed claim is not scored. A method may spend more computation per group, but report what it costs.
