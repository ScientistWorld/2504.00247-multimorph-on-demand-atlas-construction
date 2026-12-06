> **Superseded (iteration 11).** This file describes the earlier artifact-based gym on the four demo volumes. The current design (hidden test that runs each method's entry script on 30 hidden OASIS-1 subjects and warps encrypted labels itself) is described in `HARDENING.md`, `briefing/` and `scoring/`.

# Design Notes

## Checks and changes

- Checked `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for copy-paste errors. They call `eval/train/evaluate.py` and `eval/test/evaluate.py` respectively and write through the slice-specific Python evaluators.
- Checked leakage patterns with grep. The held-out evaluator does not import from `eval/train/`, and the visible evaluator does not import from `eval/test/`.
- Fixed method discovery in both split evaluators. Full atlas runs are now discovered from any non-paired output directory containing `artifacts.npz` and `metadata.json`, instead of only directories ending in `_baseline` or `_demo`.
- Added explicit top-level `slice` markers to `scoring/scores_train.json` and `scoring/scores_test.json` outputs.
- Added `subject_label_count` and `atlas_label_count` to the executable train/test experiments. These metrics make collapsed single-label atlas or warped-segmentation shortcuts visibly worse even if they fake high Dice, zero folds, and low centrality.
- Updated `scoring/reference.json` so every metric has `higher_is_better`, `coefficient`, and `description`.
- Concentrated scoring weight on the two executable split experiments: `oasis3_t1_atlas` is 0.64 and `subgroup_atlas_construction` is 0.34. The IXI and OASIS-1 ablation paper-reference experiments remain documented with minimal 0.01 weights because the validator requires positive experiment weights, but the train/test harness does not currently emit them.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran static checks only: JSON parse for `scoring/reference.json`, `bash -n` for both split scripts, and Python syntax compilation for both split evaluators.

## Runtime concerns for the next iteration

- The evaluator depends on `numpy`, which was not installed on the login node during this design pass. This is expected to be provided by the job/container environment, but the runner should verify it.
- The train/test full-group split is still small: the current OASIS demo artifact has four subjects, so full atlas train and test each score two subjects. The subgroup split is also two held-out pairs. The added label-diversity metrics help triangulate, but score variance may remain high.
- `split_dice_transfer` on two-subject slices builds an atlas from one warped subject and scores the other. This is useful as a shortcut check but may be noisy.
- Future agents still need to emit paired subgroup outputs using the `_pair_01` and `_pair_23` suffixes for the subgroup experiment. Full-group output naming is now flexible.
- The label-count metrics resist collapsed segmentations but are not a full anatomical plausibility check; a runner should watch for methods that hallucinate many labels while keeping Dice artificially high.
