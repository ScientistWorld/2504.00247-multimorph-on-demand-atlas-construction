# Targets

The primary target is `split_dice_transfer` in `oasis3_t1_atlas` and `subgroup_atlas_construction`, measured on the hidden test (`scripts/evaluate_test.sh`). The secondary target is `dice_transfer` in both experiments. The weights are 0.5 per experiment; the metric coefficients are 1.0 for split Dice and 0.5 for Dice.

Constraint targets (scored in both experiments):
- `folds` (coefficient 0.4, lower is better): deformations must stay smooth and invertible. A mean above 0.1% of the grid (4915.2 folded voxels per subject) fails the experiment.
- `centrality_x1e2` (coefficient 0.15, lower is better): the atlas must stay central to the group. Above 50 the experiment fails.

Reporting only: `failed_groups` (any failure scores the experiment at the worst value of every scored metric). `construction_time_min` exists only as a paper-reported value; the gym does not measure time.

Reference (released MultiMorph checkpoint, hidden test):

| experiment | split Dice | Dice | folds | centrality |
|---|---|---|---|---|
| oasis3_t1_atlas | 0.8743 | 0.8826 | 1.3 | 2.96 |
| subgroup_atlas_construction | 0.8617 | 0.8887 | 0.9 | 3.13 |

For comparison, the no-registration baseline scores 0.696 / 0.666 split Dice. The iterative optimisation baseline scores 0.841 / 0.840 with about 750–880 folds per subject. Continuing training of the reference model with the paper's own loss on the `fit` subjects reached 0.884 / 0.871 at 2–3 folds, so headroom above the reference exists.
