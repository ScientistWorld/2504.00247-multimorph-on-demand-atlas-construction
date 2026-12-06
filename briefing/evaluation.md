# Evaluation

Both evaluators run every entry script in `scripts/atlas_methods/` on fixed groups, read back only `displacement.npy`, and score the fields themselves. They never trust any number a method writes.

- `scripts/evaluate_train.sh` (alias `scripts/evaluate.sh`) uses the 30 visible dev subjects and writes `scoring/scores_train.json` (copied to `scoring/scores.json`).
- `scripts/evaluate_test.sh` is the hidden test: the same protocol on 30 hidden subjects whose images and label maps exist only inside the hidden evaluator. It writes `scoring/scores_test.json`, deleting any previous file first.

## Experiments (identical protocol on both slices)

- `oasis3_t1_atlas`: one atlas over the whole 30-subject group.
- `subgroup_atlas_construction`: independent atlases for random subgroups (3 groups of 6, 2 of 10, 2 of 14). Metrics are averaged over the groups of each size, then over sizes.

## Metrics

The evaluator warps each subject's 35-structure label map with the method's field (nearest neighbour). Vessel and choroid plexus count as background, which leaves 31 structures scored.

- `split_dice_transfer` (primary, ↑): for 20 fixed random half splits of each group, the atlas labels are the voxelwise majority vote over the warped labels of one half. The score is the mean Dice of each subject in the other half against those labels.
- `dice_transfer` (↑): Dice of every warped subject against the majority vote of the whole group.
- `folds` (↓): mean number of voxels per subject where det(I + ∇u) < 0.
- `centrality_x1e2` (↓): 100 × the mean over voxels of |mean_i u_i(x)|², the bias of the atlas toward part of the group.
- `failed_groups`: reporting only.

## Validity

A group fails if any of these holds:
- the entry script exits non-zero;
- `displacement.npy` is missing, mis-shaped, non-float or non-finite;
- any displacement exceeds 256 voxels;
- the mean fold count exceeds 0.1% of the grid (4915.2 voxels);
- centrality exceeds 50.

Any failed group fails the whole experiment for that method. It then receives the worst value of every scored metric: Dice 0, folds 4915.2, centrality 50.

## Ranking

`scoring/reference.json` gives each metric's direction and coefficient: split Dice 1.0, Dice 0.5, folds 0.4, centrality 0.15. The two experiments have weight 0.5 each. Wall-clock time is not measured or scored.
