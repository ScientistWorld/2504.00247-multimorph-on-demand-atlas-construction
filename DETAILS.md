# Overview

MultiMorph constructs group-specific brain MRI atlases in a single forward pass. Its core idea is a group-aware 3D UNet whose convolutional layers share mean feature summaries across all input subjects. A centrality layer then forces the predicted velocity fields to have zero group mean.

The paper reports better segmentation transfer than ANTs SyGN, AtlasMorph and Aladdin, with low deformation folding and much lower atlas bias, at a fraction of the run time.

This gym packages the authors' released code and checkpoint as the reference, plus a no-registration baseline and an optimisation-based iterative baseline. Every method is an entry script that receives a group's images and returns one displacement field per subject. The evaluators warp the label maps themselves and score segmentation transfer, all-to-atlas Dice, folding and centrality. They run on 30 visible dev subjects and on 30 hidden OASIS-1 test subjects, for a whole-group atlas and for subgroups of 6 to 14.

---

# Problem Definition

Construct an anatomical atlas on demand for a group of 3D brain MRI volumes.

Given a group of m affinely pre-aligned, skull-stripped T1-weighted brain volumes (m varies from a handful to dozens), produce one deformation per subject that maps it into a common space central to that group. The atlas image is the average of the mapped subjects. A good solution aligns the anatomy of the group, keeps every deformation smooth and invertible (no folding), and keeps the atlas central: it must not be biased toward any one subject or toward an external template. The same procedure has to work for any group size and any new group, without per-group manual work.

## Data

- Public OASIS-1 volumes from the neurite-oasis v1.0 release (FreeSurfer-processed, affinely aligned, intensities in [0, 1], 35-structure label maps). `scripts/download.sh` fetches them into `data/downloads/neurite_oasis/`.
- `data/oasis1_gym_subjects.json` lists the visible subjects: `fit` (354 subjects with images and label maps, free to use for any fitting or training) and `dev` (30 subjects scored by the visible evaluator).
- The hidden test uses 30 further OASIS-1 subjects of the same release. They are not listed or downloaded anywhere visible. Fetching or using any OASIS-1 subject outside the `fit`/`dev` lists is not allowed.
- `data/oasis1_gym.py` loads a subject onto the canonical grid and has helpers to read a group directory.
- A released pretrained atlas-construction checkpoint and four demo volumes are fetched to `data/downloads/oasis3d_demo/`.

## Interface

A method is an executable entry script `scripts/atlas_methods/<name>.sh GROUP_DIR OUT_DIR`. Every script in that folder is a method; the evaluators find and run all of them.

`GROUP_DIR` contains:
- `group.json` with `n_images`, the image list, and the grid description;
- `images/000.nii.gz ...`: the group's images only, with no labels and no subject IDs. Each is on the canonical grid: RAS voxel order, 1 mm isotropic, shape (160, 192, 160). They are stored as uint8 with a stored scale of 1/255, so readers get [0, 1] floats.

The script must write `OUT_DIR/displacement.npy`, a float32 array of shape (m, 3, 160, 192, 160). Entry i is the voxel displacement field u_i on the canonical grid. Channel c is the displacement along array axis c. Subject i in atlas space is the image sampled at x + u_i(x) (pull-back convention, linear or nearest interpolation, align-corners voxel coordinates). Writing an atlas image is optional. Nothing else the method writes is read.

Methods run offline inside the gym container, at whatever group sizes the evaluators use. Any weights a method needs must be on disk in the workspace.

---

# Method

The reproduced method is MultiMorph. It frames atlas construction as flexible group registration.

For a variable-size group of 3D images, a modified 3D UNet predicts one stationary velocity field per image. Each convolution is replaced with a GroupBlock: the layer computes a group summary feature, using the mean in the main model, concatenates that summary with each subject's feature map, and applies convolution to each subject representation. This lets the network exchange information across the input group without quadratic attention.

The model applies a centrality layer by subtracting the group mean velocity field from every predicted velocity. These centered stationary velocity fields are integrated with scaling and squaring to produce diffeomorphic displacement fields. The input images are warped into the central atlas space with a spatial transformer, and the final atlas is the mean of the warped images. When segmentations are available, the atlas segmentation is formed from the warped label maps.

This workspace uses the authors' public implementation and CVPR checkpoint from `https://github.com/mabulnaga/multimorph`. The gym entry point `scripts/atlas_methods/multimorph.sh` calls `method/run_multimorph.py`. That wrapper only reads a group directory and writes the displacement fields; the network, GroupBlock layers, centrality subtraction, SVF integration and warping all come from the released code, applied in one forward pass with no test-time optimisation.

`method/finetune_multimorph.py` continues training the released model with the paper's loss on the gym's `fit` subjects: local NCC to the group-mean template, plus lambda = 1 times ||grad u||^2, plus gamma = 0.5 times soft Dice against the group-mean warped label maps, with Adam. Run from the checkpoint for 500 iterations at learning rate 3e-5, it improves hidden-test split Dice by about 0.01. It is not part of the reference.

Paper training details for the released model include Adam with learning rate `1e-4`, field regularization `lambda=1.0`, Dice loss weight `gamma=0.5`, random group size from 2 to 12, and 80,000 iterations on real and synthetic neuroimaging groups.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 00:00] - none
- Read the paper and extracted datasets, model architecture, losses, metrics, baselines, and reported tables.
- Cloned the official MultiMorph implementation and separated method code from downloaded model/data assets.
- Implemented wrappers for the released method, a no-registration baseline, and a method-agnostic evaluator.
- Prepared the first CPU smoke job; no milestone above `none` is claimed until the job completes successfully.

### [2026-06-03 06:59] - none
- Reviewed failed CPU job `c61090d8-71e`.
- The job exited before the method ran because file-path Python execution did not include the workspace root on `sys.path`.
- Patched script and Python entry-point imports; milestone remains `none` pending a successful rerun.

### [2026-06-03 07:03] - core_claim
- GPU test job `da9be915-852` ran the official MultiMorph inference path end-to-end on the released OASIS 3D demo data.
- MultiMorph achieved Dice transfer `0.9065` versus the no-registration identity baseline at `0.7364`.
- Constraint metrics were also satisfied in the scaled run: folds `0.0` and centrality `1.5085 x 1e-2`, matching the paper's centrality scale.
- `scripts/reproduce.sh`, `scripts/evaluate.sh`, and `validate.py --compare` completed successfully.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.1h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 07:04] - core_claim
- Ran the released MultiMorph GroupNet3D inference path end-to-end on real OASIS 3D MRI demo data.
- Evaluated against a no-registration identity mean baseline with method-agnostic scoring.
- Reproduced the core claim at scaled data size: MultiMorph Dice transfer `0.9065` versus baseline `0.7364`, with low folds and centrality matching the paper's reported OASIS-3 scale.

### [2026-06-03 07:12] - core_claim_plus
- Extended the executable reproduction to the paper's subgroup atlas construction setting using two disjoint two-volume OASIS demo subgroups.
- Job `1223f90f-018` completed successfully and validated the expanded score file.
- MultiMorph averaged Dice transfer `0.9101` on subgroup atlases versus identity baseline `0.7576`, with folds `0.0` and centrality `1.2547 x 1e-2`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.1h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 07:16] - method_runs
- The released MultiMorph inference path executes end-to-end on the public OASIS 3D demo data.
- Earlier scores showed strong Dice against an identity atlas baseline, but this is not enough to claim the paper's comparative core result.
- Added an optimization-based iterative atlas baseline and split-transfer metric; the next compute job will determine whether the scaled benchmark supports `core_claim`.

### [2026-06-03 07:33] - core_claim_plus
- Job `e304fe33-778` completed the full scaled reproduction suite and regenerated `scoring/scores.json`.
- On the real OASIS 3D demo atlas task, MultiMorph beat both identity and iterative atlas baselines on held-out split Dice transfer: `0.8430` vs `0.5689` and `0.7981`, with `0` folds and centrality `1.5085 x 1e-2`.
- On the subgroup atlas construction setting, MultiMorph again beat both baselines on held-out split Dice transfer: `0.8269` vs `0.5810` and `0.7601`, with `0` folds and centrality `1.2547 x 1e-2`.
- This restores `core_claim_plus` for a scaled real-data reproduction of the paper's central atlas-quality and flexible group-size claims. Full-scale speed claims and the full IXI/OASIS/baseline matrix remain unreproduced.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 07:16] - method_runs
- The released MultiMorph inference path executes end-to-end on the public OASIS 3D demo data.
- Earlier scores showed strong Dice against an identity atlas baseline, but this is not enough to claim the paper's comparative core result.
- Added an optimization-based iterative atlas baseline and split-transfer metric; the next compute job will determine whether the scaled benchmark supports `core_claim`.

### [2026-06-03 07:33] - core_claim_plus
- Job `e304fe33-778` completed the full scaled reproduction suite and regenerated `scoring/scores.json`.
- On the real OASIS 3D demo atlas task, MultiMorph beat both identity and iterative atlas baselines on held-out split Dice transfer: `0.8430` vs `0.5689` and `0.7981`, with `0` folds and centrality `1.5085 x 1e-2`.
- On the subgroup atlas construction setting, MultiMorph again beat both baselines on held-out split Dice transfer: `0.8269` vs `0.5810` and `0.7601`, with `0` folds and centrality `1.2547 x 1e-2`.
- This restores `core_claim_plus` for a scaled real-data reproduction of the paper's central atlas-quality and flexible group-size claims. Full-scale speed claims and the full IXI/OASIS/baseline matrix remain unreproduced.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 07:16] - method_runs
- The released MultiMorph inference path executes end-to-end on the public OASIS 3D demo data.
- Earlier scores showed strong Dice against an identity atlas baseline, but this is not enough to claim the paper's comparative core result.
- Added an optimization-based iterative atlas baseline and split-transfer metric; the next compute job will determine whether the scaled benchmark supports `core_claim`.

### [2026-06-03 07:33] - core_claim_plus
- Job `e304fe33-778` completed the full scaled reproduction suite and regenerated `scoring/scores.json`.
- On the real OASIS 3D demo atlas task, MultiMorph beat both identity and iterative atlas baselines on held-out split Dice transfer: `0.8430` vs `0.5689` and `0.7981`, with `0` folds and centrality `1.5085 x 1e-2`.
- On the subgroup atlas construction setting, MultiMorph again beat both baselines on held-out split Dice transfer: `0.8269` vs `0.5810` and `0.7601`, with `0` folds and centrality `1.2547 x 1e-2`.
- This restores `core_claim_plus` for a scaled real-data reproduction of the paper's central atlas-quality and flexible group-size claims. Full-scale speed claims and the full IXI/OASIS/baseline matrix remain unreproduced.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 07:16] - method_runs
- The released MultiMorph inference path executes end-to-end on the public OASIS 3D demo data.
- Earlier scores showed strong Dice against an identity atlas baseline, but this is not enough to claim the paper's comparative core result.
- Added an optimization-based iterative atlas baseline and split-transfer metric; the next compute job will determine whether the scaled benchmark supports `core_claim`.

### [2026-06-03 07:33] - core_claim_plus
- Job `e304fe33-778` completed the full scaled reproduction suite and regenerated `scoring/scores.json`.
- On the real OASIS 3D demo atlas task, MultiMorph beat both identity and iterative atlas baselines on held-out split Dice transfer: `0.8430` vs `0.5689` and `0.7981`, with `0` folds and centrality `1.5085 x 1e-2`.
- On the subgroup atlas construction setting, MultiMorph again beat both baselines on held-out split Dice transfer: `0.8269` vs `0.5810` and `0.7601`, with `0` folds and centrality `1.2547 x 1e-2`.
- This restores `core_claim_plus` for a scaled real-data reproduction of the paper's central atlas-quality and flexible group-size claims. Full-scale speed claims and the full IXI/OASIS/baseline matrix remain unreproduced.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 07:16] - method_runs
- The released MultiMorph inference path executes end-to-end on the public OASIS 3D demo data.
- Earlier scores showed strong Dice against an identity atlas baseline, but this is not enough to claim the paper's comparative core result.
- Added an optimization-based iterative atlas baseline and split-transfer metric; the next compute job will determine whether the scaled benchmark supports `core_claim`.

### [2026-06-03 07:33] - core_claim_plus
- Job `e304fe33-778` completed the full scaled reproduction suite and regenerated `scoring/scores.json`.
- On the real OASIS 3D demo atlas task, MultiMorph beat both identity and iterative atlas baselines on held-out split Dice transfer: `0.8430` vs `0.5689` and `0.7981`, with `0` folds and centrality `1.5085 x 1e-2`.
- On the subgroup atlas construction setting, MultiMorph again beat both baselines on held-out split Dice transfer: `0.8269` vs `0.5810` and `0.7601`, with `0` folds and centrality `1.2547 x 1e-2`.
- This restores `core_claim_plus` for a scaled real-data reproduction of the paper's central atlas-quality and flexible group-size claims. Full-scale speed claims and the full IXI/OASIS/baseline matrix remain unreproduced.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 07:16] - method_runs
- The released MultiMorph inference path executes end-to-end on the public OASIS 3D demo data.
- Earlier scores showed strong Dice against an identity atlas baseline, but this is not enough to claim the paper's comparative core result.
- Added an optimization-based iterative atlas baseline and split-transfer metric; the next compute job will determine whether the scaled benchmark supports `core_claim`.

### [2026-06-03 07:33] - core_claim_plus
- Job `e304fe33-778` completed the full scaled reproduction suite and regenerated `scoring/scores.json`.
- On the real OASIS 3D demo atlas task, MultiMorph beat both identity and iterative atlas baselines on held-out split Dice transfer: `0.8430` vs `0.5689` and `0.7981`, with `0` folds and centrality `1.5085 x 1e-2`.
- On the subgroup atlas construction setting, MultiMorph again beat both baselines on held-out split Dice transfer: `0.8269` vs `0.5810` and `0.7601`, with `0` folds and centrality `1.2547 x 1e-2`.
- This restores `core_claim_plus` for a scaled real-data reproduction of the paper's central atlas-quality and flexible group-size claims. Full-scale speed claims and the full IXI/OASIS/baseline matrix remain unreproduced.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 25m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 07:16] - method_runs
- The released MultiMorph inference path executes end-to-end on the public OASIS 3D demo data.
- Earlier scores showed strong Dice against an identity atlas baseline, but this is not enough to claim the paper's comparative core result.
- Added an optimization-based iterative atlas baseline and split-transfer metric; the next compute job will determine whether the scaled benchmark supports `core_claim`.

### [2026-06-03 07:33] - core_claim_plus
- Job `e304fe33-778` completed the full scaled reproduction suite and regenerated `scoring/scores.json`.
- On the real OASIS 3D demo atlas task, MultiMorph beat both identity and iterative atlas baselines on held-out split Dice transfer: `0.8430` vs `0.5689` and `0.7981`, with `0` folds and centrality `1.5085 x 1e-2`.
- On the subgroup atlas construction setting, MultiMorph again beat both baselines on held-out split Dice transfer: `0.8269` vs `0.5810` and `0.7601`, with `0` folds and centrality `1.2547 x 1e-2`.
- This restores `core_claim_plus` for a scaled real-data reproduction of the paper's central atlas-quality and flexible group-size claims. Full-scale speed claims and the full IXI/OASIS/baseline matrix remain unreproduced.

### [2026-06-03 09:12] - core_claim_plus
- Final verification passed after adding the missing label-volume constraint metrics to `scoring/scores.json` from saved artifacts.
- `python validate.py --compare` passes, and every metric with a nonzero scoring coefficient is present for each reproduced method.
- The workspace is ready as a scaled real-data research gym; the main remaining limitation is coverage of the paper's full dataset and baseline matrix.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 1.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 07:16] - method_runs
- The released MultiMorph inference path executes end-to-end on the public OASIS 3D demo data.
- Earlier scores showed strong Dice against an identity atlas baseline, but this is not enough to claim the paper's comparative core result.
- Added an optimization-based iterative atlas baseline and split-transfer metric; the next compute job will determine whether the scaled benchmark supports `core_claim`.

### [2026-06-03 07:33] - core_claim_plus
- Job `e304fe33-778` completed the full scaled reproduction suite and regenerated `scoring/scores.json`.
- On the real OASIS 3D demo atlas task, MultiMorph beat both identity and iterative atlas baselines on held-out split Dice transfer: `0.8430` vs `0.5689` and `0.7981`, with `0` folds and centrality `1.5085 x 1e-2`.
- On the subgroup atlas construction setting, MultiMorph again beat both baselines on held-out split Dice transfer: `0.8269` vs `0.5810` and `0.7601`, with `0` folds and centrality `1.2547 x 1e-2`.
- This restores `core_claim_plus` for a scaled real-data reproduction of the paper's central atlas-quality and flexible group-size claims. Full-scale speed claims and the full IXI/OASIS/baseline matrix remain unreproduced.

### [2026-06-03 09:12] - core_claim_plus
- Final verification passed after adding the missing label-volume constraint metrics to `scoring/scores.json` from saved artifacts.
- `python validate.py --compare` passes, and every metric with a nonzero scoring coefficient is present for each reproduced method.
- The workspace is ready as a scaled real-data research gym; the main remaining limitation is coverage of the paper's full dataset and baseline matrix.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 36m | **GPU**: 6.4h
- **Jobs**: 12 total (11 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 07:16] - method_runs
- The released MultiMorph inference path executes end-to-end on the public OASIS 3D demo data.
- Earlier scores showed strong Dice against an identity atlas baseline, but this is not enough to claim the paper's comparative core result.
- Added an optimization-based iterative atlas baseline and split-transfer metric; the next compute job will determine whether the scaled benchmark supports `core_claim`.

### [2026-06-03 07:33] - core_claim_plus
- Job `e304fe33-778` completed the full scaled reproduction suite and regenerated `scoring/scores.json`.
- On the real OASIS 3D demo atlas task, MultiMorph beat both identity and iterative atlas baselines on held-out split Dice transfer: `0.8430` vs `0.5689` and `0.7981`, with `0` folds and centrality `1.5085 x 1e-2`.
- On the subgroup atlas construction setting, MultiMorph again beat both baselines on held-out split Dice transfer: `0.8269` vs `0.5810` and `0.7601`, with `0` folds and centrality `1.2547 x 1e-2`.
- This restores `core_claim_plus` for a scaled real-data reproduction of the paper's central atlas-quality and flexible group-size claims. Full-scale speed claims and the full IXI/OASIS/baseline matrix remain unreproduced.

### [2026-06-03 09:12] - core_claim_plus
- Final verification passed after adding the missing label-volume constraint metrics to `scoring/scores.json` from saved artifacts.
- `python validate.py --compare` passes, and every metric with a nonzero scoring coefficient is present for each reproduced method.
- The workspace is ready as a scaled real-data research gym; the main remaining limitation is coverage of the paper's full dataset and baseline matrix.

### [2026-12-06] - core_claim_plus (hardening, iteration 11)
- Rebuilt the hidden test: 30 hidden OASIS-1 subjects (neurite-oasis), the evaluator runs every method's entry script on hidden groups and warps encrypted label maps itself; failures get worst values.
- Reference (released MultiMorph checkpoint) on the hidden test: split Dice 0.874 (30-subject atlas) / 0.862 (subgroups), 1.3 / 0.9 folds, centrality 3.0 / 3.1; iterative baseline 0.841 / 0.840 with ~750-880 folds; identity 0.696 / 0.666. The paper's Dice and folding direction holds; the centrality direction against the gym's iterative baselines does not.
- Continued training with the paper loss on fit subjects beats the reference by +0.010 split Dice (±0.0008 paired), demonstrating headroom. See HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
