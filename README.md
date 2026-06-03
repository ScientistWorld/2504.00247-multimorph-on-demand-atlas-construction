# Overview

MultiMorph constructs group-specific brain MRI atlases in a single forward pass. Its core idea is a group-aware 3D UNet whose convolutional layers share mean feature summaries across all input subjects, followed by a centrality layer that forces the predicted velocity fields to have zero group mean.

The paper reports better Dice alignment than ANTs SyGN, AtlasMorph, and Aladdin while maintaining low deformation folding and much lower atlas bias. This reproduction packages the authors' released code and checkpoint, adds no-registration and optimization-based iterative baselines, and evaluates atlas alignment, split segmentation transfer, field regularity, centrality, and runtime diagnostics on the released OASIS 3D demo data.

---

# Problem Definition

Construct an anatomical atlas for a group of 3D brain MRI volumes. Given a set of coarsely preprocessed images and optional anatomical label maps, the system should produce a group-specific reference image and reference segmentation in a common coordinate frame.

The atlas should align the anatomy of the input subjects while remaining central to the group. A useful solution should not simply choose one subject as a template or bias all subjects toward an arbitrary external reference.

Inputs for the packaged benchmark are public OASIS 3D demo volumes and segmentations fetched by `scripts/download.sh` into `data/downloads/oasis3d_demo/`.

Expected method output format:
- `artifacts.npz` containing `atlas`, `atlas_segmentation`, `warped_segmentations`, and `displacement`.
- `metadata.json` containing at least `method`, `n_images`, `image_shape`, and `transform_count`.

---

# Method

The reproduced method is MultiMorph. It frames atlas construction as flexible group registration.

For a variable-size group of 3D images, a modified 3D UNet predicts one stationary velocity field per image. Each convolution is replaced with a GroupBlock: the layer computes a group summary feature, using the mean in the main model, concatenates that summary with each subject's feature map, and applies convolution to each subject representation. This lets the network exchange information across the input group without quadratic attention.

The model applies a centrality layer by subtracting the group mean velocity field from every predicted velocity. These centered stationary velocity fields are integrated with scaling and squaring to produce diffeomorphic displacement fields. The input images are warped into the central atlas space with a spatial transformer, and the final atlas is the mean of the warped images. When segmentations are available, the atlas segmentation is formed from the warped label maps.

This workspace uses the authors' public implementation and CVPR checkpoint from `https://github.com/mabulnaga/multimorph`. The wrapper in `method/run_multimorph.py` only standardizes inputs and outputs; the actual network, GroupBlock layers, centrality subtraction, SVF integration, and warping come from the released method code.

Paper training details for the released model include Adam with learning rate `1e-4`, field regularization `lambda=1.0`, Dice loss weight `gamma=0.5`, random group size from 2 to 12, and 80,000 iterations on real and synthetic neuroimaging groups.

---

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


---

# Reproduction Milestones

**Current: core_claim_plus**
