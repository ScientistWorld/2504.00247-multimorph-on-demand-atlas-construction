# Overview

MultiMorph constructs group-specific brain MRI atlases in a single forward pass. Its core idea is a group-aware 3D UNet whose convolutional layers share mean feature summaries across all input subjects, followed by a centrality layer that forces the predicted velocity fields to have zero group mean.

The paper reports better Dice alignment than ANTs SyGN, AtlasMorph, and Aladdin while maintaining low deformation folding and much lower atlas bias. This reproduction packages the authors' released code and checkpoint, adds a no-registration baseline, and evaluates atlas alignment, field regularity, and centrality on the released OASIS 3D demo data.

---

# Problem Definition

Construct an anatomical atlas for a group of 3D brain MRI volumes. Given a set of coarsely preprocessed images and optional anatomical label maps, the system should produce a group-specific reference image and reference segmentation in a common coordinate frame.

The atlas should align the anatomy of the input subjects while remaining central to the group. A useful solution should not simply choose one subject as a template or bias all subjects toward an arbitrary external reference.

Inputs for the packaged benchmark are the released OASIS 3D demo volumes and segmentations from the public MultiMorph repository. They are fetched by `scripts/download.sh` into `data/downloads/multimorph_release/`.

Expected method output format:
- `artifacts.npz` containing `atlas`, `atlas_segmentation`, `warped_segmentations`, `displacement`, and `velocity`.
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

Evaluation reads saved artifacts only. It does not import or call the paper method.

Primary benefit metric:
- `dice_transfer`: mean Dice overlap between each warped subject segmentation and the constructed atlas segmentation, averaged over non-background labels.

Constraint metrics:
- `folds`: mean number of voxels per transform with negative Jacobian determinant, indicating topology-breaking local folding.
- `centrality_x1e2`: mean squared group-average displacement field, multiplied by 100 to match the scale used in the paper's main tables. Lower values indicate a less biased central atlas.
- `transform_count`: number of per-subject transforms produced. It is a hardware-independent proxy for computation scale, included instead of wall-clock runtime.

The packaged executable experiment is `oasis3_t1_atlas`. It uses the released OASIS 3D demo group as a scaled real-data proxy for the paper's OASIS-3 T1-w atlas experiment. The reference file also records the paper's IXI generalization and OASIS-1 ablation numbers for context and future expansion.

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


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
