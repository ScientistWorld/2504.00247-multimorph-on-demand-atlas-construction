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
