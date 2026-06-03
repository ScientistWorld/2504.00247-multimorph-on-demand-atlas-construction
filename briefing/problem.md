# Problem Definition

Construct an anatomical atlas for a group of 3D brain MRI volumes. Given a set of coarsely preprocessed images and optional anatomical label maps, the system should produce a group-specific reference image and reference segmentation in a common coordinate frame.

The atlas should align the anatomy of the input subjects while remaining central to the group. A useful solution should not simply choose one subject as a template or bias all subjects toward an arbitrary external reference.

Inputs for the packaged benchmark are the released OASIS 3D demo volumes and segmentations from the public MultiMorph repository. They are fetched by `scripts/download.sh` into `data/downloads/multimorph_release/`.

Expected method output format:
- `artifacts.npz` containing `atlas`, `atlas_segmentation`, `warped_segmentations`, `displacement`, and `velocity`.
- `metadata.json` containing at least `method`, `n_images`, `image_shape`, and `transform_count`.
