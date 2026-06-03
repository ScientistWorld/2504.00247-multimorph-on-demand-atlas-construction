# Experiments

## oasis3_t1_atlas

This executable experiment checks whether a method can build a useful central atlas from a small group of real 3D brain MRI volumes. It measures anatomical label agreement after mapping subjects into atlas space, while also checking that the estimated transforms remain regular and central.

The included baseline constructs a mean image and voxelwise mode segmentation without registration. It verifies that the evaluator responds to output artifacts and provides a sanity check for the benefit of group registration.

## ixi_t1_full_atlas

Paper reference experiment for held-out IXI T1-w generalization. It is recorded for future expansion but is not run by the current lightweight reproduction.

## oasis1_ablation_components

Paper reference ablation showing that centrality, group interaction, and segmentation supervision affect atlas quality and constraints. It is recorded for future expansion.
