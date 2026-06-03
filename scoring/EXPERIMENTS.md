# Experiments

## oasis3_t1_atlas

This executable experiment checks whether a method can build a useful central atlas from a small group of real 3D brain MRI volumes. It measures held-out segmentation transfer and anatomical label agreement after mapping subjects into atlas space, while also checking that the estimated transforms remain regular and central.

The included baselines construct a mean image without registration and run a scaled optimization-based iterative atlas builder. They verify that the evaluator responds to output artifacts and provide sanity checks for the benefit and cost of group registration.

## subgroup_atlas_construction

This executable experiment checks whether the same atlas-construction interface works for smaller population subgroups. The current reproduction averages two disjoint two-volume OASIS demo subgroups, providing a scaled version of the paper's subgroup evaluation while keeping the metrics and artifact format fixed.

## ixi_t1_full_atlas

Paper reference experiment for held-out IXI T1-w generalization. It is recorded for future expansion but is not run by the current lightweight reproduction.

## oasis1_ablation_components

Paper reference ablation showing that alternative design choices affect atlas quality and deformation constraints. It is recorded for future expansion but is not run by the current lightweight reproduction.
