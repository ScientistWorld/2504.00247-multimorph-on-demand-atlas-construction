# Experiments

Both scored experiments ask the same question at two scales: given only a group's images, can a method map every subject into a common space that is central to the group, so that labels carried from part of the group predict the anatomy of the rest? They also ask whether it can do this without breaking the smoothness and invertibility of the mappings, and without biasing the atlas. Each experiment is measured on fixed groups of real OASIS-1 brain MRI. The hidden test uses 30 subjects that are never visible; the visible slice uses 30 dev subjects. The evaluator applies each method's deformations to the label maps itself.

## oasis3_t1_atlas

Population-scale atlas construction: one atlas from a single large group (30 subjects). It checks the quality of segmentation transfer through the atlas (primary metric `split_dice_transfer`) and all-to-atlas label agreement. It also checks the two constraints the task cannot give up: folding of the deformations and centrality of the atlas. The name refers to the paper experiment (OASIS-3 T1-w) whose role this proxy plays; the gym's data are OASIS-1.

## subgroup_atlas_construction

On-demand atlases for small user-defined subgroups: seven independent atlases over random subgroups of 6, 10 and 14 subjects, built separately. It checks that the same procedure keeps working when the group is small and changes from call to call, with the same metrics and constraints, averaged per size and then over sizes.

## Not executed (kept in `scoring/reference.json` under `_paper_reference_only`)

These are generalisation to an unseen dataset and an unseen imaging contrast, and a component ablation study. Only the paper's reported numbers are kept, for context.
