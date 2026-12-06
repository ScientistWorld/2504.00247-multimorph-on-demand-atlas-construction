# Overview

MultiMorph constructs group-specific brain MRI atlases in a single forward pass. Its core idea is a group-aware 3D UNet whose convolutional layers share mean feature summaries across all input subjects. A centrality layer then forces the predicted velocity fields to have zero group mean.

The paper reports better segmentation transfer than ANTs SyGN, AtlasMorph and Aladdin, with low deformation folding and much lower atlas bias, at a fraction of the run time.

This gym packages the authors' released code and checkpoint as the reference, plus a no-registration baseline and an optimisation-based iterative baseline. Every method is an entry script that receives a group's images and returns one displacement field per subject. The evaluators warp the label maps themselves and score segmentation transfer, all-to-atlas Dice, folding and centrality. They run on 30 visible dev subjects and on 30 hidden OASIS-1 test subjects, for a whole-group atlas and for subgroups of 6 to 14.
