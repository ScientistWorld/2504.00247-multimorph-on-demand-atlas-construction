# Overview

MultiMorph constructs group-specific brain MRI atlases in a single forward pass. Its core idea is a group-aware 3D UNet whose convolutional layers share mean feature summaries across all input subjects, followed by a centrality layer that forces the predicted velocity fields to have zero group mean.

The paper reports better Dice alignment than ANTs SyGN, AtlasMorph, and Aladdin while maintaining low deformation folding and much lower atlas bias. This reproduction packages the authors' released code and checkpoint, adds a no-registration baseline, and evaluates atlas alignment, field regularity, and centrality on the released OASIS 3D demo data.
