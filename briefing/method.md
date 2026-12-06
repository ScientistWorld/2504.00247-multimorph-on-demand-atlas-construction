# Method

The reproduced method is MultiMorph. It frames atlas construction as flexible group registration.

For a variable-size group of 3D images, a modified 3D UNet predicts one stationary velocity field per image. Each convolution is replaced with a GroupBlock: the layer computes a group summary feature, using the mean in the main model, concatenates that summary with each subject's feature map, and applies convolution to each subject representation. This lets the network exchange information across the input group without quadratic attention.

The model applies a centrality layer by subtracting the group mean velocity field from every predicted velocity. These centered stationary velocity fields are integrated with scaling and squaring to produce diffeomorphic displacement fields. The input images are warped into the central atlas space with a spatial transformer, and the final atlas is the mean of the warped images. When segmentations are available, the atlas segmentation is formed from the warped label maps.

This workspace uses the authors' public implementation and CVPR checkpoint from `https://github.com/mabulnaga/multimorph`. The gym entry point `scripts/atlas_methods/multimorph.sh` calls `method/run_multimorph.py`. That wrapper only reads a group directory and writes the displacement fields; the network, GroupBlock layers, centrality subtraction, SVF integration and warping all come from the released code, applied in one forward pass with no test-time optimisation.

`method/finetune_multimorph.py` continues training the released model with the paper's loss on the gym's `fit` subjects: local NCC to the group-mean template, plus lambda = 1 times ||grad u||^2, plus gamma = 0.5 times soft Dice against the group-mean warped label maps, with Adam. Run from the checkpoint for 500 iterations at learning rate 3e-5, it improves hidden-test split Dice by about 0.01. It is not part of the reference.

Paper training details for the released model include Adam with learning rate `1e-4`, field regularization `lambda=1.0`, Dice loss weight `gamma=0.5`, random group size from 2 to 12, and 80,000 iterations on real and synthetic neuroimaging groups.
