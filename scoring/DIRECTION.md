# Direction

The research problem is on-demand deformable atlas construction for 3D neuroimaging groups of any size: better anatomical alignment of the group in a central space, at no cost in deformation regularity or atlas centrality.

Promising directions:
- better ways for subjects in a group to share information when estimating their deformations;
- training or adapting models on the provided `fit` subjects, including how anatomical labels are used during training;
- better deformation parameterisations, integration or multi-resolution schemes that improve alignment without folding;
- stronger guarantees of centrality;
- better behaviour for small groups;
- test-time procedures that improve alignment while keeping deformations regular.

Out of scope:
- using a fixed external template without group-specific registration;
- using any OASIS-1 subject outside the provided lists;
- manipulating the evaluator or its data;
- replacing the task with label or atlas prediction that does not produce per-subject deformation fields.
