# Progress

## What Works

- Read the paper and identified MultiMorph's core algorithm: GroupBlock feature sharing, centrality velocity subtraction, SVF integration, warping, and atlas averaging.
- Cloned the authors' public implementation and packaged the released CVPR checkpoint plus OASIS 3D demo data under `data/downloads/`.
- Added a method wrapper that runs the official `GroupNet3D` inference path and saves reusable artifacts.
- Added a no-registration mean/mode atlas baseline and a method-agnostic evaluator for Dice transfer, folds, centrality, and transform count.
- Added a subgroup atlas construction sweep over two disjoint two-volume OASIS demo groups to exercise MultiMorph's flexible group-size behavior.
- Added a scaled optimization-based iterative atlas baseline and split-transfer Dice metric. These are queued for the next compute job and are required before reclaiming `core_claim`.

## Results

- GPU test job `da9be915-852` completed `scripts/reproduce.sh` successfully and wrote `scoring/scores.json`.
- On the released OASIS 3D demo data, MultiMorph demonstrated the method runs with useful atlas alignment: all-to-atlas Dice `0.9065`, folds `0.0`, centrality `1.5085 x 1e-2`, and transform count `4`.
- The no-registration identity mean baseline scored Dice transfer `0.7364`, folds `0.0`, centrality `0.0`, and transform count `0`.
- Paper Table 3 reports MultiMorph OASIS-3 T1-w Dice `0.910`, folds `1.2`, and centrality `1.5 x 1e-2`. The current executable run is a four-volume released demo proxy, not the full 212-subject Table 3 experiment.
- GPU test job `1223f90f-018` completed the expanded suite successfully.
- In the subgroup atlas construction setting, MultiMorph averaged all-to-atlas Dice `0.9101`, folds `0.0`, centrality `1.2547 x 1e-2`, and transform count `2` across two two-volume groups. The identity baseline averaged Dice `0.7576`.
- Paper Table 2 reports MultiMorph subgroup Dice transfer `0.904`, folds `1.3`, and centrality `1.4 x 1e-2`; the scaled subgroup run remains a proxy until the new split-transfer and iterative-baseline job completes.

## Remaining

- Next required step: run `scripts/reproduce.sh` again so `scores.json` includes split-transfer Dice and the iterative atlas baseline on the same real demo data.
- Higher milestones would require running more of the full paper matrix: IXI, OASIS-1 ablations, larger OASIS-3 cohorts, and paper baselines such as ANTs SyGN, AtlasMorph, and Aladdin.

## Issues

- Full IXI/OASIS-3 reproduction would require much larger public datasets and preprocessing with ANTs/SynthStrip/SynthSeg. The current executable benchmark uses the authors' released real OASIS 3D demo data as a scaled proxy.
- The current benchmark does not execute IXI PD-w unseen-modality generalization or the full paper baseline matrix.
- The old all-to-atlas Dice metric used atlas labels built from the same warped subjects. `split_dice_transfer` has been added to better match the paper's segmentation-transfer protocol.
- Fixed the pending split-transfer evaluator so held-out labels do not affect the scored label set, and fixed the iterative baseline atlas artifacts to follow the same 5D shape contract as the other methods.
- Job `c61090d8-71e` exposed a script packaging bug (`ModuleNotFoundError: No module named 'eval'`) before any algorithmic computation. This has been fixed by making the entry points importable from the workspace root.
- Job `da9be915-852` completed successfully. The only stderr output was a PyTorch `meshgrid` deprecation warning from upstream code.
- Job `1223f90f-018` completed successfully. The only stderr output was the same upstream PyTorch `meshgrid` deprecation warning emitted during each inference.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps
-->

- Scale/data: the paper's primary experiments use hundreds of IXI and OASIS-3 volumes. This initial runnable reproduction uses the public release's four 3D OASIS demo volumes because they ship with the authors' checkpoint and can be evaluated quickly. The algorithm itself is not replaced.
- Scale/data: the executable subgroup experiment uses two disjoint two-volume groups from the same released OASIS demo data rather than the paper's subgroup sizes `[5, 10, 20, ..., 60]`. This scales resources while preserving the same atlas construction procedure.
- Runtime metric: wall-clock construction time is reported as a diagnostic with zero scoring coefficient because hardware varies. `transform_count` and `optimization_steps` are included as machine-independent computation-scale proxies.
- Baseline scale: the new iterative atlas baseline optimizes dense displacement fields in the same group-registration family as iterative atlas construction, but it is not a full ANTs SyGN run.
