# Progress

## What Works

- Read the paper and identified MultiMorph's core algorithm: GroupBlock feature sharing, centrality velocity subtraction, SVF integration, warping, and atlas averaging.
- Cloned the authors' public implementation and packaged the released CVPR checkpoint plus OASIS 3D demo data under `data/downloads/`.
- Added a method wrapper that runs the official `GroupNet3D` inference path and saves reusable artifacts.
- Added a no-registration mean/mode atlas baseline and a method-agnostic evaluator for Dice transfer, folds, centrality, and transform count.
- Added a subgroup atlas construction sweep over two disjoint two-volume OASIS demo groups to exercise MultiMorph's flexible group-size behavior.

## Results

- GPU test job `da9be915-852` completed `scripts/reproduce.sh` successfully and wrote `scoring/scores.json`.
- On the released OASIS 3D demo data, MultiMorph reproduced the paper's core behavior: Dice transfer `0.9065`, folds `0.0`, centrality `1.5085 x 1e-2`, and transform count `4`.
- The no-registration identity mean baseline scored Dice transfer `0.7364`, folds `0.0`, centrality `0.0`, and transform count `0`.
- Paper Table 3 reports MultiMorph OASIS-3 T1-w Dice `0.910`, folds `1.2`, and centrality `1.5 x 1e-2`; the scaled reproduction is numerically close on the proposed method and clearly above the trivial baseline.
- GPU test job `1223f90f-018` completed the expanded suite successfully.
- In the subgroup atlas construction setting, MultiMorph averaged Dice transfer `0.9101`, folds `0.0`, centrality `1.2547 x 1e-2`, and transform count `2` across two two-volume groups. The identity baseline averaged Dice transfer `0.7576`.
- Paper Table 2 reports MultiMorph subgroup Dice transfer `0.904`, folds `1.3`, and centrality `1.4 x 1e-2`; the scaled subgroup reproduction remains numerically plausible and above the trivial baseline.

## Remaining

- Higher milestones would require running more of the full paper matrix: IXI, OASIS-1 ablations, larger OASIS-3 cohorts, and additional baselines.
- The current environment is complete for `core_claim_plus`: the paper's actual released method runs end-to-end and supports the central atlas-construction claim on real 3D MRI data, with an additional subgroup/flexible-size setting.

## Issues

- Full IXI/OASIS-3 reproduction would require much larger public datasets and preprocessing with ANTs/SynthStrip/SynthSeg. The current executable benchmark uses the authors' released real OASIS 3D demo data as a scaled proxy.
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
- Runtime metric: wall-clock construction time is not scored because hardware varies. `transform_count` is included as a machine-independent computation-scale proxy.
