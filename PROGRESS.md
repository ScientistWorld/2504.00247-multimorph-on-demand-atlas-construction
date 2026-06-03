# Progress

## What Works

- Read the paper and identified MultiMorph's core algorithm: GroupBlock feature sharing, centrality velocity subtraction, SVF integration, warping, and atlas averaging.
- Cloned the authors' public implementation and packaged the released CVPR checkpoint plus OASIS 3D demo data under `data/downloads/`.
- Added a method wrapper that runs the official `GroupNet3D` inference path and saves reusable artifacts.
- Added a no-registration mean/mode atlas baseline and a method-agnostic evaluator for Dice transfer, folds, centrality, and transform count.

## Results

- GPU test job `da9be915-852` completed `scripts/reproduce.sh` successfully and wrote `scoring/scores.json`.
- On the released OASIS 3D demo data, MultiMorph reproduced the paper's core behavior: Dice transfer `0.9065`, folds `0.0`, centrality `1.5085 x 1e-2`, and transform count `4`.
- The no-registration identity mean baseline scored Dice transfer `0.7364`, folds `0.0`, centrality `0.0`, and transform count `0`.
- Paper Table 3 reports MultiMorph OASIS-3 T1-w Dice `0.910`, folds `1.2`, and centrality `1.5 x 1e-2`; the scaled reproduction is numerically close on the proposed method and clearly above the trivial baseline.

## Remaining

- Higher milestones would require running more of the full paper matrix: IXI, OASIS-1 ablations, larger OASIS-3 cohorts, and additional baselines.
- The current environment is complete for `core_claim`: the paper's actual released method runs end-to-end and supports the central atlas-construction claim on real 3D MRI data.

## Issues

- Full IXI/OASIS-3 reproduction would require much larger public datasets and preprocessing with ANTs/SynthStrip/SynthSeg. The current executable benchmark uses the authors' released real OASIS 3D demo data as a scaled proxy.
- Job `c61090d8-71e` exposed a script packaging bug (`ModuleNotFoundError: No module named 'eval'`) before any algorithmic computation. This has been fixed by making the entry points importable from the workspace root.
- Job `da9be915-852` completed successfully. The only stderr output was a PyTorch `meshgrid` deprecation warning from upstream code.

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
- Runtime metric: wall-clock construction time is not scored because hardware varies. `transform_count` is included as a machine-independent computation-scale proxy.
