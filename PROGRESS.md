# Progress

## What Works

- Read the paper and identified MultiMorph's core algorithm: GroupBlock feature sharing, centrality velocity subtraction, SVF integration, warping, and atlas averaging.
- Cloned the authors' public implementation and packaged the released CVPR checkpoint plus OASIS 3D demo data under `data/downloads/`.
- Added a method wrapper that runs the official `GroupNet3D` inference path and saves reusable artifacts.
- Added a no-registration mean/mode atlas baseline and a method-agnostic evaluator for Dice transfer, folds, centrality, and transform count.

## Results

- No reproduced scores yet. CPU job `c61090d8-71e` failed before method execution because Python entry points launched by file path could not import the workspace `eval` package.
- Patched the Python entry points and scripts to put `/home/user` on `PYTHONPATH`; the next submitted CPU job will rerun `scripts/reproduce.sh` and write `scoring/scores.json`.

## Remaining

- Run the first end-to-end job.
- Inspect `scoring/scores.json` and compare against the paper's reported OASIS-3 T1-w metrics.
- If the method runs but the scaled demo does not show an advantage over the identity baseline, diagnose preprocessing and metric details before claiming `core_claim`.

## Issues

- Full IXI/OASIS-3 reproduction would require much larger public datasets and preprocessing with ANTs/SynthStrip/SynthSeg. The current executable benchmark uses the authors' released real OASIS 3D demo data as a scaled proxy.
- Job `c61090d8-71e` exposed a script packaging bug (`ModuleNotFoundError: No module named 'eval'`) before any algorithmic computation. This has been fixed by making the entry points importable from the workspace root.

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

- Scale/data: the paper's primary experiments use hundreds of IXI and OASIS-3 volumes. This initial runnable reproduction uses the public release's four 3D OASIS demo volumes because they ship with the authors' checkpoint and can be evaluated quickly. The algorithm itself is not replaced.
- Runtime metric: wall-clock construction time is not scored because hardware varies. `transform_count` is included as a machine-independent computation-scale proxy.
