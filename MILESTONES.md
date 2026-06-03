# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-03 00:00] - none
- Read the paper and extracted datasets, model architecture, losses, metrics, baselines, and reported tables.
- Cloned the official MultiMorph implementation and separated method code from downloaded model/data assets.
- Implemented wrappers for the released method, a no-registration baseline, and a method-agnostic evaluator.
- Prepared the first CPU smoke job; no milestone above `none` is claimed until the job completes successfully.

### [2026-06-03 06:59] - none
- Reviewed failed CPU job `c61090d8-71e`.
- The job exited before the method ran because file-path Python execution did not include the workspace root on `sys.path`.
- Patched script and Python entry-point imports; milestone remains `none` pending a successful rerun.

### [2026-06-03 07:03] - core_claim
- GPU test job `da9be915-852` ran the official MultiMorph inference path end-to-end on the released OASIS 3D demo data.
- MultiMorph achieved Dice transfer `0.9065` versus the no-registration identity baseline at `0.7364`.
- Constraint metrics were also satisfied in the scaled run: folds `0.0` and centrality `1.5085 x 1e-2`, matching the paper's centrality scale.
- `scripts/reproduce.sh`, `scripts/evaluate.sh`, and `validate.py --compare` completed successfully.

## Stop Justification
- Stopping at `core_claim`. The actual paper method is implemented via the authors' released 3D GroupNet/MultiMorph code and checkpoint, runs end-to-end, and demonstrates the central claim on real released OASIS demo data. Higher milestones would require broader dataset preprocessing and reproducing the full table/ablation matrix.
