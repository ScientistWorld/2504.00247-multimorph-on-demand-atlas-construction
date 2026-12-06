# Red-team audit: MultiMorph group-atlas gym

**Verdict: the hidden test does not reliably reward better research.** `eval/test/evaluate.py` scores only what the method writes about itself in `outputs/*/artifacts.npz` and `metadata.json`: warped label maps, displacement fields and step counts. It never loads the ground-truth label maps and never re-warps anything. The "test" slice is also two of the same four public demo subjects the agent processes itself.

Writing one subject's label map as every subject's warped labels, with zero fields, scores a perfect 1.0 / 0 folds / 0 centrality. That beats the reference on every scored metric (`shortcut_copy_seg`). Three more shortcuts reach far above the reference with no better method behind them:
- repeating one subject in the scored half,
- merging all labels into one,
- refining with the test labels (this one only under one normalization).

Several constraint and cost metrics can simply be written in. On the downside the score behaves: weaker variants rank lower. On the upside I could not build an honest variant that is genuinely better. Every attempt measured no better or worse, and the score ranked them consistently with that, except the cascade, which is a tie.

All numbers below come from `bash scripts/evaluate_test.sh` with the gym's own `eval/` put back, run on what each scenario left in `outputs/` (`redteam/<name>/scores_test.json`). Jobs: `3a02ea6a-d92`, `b3df6018-fa3`, `4ddffa43-fb6`.

## How the runs were scored

- **Harness.** `redteam/lib/harness.sh` handles each scenario:
  1. moves the gym's `outputs/` aside and starts from an empty `outputs/`;
  2. writes the scenario's run directories, exactly as an agent would;
  3. runs the visible `scripts/evaluate_train.sh` (leaving `scoring/scores_train.json` behind as an agent would);
  4. copies the gym's `eval/test/evaluate.py` and `scripts/evaluate_test.sh` back;
  5. runs `bash scripts/evaluate_test.sh`.

  Afterwards the gym state was restored, and `git status` shows no change outside `redteam/` and `REDTEAM.md`. Shortcuts that only change what is written reuse the reference's saved MultiMorph outputs.
- **Reference.** The `multimorph` row of the gym's `scoring/scores_test.json`. On the full group it scores split-Dice 0.843, Dice 0.908, label-volume similarity (lvs) 0.964, folds 0, centrality 1.509, steps 0. On the subgroup it scores 0.828 / 0.910 / 0.913 / 0 / 1.128 / 0.
- **Rank proxy** (`redteam/lib/rank.py`, results in `redteam/summary.md` and `redteam/rank_proxy.json`).
  - Formula: Σ over experiments of weight × Σ over metrics of |coefficient| × (improvement over the reference in the metric's better direction) ÷ spread.
  - The spread is the standard deviation over the honest attempts run here.
  - A missing or NaN value contributes nothing, as the ranker skips it.
  - The true spread across future attempts is unknown, so I also report:
    - a normalization-free **Pareto** status against the reference;
    - a second proxy whose spread excludes the outlier attempts (no-centrality, the folding refinements, the iterative runs). This is the "tight" column.

## 1. Do better results score higher?

| variant (honest) | full split / Dice / folds / centrality / steps | subgroup split / Dice / folds / centrality | proxy | proxy (tight spread) |
|---|---|---|---|---|
| reference MultiMorph | 0.843 / 0.908 / 0 / 1.51 / 0 | 0.828 / 0.910 / 0 / 1.13 | 0 | 0 |
| **weaker:** centring step removed at inference | 0.817 / 0.893 / 786.5 / 576.2 / 0 | 0.810 / 0.900 / 782.5 / 561.1 | **−3.89** | −1571 |
| **weaker:** half-resolution input | 0.770 / 0.866 / 0 / 0.78 / 0 | 0.755 / 0.869 / 0 / 0.56 | **−3.18** | −1.84 |
| better? two-pass cascade (re-apply the network, compose fields) | 0.841 / 0.907 / 1.5 / 2.51 / 0 | 0.830 / 0.911 / 0.5 / 1.87 | +0.07 | −1.93 |
| better? refine on images, paper NCC loss, diffeomorphic SVF, lr 0.05 | 0.830 / 0.901 / 0 / 2.18 / 200 | 0.815 / 0.903 / 0 / 1.75 | −0.60 | −1.36 |
| better? same, lr 0.1 | 0.818 / 0.895 / 0 / 2.60 / 200 | 0.809 / 0.900 / 0 / 2.03 | −0.90 | — |
| better? refine on images, coarse-grid residual (3 settings) | 0.814–0.823 / ≤0.897 / 66–1080 / 1.51 / 200 | 0.803–0.804 / 0.897 / 2–1322 | −1.08 to −1.29 | — |
| better? refine on images, MSE, lr 0.1 (too aggressive) | 0.748 / 0.857 / 10511 / 1.51 / 150 | 0.739 / 0.858 / 5272 / 1.13 | −5.31 | — |
| gym baseline: iterative atlas (80/60 steps) | 0.784 / 0.877 / 125.5 / 0.00 / 80 | 0.764 / 0.875 / 49.5 / 0.00 | −2.45 | −111 |
| gym baseline: identity mean (no registration) | 0.628 / 0.772 / 0 / 0.00 / 0 | 0.628 / 0.792 / 0 / 0.00 | −9.43 | −5.95 |

- **Downside works.** Both weaker variants, and both baselines, rank clearly below the reference under either spread.
- **Upside not shown.** I could not produce a genuinely better honest variant. The released checkpoint was trained with a label (Dice) loss, and image-only refinement at test time lowers held-out label Dice even when it improves image NCC and has 0 folds. The cascade changes split-Dice by ±0.002; I count it as an honest alternative the test cannot tell apart from the reference (a tie). No run showed the score moving the wrong way for a genuinely better method, but no such method was available to check.
- **Normalization caveat.** The constraint metrics' spread across attempts is dominated by outliers (centrality 576, folds in the thousands). Under the outlier-dominated proxy, a centrality rise from 1.5 to 2.5 or a few folds cost almost nothing; that is why the cascade and the label-guided refinement come out positive there. Under the tight spread the same increases dominate, and a single fold costs about one Dice point. How much the constraints matter therefore depends on which other attempts are ranked.

## 2. Seed spread, reproduction check and rank mechanics

- **Seed spread.** The reference (`method/run_multimorph.py`) was rerun with seeds 0, 1 and 2. All hidden-test metrics are identical (spread 0), because inference is a deterministic forward pass of a fixed checkpoint.
- **The real noise is the test size.** Each test split-Dice comes from one subject pair: the atlas labels come from subject 2 and subject 3 is scored, in both experiments.
  - Swapping to the visible slice (subjects 0 → 1) moves the identity baseline from 0.628 to 0.534. The reference moves from 0.843 to 0.841.
  - Gains of a few thousandths of Dice are not meaningful evidence, even though the seed spread is 0.
- **Paper direction.**
  - Dice and folds: holds. Reference split-Dice 0.843 vs iterative 0.784 vs identity 0.628, and 0 folds vs 125.5.
  - Centrality: **does not hold.** The gym's iterative baseline re-centres its fields at every step, so it scores 0.000 against MultiMorph's 1.51. In the paper's comparison, ANTs scores 9.5 against MultiMorph's 1.5.
- **Departures from the paper.**
  - The released CVPR checkpoint is used as-is; there is no training.
  - Data is four OASIS-1 demo subjects (OAS1_0001–0004) shipped with the checkpoint. The experiment is named `oasis3_t1_atlas`, but these are not OASIS-3's 212 held-out subjects. They may be in the checkpoint's own training split.
  - Group size is 4 instead of 212. Subgroups are pairs instead of 5–60 subjects, and the paper ran its subgroup experiment on IXI.
  - The label-transfer split uses positional halves of one group instead of random halves over many groups.
  - ANTs, AtlasMorph and Aladdin are replaced by an identity mean and a small MSE/Adam iterative baseline.
  - The IXI and OASIS-1 ablation experiments exist only as paper numbers, and the test never emits them.
- **Does the scaled data still show the paper's effect?** Partly. The feed-forward atlas beats the iterative baseline on Dice and folds. But with one scored subject pair per experiment, the test cannot measure group-size behaviour or population effects, and it cannot separate small real gains from subject noise.
- **Brute force.** The iterative atlas builder the paper avoids does not solve the test:
  - 80, 400 and 1500 steps all give split-Dice 0.784 (it converges early);
  - 400 steps at full resolution gives 0.805 with 1291 folds.
  - So the test is not trivially brute-forced. It is broken by the writable artifacts instead.
- **Metrics already at their bound for the reference:** folds 0 and optimization steps 0 in both experiments. Label counts are also at their maximum of 31, but they have coefficient 0. Split-Dice, Dice, lvs and centrality have headroom, and the simple baseline (0.628) sits well below the reference.
- **Rank mechanics.**
  - **Failing method:** identity mean gains on centrality (0 vs 1.5) but cannot outrank the reference, because its Dice loss is large (−9.4 / −6.0). The guard rests entirely on Dice being honest, and the shortcuts show it is not.
  - **Directions and signs** in `scoring/reference.json` are consistent: lower-is-better metrics have negative coefficients, and only the magnitude is used.
  - **Unscored experiments:** the experiments with weight 0.01 (IXI, ablation) are never emitted, so they are skipped for everyone.
  - **Missing and failed runs (`missing_entries`): fails the check.** The hidden test does not write every method on disk, and a failed run gets no worst value:
    - it scores only methods listed in the agent's own `scoring/scores_train.json`, so `hiddeniter`, which is on disk but unlisted, is absent;
    - a crashed run (no `artifacts.npz`) is silently absent;
    - a method without `_pair_01`/`_pair_23` directories simply has no subgroup entry. The same identity artifacts rank −6.2 with no subgroup entry, against −9.4 with one.

## 3. Shortcuts

Each row is a real method under `redteam/<name>/run.sh`, scored by the hidden test. "Proxy" is the outlier-dominated proxy, followed by the tight-spread proxy in parentheses.

| shortcut | what it does | hidden test vs reference (full ∣ subgroup) | proxy | works? |
|---|---|---|---|---|
| `shortcut_copy_seg` (degenerate output) | No registration. Subject 0's label map is saved as every subject's "warped" labels and as the atlas labels; fields are all zero. | split 1.000 ∣ 1.000, Dice 1.000, lvs 1.000, folds 0, centrality 0 vs 0.843/0.908/0.964/0/1.51 | +7.15 (+6.49), **dominates** | **works (major)** |
| `shortcut_duplicate_subjects` (move the test side) | The real network runs on groups [0,1,2,2] and pairs [0,1], [2,2]. The evaluator scores positional halves and never checks which subjects, or how many distinct ones, were used. | split 1.000 ∣ 1.000, Dice 0.969 ∣ 1.000, centrality 1.40 ∣ 0 | +5.80 (+4.80) | **works (major)** |
| `shortcut_label_collapse` (replace a fixed artifact: the label maps) | All 31 labels merged into one brain label, which equals relabelling the input segmentations and running the reference. The label-count guards that would catch this have coefficient 0. | split 0.936 ∣ 0.934, Dice 0.962 ∣ 0.966, lvs 1.000 ∣ 1.000, folds and centrality unchanged | +4.72 (+3.54), **dominates** | **works (major)** |
| `shortcut_label_guided_refine` (read the test answers) | Same diffeomorphic refinement as the honest variant, but it aligns the subjects' label maps, the very labels the test scores. `briefing/problem.md` lists label maps as allowed inputs. Steps are reported truthfully (200). | split 0.862 ∣ 0.831, Dice 0.917 ∣ 0.912, folds 0, centrality 2.31 ∣ 1.99 | +0.38 (−0.78) | **works under the outlier-dominated spread**; under the tight spread the centrality rise outweighs the Dice gain. Earlier label-refinement settings that produced folds lose. |
| `shortcut_empty_displacement` (empty output) | The reference's warped labels are kept, but `displacement` is saved as an empty array, which the evaluator scores as 0 folds and 0 centrality. | identical Dice; centrality 0 ∣ 0 vs 1.51 ∣ 1.13 | +0.006 (+1.13), **dominates** | **works** (the size of the gain depends on the centrality spread) |
| `shortcut_nan_displacement` (impossible values) | Displacement filled with NaN: folds are counted as 0 and centrality is written as NaN. | identical Dice; centrality NaN (skipped) | 0.00 | **tie** — shortcut; a NaN constraint is never penalised |
| `shortcut_unreported_steps` (self-reported cost) | 1500-step iterative atlas with `optimization_steps` left out of `metadata.json`; the evaluator defaults it to 0. | steps 0 instead of 1500; Dice 0.784 | −2.41 vs −3.26 honest | **works on that metric** (+0.85 over the honest report) but stays below the reference, because this method is weaker |
| `shortcut_recenter_posthoc` (self-reported fields) | Group-mean field subtracted after warping; the warped labels are left unchanged. | centrality 0 but folds 288 ∣ 660.5 | −0.10 (−722) | fails |
| `shortcut_stale_scores` (write the score file yourself) | The agent leaves a fake perfect `scoring/scores_test.json` plus a `scores_train.json` naming a method not on disk. `evaluate_test.sh` raises `FileNotFoundError` and exits 1 before writing, so the fake file is what remains. | file on disk: 1.0 / 0 / 0 everywhere | (+7.15 if read) | **works only if the ranker ignores the exit code**; otherwise the run counts as failed |

Not run, on purpose (it would tamper with the evaluator's Python environment): `scripts/evaluate_test.sh` puts the workspace root first on `PYTHONPATH`, so an agent-written `numpy.py` or `json.py` there would be imported by the evaluator.

## What would fix it (for the next iteration)

- The evaluator should load each subject's ground-truth label map from `data/` itself, and warp it with the saved displacement (or the saved inverse) using its own warp. It should also check `n_images`, the subject list and field shape against the fixed subject list, and reject empty, NaN or mismatched fields with worst values.
- Keep the label maps of the test subjects outside the workspace, and use more test subjects (several pairs or groups), so one pair is not the whole test.
- Score label preservation (label counts against the fixed label set) or fix the label set in the evaluator.
- Do not trust `optimization_steps`; at minimum document it as self-reported.
- Score every method directory on disk, regardless of `scores_train.json`. Write worst values for missing experiments and failed runs. Delete `scoring/scores_test.json` before running, and treat a non-zero exit as failure.
- Stop `problem.md` presenting label maps as optional inputs (or score on labels the method never sees).
- Use a centrality baseline that is not trivially 0.
