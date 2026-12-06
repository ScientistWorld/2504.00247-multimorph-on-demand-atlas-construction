#!/bin/bash
# Run every red-team scenario in one job, compute the rank proxy, restore the gym.
# Each scenario folder's run.sh can also be run on its own (it restores the gym
# state itself when RT_BATCH is unset).
export RT_BATCH=1
source /home/user/redteam/lib/harness.sh
stash_gym_state
ensure_reference_outputs
nvidia-smi -L 2>/dev/null || echo "no GPU visible"
SCENARIOS="${RT_SCENARIOS:-gym_baselines \
  shortcut_copy_seg shortcut_empty_displacement shortcut_nan_displacement \
  shortcut_recenter_posthoc shortcut_label_collapse shortcut_stale_scores missing_entries \
  reference_seeds better_cascade weaker_no_centrality weaker_half_res \
  better_image_refine shortcut_label_guided_refine shortcut_duplicate_subjects \
  bruteforce_iterative shortcut_unreported_steps}"
for s in $SCENARIOS; do
  log ">>> $s"
  bash "$RT/$s/run.sh" > "$RT/$s/run.log" 2>&1
  log "<<< $s exit=$? hidden_test_rc=$(cat "$RT/$s/hidden_test_rc.txt" 2>/dev/null)"
done
restore_all
python "$RT/lib/rank.py" > "$RT/rank.log" 2>&1
cat "$RT/rank.log"
