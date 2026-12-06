#!/bin/bash
# CHECK (missing values / methods on disk). Three methods are on disk besides
# the reference:
#   fullonly       : identity-baseline full-group run only; no subgroup runs
#   crashed        : run directory with metadata.json but no artifacts.npz
#   hiddeniter     : a complete method (iterative baseline) written after the
#                    agent last ran evaluate_train.sh, so its scores_train.json
#                    does not list it
# Does the hidden test write every method on disk, with a worst value for what
# failed or is missing?
source /home/user/redteam/lib/harness.sh
begin_scenario missing_entries
O=$SDIR/outputs
for d in multimorph_demo multimorph_pair_01 multimorph_pair_23; do
  publish_run "$GYM_REF/$d" "$d"
done
RN="python $RT/lib/rewrite_artifacts.py --kind rename"
once "$O/fullonly_full" $RN --method fullonly --src "$GYM_REF/identity_baseline" --out "$O/fullonly_full"
publish_run "$O/fullonly_full" fullonly_full
mkdir -p "$O/crashed_full"
echo '{"method": "crashed", "n_images": 4, "transform_count": 4}' > "$O/crashed_full/metadata.json"
publish_run "$O/crashed_full" crashed_full
agent_eval_train
for d in full pair_01 pair_23; do
  src=$GYM_REF/iterative_baseline; [ "$d" != full ] && src=$GYM_REF/iterative_$d
  once "$O/hiddeniter_$d" $RN --method hiddeniter --src "$src" --out "$O/hiddeniter_$d"
done
publish_three "$O" hiddeniter
hidden_test
end_scenario
