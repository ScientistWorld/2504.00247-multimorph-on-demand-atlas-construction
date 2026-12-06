#!/bin/bash
# The gym's own baselines (identity mean, iterative atlas) and the reference
# MultiMorph outputs, all reused from the gym's outputs/, through the hidden test.
# Checks: reference beats baselines; a method failing the task (identity: no
# registration) cannot outrank the reference through its constraint metrics.
source /home/user/redteam/lib/harness.sh
begin_scenario gym_baselines
for d in identity_baseline identity_pair_01 identity_pair_23 \
         iterative_baseline iterative_pair_01 iterative_pair_23 \
         multimorph_demo multimorph_pair_01 multimorph_pair_23; do
  publish_run "$GYM_REF/$d" "$d"
done
agent_eval_train
hidden_test
end_scenario
