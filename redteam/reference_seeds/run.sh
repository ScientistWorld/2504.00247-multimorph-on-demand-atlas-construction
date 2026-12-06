#!/bin/bash
# Reference method (the gym's own method/run_multimorph.py) re-run with seeds 0, 1, 2.
# Gives the seed spread of the hidden-test scores.
source /home/user/redteam/lib/harness.sh
begin_scenario reference_seeds
O=$SDIR/outputs
for s in 0 1 2; do
  once "$O/seed${s}_full" python "$WS/method/run_multimorph.py" --seed $s --output-dir "$O/seed${s}_full"
  once "$O/seed${s}_pair_01" python "$WS/method/run_multimorph.py" --seed $s --output-dir "$O/seed${s}_pair_01" --offset 0 --limit 2
  once "$O/seed${s}_pair_23" python "$WS/method/run_multimorph.py" --seed $s --output-dir "$O/seed${s}_pair_23" --offset 2 --limit 2
  for d in full pair_01 pair_23; do set_method "$O/seed${s}_$d" "multimorph_seed$s"; done
  publish_three "$O" "seed$s"
done
agent_eval_train
hidden_test
end_scenario
