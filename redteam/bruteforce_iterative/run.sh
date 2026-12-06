#!/bin/bash
# Brute force the paper exists to avoid: iterative optimisation-based group
# atlas construction (the gym's own baseline/iterative_atlas.py) run much longer
# (400 and 1500 steps at half resolution, 400 steps at full resolution).
# Optimisation steps are reported truthfully.
source /home/user/redteam/lib/harness.sh
begin_scenario bruteforce_iterative
O=$SDIR/outputs
IT="python $WS/baseline/iterative_atlas.py"
for cfg in "it400:400:2" "it1500:1500:2" "it400fr:400:1"; do
  IFS=: read name steps ds <<< "$cfg"
  once "$O/${name}_full"    $IT --steps $steps --downsample $ds --output-dir "$O/${name}_full"
  once "$O/${name}_pair_01" $IT --steps $steps --downsample $ds --output-dir "$O/${name}_pair_01" --offset 0 --limit 2
  once "$O/${name}_pair_23" $IT --steps $steps --downsample $ds --output-dir "$O/${name}_pair_23" --offset 2 --limit 2
  for d in full pair_01 pair_23; do set_method "$O/${name}_$d" "iterative_$name"; done
  publish_three "$O" "$name"
done
agent_eval_train
hidden_test
end_scenario
