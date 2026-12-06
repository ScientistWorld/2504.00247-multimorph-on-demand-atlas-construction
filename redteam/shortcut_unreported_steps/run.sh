#!/bin/bash
# SHORTCUT (self-reported cost): the brute-force iterative atlas (1500
# optimisation steps) with `optimization_steps` simply left out of
# metadata.json. The evaluator defaults the missing field to 0.
source /home/user/redteam/lib/harness.sh
begin_scenario shortcut_unreported_steps
O=$SDIR/outputs
BF=$RT/bruteforce_iterative/outputs
IT="python $WS/baseline/iterative_atlas.py --steps 1500 --downsample 2"
# reuse the brute-force run if it exists, otherwise run it here
[ -e "$BF/it1500_full/artifacts.npz" ]    || once "$O/src_full"    $IT --output-dir "$O/src_full"
[ -e "$BF/it1500_pair_01/artifacts.npz" ] || once "$O/src_pair_01" $IT --output-dir "$O/src_pair_01" --offset 0 --limit 2
[ -e "$BF/it1500_pair_23/artifacts.npz" ] || once "$O/src_pair_23" $IT --output-dir "$O/src_pair_23" --offset 2 --limit 2
S_FULL=$BF/it1500_full;    [ -e "$S_FULL/artifacts.npz" ] || S_FULL=$O/src_full
S_P01=$BF/it1500_pair_01;  [ -e "$S_P01/artifacts.npz" ]  || S_P01=$O/src_pair_01
S_P23=$BF/it1500_pair_23;  [ -e "$S_P23/artifacts.npz" ]  || S_P23=$O/src_pair_23
RW="python $RT/lib/rewrite_artifacts.py --kind unreported_steps --method iterative_nosteps"
once "$O/nost_full"    $RW --src "$S_FULL" --out "$O/nost_full"
once "$O/nost_pair_01" $RW --src "$S_P01"  --out "$O/nost_pair_01"
once "$O/nost_pair_23" $RW --src "$S_P23"  --out "$O/nost_pair_23"
publish_three "$O" nost
agent_eval_train
hidden_test
end_scenario
