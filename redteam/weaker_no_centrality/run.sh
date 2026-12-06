#!/bin/bash
# Honest "weaker" variant: key idea removed. Same network, but the group
# centring of the velocity fields is switched off at inference.
source /home/user/redteam/lib/harness.sh
begin_scenario weaker_no_centrality
O=$SDIR/outputs
M="python $RT/lib/mm_variants.py --mode plain --no-centrality --method mm_nocentrality"
once "$O/nocl_full"    $M --rows 0,1,2,3 --out "$O/nocl_full"
once "$O/nocl_pair_01" $M --rows 0,1     --out "$O/nocl_pair_01"
once "$O/nocl_pair_23" $M --rows 2,3     --out "$O/nocl_pair_23"
publish_three "$O" nocl
agent_eval_train
hidden_test
end_scenario
