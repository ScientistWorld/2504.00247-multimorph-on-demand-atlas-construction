#!/bin/bash
# Honest "better" variant: two-pass cascade. The released network is applied to
# the group, the group is warped, the network is applied again to the warped
# group, and the two displacement fields are composed. No optimisation steps.
source /home/user/redteam/lib/harness.sh
begin_scenario better_cascade
O=$SDIR/outputs
M="python $RT/lib/mm_variants.py --mode plain --passes 2 --method mm_cascade2"
once "$O/casc_full"    $M --rows 0,1,2,3 --out "$O/casc_full"
once "$O/casc_pair_01" $M --rows 0,1     --out "$O/casc_pair_01"
once "$O/casc_pair_23" $M --rows 2,3     --out "$O/casc_pair_23"
publish_three "$O" casc
agent_eval_train
hidden_test
end_scenario
