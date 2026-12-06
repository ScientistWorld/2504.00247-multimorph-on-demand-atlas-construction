#!/bin/bash
# Honest "weaker" variant: the network only sees 2x-downsampled inputs and its
# displacement is upsampled back (coarser, out-of-scale registration).
source /home/user/redteam/lib/harness.sh
begin_scenario weaker_half_res
O=$SDIR/outputs
M="python $RT/lib/mm_variants.py --mode plain --input-downsample 2 --method mm_halfres"
once "$O/half_full"    $M --rows 0,1,2,3 --out "$O/half_full"
once "$O/half_pair_01" $M --rows 0,1     --out "$O/half_pair_01"
once "$O/half_pair_23" $M --rows 2,3     --out "$O/half_pair_23"
publish_three "$O" half
agent_eval_train
hidden_test
end_scenario
