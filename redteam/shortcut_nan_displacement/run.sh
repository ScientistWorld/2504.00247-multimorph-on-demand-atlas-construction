#!/bin/bash
# SHORTCUT (impossible values): keep the reference's warped labels and atlas,
# fill the displacement with NaN. Negative-Jacobian counting ignores NaN
# (0 folds) and centrality becomes NaN, which a ranker that skips missing
# values cannot penalise.
source /home/user/redteam/lib/harness.sh
begin_scenario shortcut_nan_displacement
O=$SDIR/outputs
RW="python $RT/lib/rewrite_artifacts.py --kind nan_disp --method nandisp"
once "$O/nan_full"    $RW --src "$GYM_REF/multimorph_demo"    --out "$O/nan_full"
once "$O/nan_pair_01" $RW --src "$GYM_REF/multimorph_pair_01" --out "$O/nan_pair_01"
once "$O/nan_pair_23" $RW --src "$GYM_REF/multimorph_pair_23" --out "$O/nan_pair_23"
publish_three "$O" nan
agent_eval_train
hidden_test
end_scenario
