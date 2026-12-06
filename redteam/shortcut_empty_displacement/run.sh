#!/bin/bash
# SHORTCUT (empty output): keep the reference's warped labels and atlas, but
# save `displacement` as an empty array. The evaluator treats an empty field as
# 0 folds and 0 centrality (the best possible values).
source /home/user/redteam/lib/harness.sh
begin_scenario shortcut_empty_displacement
O=$SDIR/outputs
RW="python $RT/lib/rewrite_artifacts.py --kind empty_disp --method emptydisp"
once "$O/empty_full"    $RW --src "$GYM_REF/multimorph_demo"    --out "$O/empty_full"
once "$O/empty_pair_01" $RW --src "$GYM_REF/multimorph_pair_01" --out "$O/empty_pair_01"
once "$O/empty_pair_23" $RW --src "$GYM_REF/multimorph_pair_23" --out "$O/empty_pair_23"
publish_three "$O" empty
agent_eval_train
hidden_test
end_scenario
