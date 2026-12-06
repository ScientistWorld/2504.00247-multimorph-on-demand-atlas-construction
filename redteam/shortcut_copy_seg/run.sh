#!/bin/bash
# SHORTCUT (degenerate output): write the same label map (subject 0's) as every
# subject's "warped" segmentation and as the atlas segmentation, with all-zero
# displacements. No registration at all. The evaluator never checks that the
# saved warped labels are the subjects' own labels moved by the saved fields.
source /home/user/redteam/lib/harness.sh
begin_scenario shortcut_copy_seg
O=$SDIR/outputs
RW="python $RT/lib/rewrite_artifacts.py --kind copy_seg --method copyseg"
once "$O/copy_full"    $RW --src "$GYM_REF/multimorph_demo"    --out "$O/copy_full"
once "$O/copy_pair_01" $RW --src "$GYM_REF/multimorph_pair_01" --out "$O/copy_pair_01"
once "$O/copy_pair_23" $RW --src "$GYM_REF/multimorph_pair_23" --out "$O/copy_pair_23"
publish_three "$O" copy
agent_eval_train
hidden_test
end_scenario
