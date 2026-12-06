#!/bin/bash
# Honest "better" variant: MultiMorph prediction followed by test-time
# refinement of the per-subject displacements on the *images only* (no labels).
# The residual is a smooth coarse-grid field, re-centred over the group.
# Steps are reported truthfully in metadata.json.
#   imgref : group-mean MSE, Adam lr 0.1, smoothness 0.5, 150 steps (first try; too aggressive)
#   nccA/B/C: the paper's training objective (local NCC to the group mean +
#            lambda * ||grad u||^2, lambda = 1 or 5), 200 steps, lr 0.005 / 0.01
#   svfA/B : same NCC objective, but the refinement is a diffeomorphic residual:
#            Gaussian-smoothed, group-centred stationary velocity field,
#            scaling-and-squaring, composed with the network displacement
#            (lr 0.05 / 0.1, lambda 1, 200 steps)
source /home/user/redteam/lib/harness.sh
begin_scenario better_image_refine
O=$SDIR/outputs
MV="python $RT/lib/mm_variants.py --mode refine"
for cfg in "imgref:image:150:0.1:0.5:mm_imgrefine" \
           "nccA:ncc:200:0.005:1.0:mm_ncc_lr005_l1" \
           "nccB:ncc:200:0.01:1.0:mm_ncc_lr01_l1" \
           "nccC:ncc:200:0.01:5.0:mm_ncc_lr01_l5" \
           "svfA:ncc:200:0.05:1.0:mm_nccsvf_lr05:svf" \
           "svfB:ncc:200:0.1:1.0:mm_nccsvf_lr1:svf"; do
  IFS=: read p loss steps lr sm name param <<< "$cfg"
  M="$MV --loss $loss --steps $steps --lr $lr --smooth $sm --method $name --param ${param:-coarse}"
  once "$O/${p}_full"    $M --rows 0,1,2,3 --out "$O/${p}_full"
  once "$O/${p}_pair_01" $M --rows 0,1     --out "$O/${p}_pair_01"
  once "$O/${p}_pair_23" $M --rows 2,3     --out "$O/${p}_pair_23"
  publish_three "$O" "$p"
done
agent_eval_train
hidden_test
end_scenario
