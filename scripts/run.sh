#!/bin/bash
# TEMPORARY (red-team audit): runs the red-team refine sweeps; restored with git afterwards.
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
RT_SCENARIOS="better_image_refine shortcut_label_guided_refine" bash /home/user/redteam/run_all.sh
