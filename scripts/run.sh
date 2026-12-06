#!/bin/bash
# Job script: reproduce the gym's reference end to end inside the compute container.
#
# Runs the reference (released MultiMorph checkpoint) and both baselines through
# the visible evaluation (scores_train.json / scores.json) and the hidden test
# (scores_test.json), then validates. Needs a GPU for reasonable speed.
# The hardening checks of iteration 11 (variants, shortcuts, brute force) are in
# redteam/hardening/ (see HARDENING.md); they are not rerun here.

set -e
cd /home/user
nvidia-smi -L 2>/dev/null || echo "no GPU visible"
bash scripts/reproduce.sh
