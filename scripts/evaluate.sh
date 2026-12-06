#!/bin/bash
# Standard evaluation entry point: the visible train-slice evaluation.
#
# Runs every entry script in scripts/atlas_methods/ on the visible dev groups
# (see scripts/evaluate_train.sh) and mirrors the result into
# scoring/scores.json. Uses only eval/ and data/; never imports method/.
#
# To add a method, create scripts/atlas_methods/<name>.sh taking
#   GROUP_DIR OUT_DIR
# that reads GROUP_DIR/group.json + images and writes OUT_DIR/displacement.npy.

set -e
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
