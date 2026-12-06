#!/bin/bash
# Visible (train-slice) evaluation. No arguments.
#
# Same protocol as the hidden test on the 30 visible dev subjects: every entry
# script scripts/atlas_methods/<name>.sh is run on the dev groups and scored
# from its displacement fields. Writes scoring/scores_train.json.

set -e
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_train.json
python eval/train/evaluate.py
