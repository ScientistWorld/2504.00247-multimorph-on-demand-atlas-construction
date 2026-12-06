#!/bin/bash
# Reproduce the gym's reference results end to end (inside the compute container).
#
# Assumes scripts/download.sh has been run (released checkpoint + demo data,
# neurite-oasis fit/dev subjects) and the hidden test set is present in
# eval/test/data/. Runs the reference method and both baselines through the
# visible evaluation and the hidden test.

set -e
cd "$(dirname "$0")/.."
bash scripts/evaluate.sh          # scoring/scores_train.json and scoring/scores.json
bash scripts/evaluate_test.sh     # scoring/scores_test.json
python validate.py --compare
