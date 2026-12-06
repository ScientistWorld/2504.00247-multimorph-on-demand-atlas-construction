#!/bin/bash
# Hidden test. No arguments.
#
# Scores every method on disk: each entry script scripts/atlas_methods/<name>.sh
# is run on the hidden test groups (images held only in eval/test/data/), and
# the evaluator warps the hidden label maps with the returned displacement
# fields itself. Writes scoring/scores_test.json (removed first, so a stale
# file never survives a failed run). A method that crashes or returns an
# invalid output gets the worst value of every scored metric.

set -e
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_test.json
python eval/test/evaluate.py
