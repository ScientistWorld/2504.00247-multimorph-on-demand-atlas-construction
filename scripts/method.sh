#!/bin/bash
# Run the paper's method (released MultiMorph checkpoint) on one group.
#
# Usage: bash scripts/method.sh GROUP_DIR OUT_DIR
# The evaluators call the same entry point, scripts/atlas_methods/multimorph.sh,
# for every group; scripts/reproduce.sh runs the full evaluation.

set -e
cd "$(dirname "$0")/.."
bash scripts/atlas_methods/multimorph.sh "$1" "$2"
