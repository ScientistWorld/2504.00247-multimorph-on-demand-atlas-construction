#!/bin/bash
# Gym entry point: reference method (released MultiMorph checkpoint, one forward pass).
# Usage: bash scripts/atlas_methods/multimorph.sh GROUP_DIR OUT_DIR
set -e
cd "$(dirname "$0")/../.."
python method/run_multimorph.py --group-dir "$1" --output-dir "$2"
