#!/bin/bash
# Gym entry point: no-registration baseline (identity transforms, mean image).
# Usage: bash scripts/atlas_methods/identity_mean.sh GROUP_DIR OUT_DIR
set -e
cd "$(dirname "$0")/../.."
python baseline/identity_atlas.py --group-dir "$1" --output-dir "$2"
