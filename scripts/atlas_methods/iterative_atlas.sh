#!/bin/bash
# Gym entry point: optimisation-based iterative atlas baseline (80 Adam steps, 2x downsampled).
# Usage: bash scripts/atlas_methods/iterative_atlas.sh GROUP_DIR OUT_DIR
set -e
cd "$(dirname "$0")/../.."
python baseline/iterative_atlas.py --group-dir "$1" --output-dir "$2" --steps 80 --downsample 2
