#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

python method/run_multimorph.py \
  --release-root data/downloads/oasis3d_demo \
  --csv-path data/downloads/oasis3d_demo/data/oasis_3d_data/metadata.csv \
  --model-path data/downloads/oasis3d_demo/models/model_cvpr.pt \
  --output-dir outputs/multimorph_demo

python method/run_multimorph.py \
  --release-root data/downloads/oasis3d_demo \
  --csv-path data/downloads/oasis3d_demo/data/oasis_3d_data/metadata.csv \
  --model-path data/downloads/oasis3d_demo/models/model_cvpr.pt \
  --output-dir outputs/multimorph_pair_01 \
  --offset 0 \
  --limit 2

python method/run_multimorph.py \
  --release-root data/downloads/oasis3d_demo \
  --csv-path data/downloads/oasis3d_demo/data/oasis_3d_data/metadata.csv \
  --model-path data/downloads/oasis3d_demo/models/model_cvpr.pt \
  --output-dir outputs/multimorph_pair_23 \
  --offset 2 \
  --limit 2

bash scripts/evaluate.sh
