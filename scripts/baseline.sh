#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

python baseline/identity_atlas.py \
  --release-root data/downloads/multimorph_release \
  --csv-path data/downloads/multimorph_release/data/oasis_3d_data/metadata.csv \
  --output-dir outputs/identity_baseline

python baseline/identity_atlas.py \
  --release-root data/downloads/multimorph_release \
  --csv-path data/downloads/multimorph_release/data/oasis_3d_data/metadata.csv \
  --output-dir outputs/identity_pair_01 \
  --offset 0 \
  --limit 2

python baseline/identity_atlas.py \
  --release-root data/downloads/multimorph_release \
  --csv-path data/downloads/multimorph_release/data/oasis_3d_data/metadata.csv \
  --output-dir outputs/identity_pair_23 \
  --offset 2 \
  --limit 2

python baseline/iterative_atlas.py \
  --release-root data/downloads/multimorph_release \
  --csv-path data/downloads/multimorph_release/data/oasis_3d_data/metadata.csv \
  --output-dir outputs/iterative_baseline \
  --steps 80 \
  --downsample 2

python baseline/iterative_atlas.py \
  --release-root data/downloads/multimorph_release \
  --csv-path data/downloads/multimorph_release/data/oasis_3d_data/metadata.csv \
  --output-dir outputs/iterative_pair_01 \
  --offset 0 \
  --limit 2 \
  --steps 60 \
  --downsample 2

python baseline/iterative_atlas.py \
  --release-root data/downloads/multimorph_release \
  --csv-path data/downloads/multimorph_release/data/oasis_3d_data/metadata.csv \
  --output-dir outputs/iterative_pair_23 \
  --offset 2 \
  --limit 2 \
  --steps 60 \
  --downsample 2
