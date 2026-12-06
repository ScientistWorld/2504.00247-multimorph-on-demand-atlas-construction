#!/bin/bash
# Run a baseline on one group.
#
# Usage: bash scripts/baseline.sh <identity_mean|iterative_atlas> GROUP_DIR OUT_DIR
# Baselines are scored through the same evaluators as every other method
# (their entry points live in scripts/atlas_methods/).

set -e
cd "$(dirname "$0")/.."
bash "scripts/atlas_methods/$1.sh" "$2" "$3"
