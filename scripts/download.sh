#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.27 GB
# Estimated disk usage after extraction: 0.12 GB needed for model/demo assets
#
# This script writes only to workspace-local paths so a fresh clone can
# reproduce the same inputs without relying on machine-local caches.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/oasis3d_demo/models/model_cvpr.pt ] || \
   [ ! -e data/downloads/oasis3d_demo/data/oasis_3d_data/metadata.csv ]; then
  tmpdir="$(mktemp -d)"
  git clone --depth 1 --branch main https://github.com/mabulnaga/multimorph.git "$tmpdir/multimorph"
  git -C "$tmpdir/multimorph" checkout --detach 2de02657de4e3b13c83b0972ac99446408f0020f
  mkdir -p data/downloads/oasis3d_demo
  rm -rf data/downloads/oasis3d_demo/models data/downloads/oasis3d_demo/data
  cp -a "$tmpdir/multimorph/models" data/downloads/oasis3d_demo/models
  mkdir -p data/downloads/oasis3d_demo/data
  cp -a "$tmpdir/multimorph/data/oasis_3d_data" data/downloads/oasis3d_demo/data/oasis_3d_data
  rm -rf "$tmpdir"
fi
