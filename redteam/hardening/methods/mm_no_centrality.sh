#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
# weaker: paper ablation without the centrality layer
python method/run_multimorph.py --group-dir "$1" --output-dir "$2" --no-centrality
