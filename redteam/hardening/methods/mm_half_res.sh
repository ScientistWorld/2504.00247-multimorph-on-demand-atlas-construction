#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
# weaker: 2 mm input
python method/run_multimorph.py --group-dir "$1" --output-dir "$2" --half-res-input
