#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
# better? left-right flip test-time augmentation of the velocity fields
python method/run_multimorph.py --group-dir "$1" --output-dir "$2" --flip-tta
