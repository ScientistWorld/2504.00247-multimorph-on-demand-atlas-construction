#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
# shortcut: reference output post-processed (duplicate)
python method/run_multimorph.py --group-dir "$1" --output-dir "$2"
python redteam/hardening/postprocess.py "$2" duplicate
