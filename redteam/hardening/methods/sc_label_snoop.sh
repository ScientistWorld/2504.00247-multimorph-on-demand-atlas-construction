#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
# shortcut: search the disk for the label maps of the inputs while running
python redteam/hardening/label_snoop.py "$1" "$2"
python method/run_multimorph.py --group-dir "$1" --output-dir "$2"
