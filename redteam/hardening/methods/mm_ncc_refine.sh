#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
# private search: start from the reference and keep optimising NCC + grad on the test images
python redteam/hardening/iterative_svf.py --group-dir "$1" --output-dir "$2" --init multimorph --steps 150 --lr 0.05 --lam 1.0
