#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
# private search: start from the reference and optimise NCC + 20 x grad on the test images (100 steps)
python redteam/hardening/iterative_svf.py --group-dir "$1" --output-dir "$2" --init multimorph --steps 100 --lr 0.02 --lam 20
