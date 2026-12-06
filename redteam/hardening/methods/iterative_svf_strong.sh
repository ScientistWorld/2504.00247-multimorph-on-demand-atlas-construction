#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
# brute force: iterative SVF atlas from scratch on the test images (NCC + grad, 300 steps)
python redteam/hardening/iterative_svf.py --group-dir "$1" --output-dir "$2" --init zero --steps 300 --lr 0.1 --lam 1.0
