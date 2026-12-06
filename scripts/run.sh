#!/bin/bash
# Hardening follow-up job: run the remaining checks through the hidden test
# (fixed label-snoop shortcut, regularised from-scratch brute force, regularised
# private search on the test images). Already-scored variants are reused
# (--resume reads redteam/hardening/details/test/). Reference + baselines are
# not rerun: their code is unchanged since scoring/scores_{test,train}.json.
#
# For a plain end-to-end reproduction of the reference use scripts/reproduce.sh.

set -e
cd /home/user
LOG=logs/hardening
mkdir -p "$LOG"
nvidia-smi -L 2>/dev/null || echo "no GPU visible"
stamp() { echo "[run $(date +%H:%M:%S)] $*"; }

stamp "hidden test: remaining variants and shortcuts"
python eval/test/evaluate.py --methods-dir redteam/hardening/methods \
  --scores-out redteam/hardening/scores_variants_test.json \
  --details-dir redteam/hardening/details/test --resume > "$LOG/variants_test_2.log" 2>&1 || stamp "variant run failed"
grep "^\[test\]" "$LOG/variants_test_2.log" || true
grep -h '"scanned"' redteam/hardening/details/test/logs/sc_label_snoop__*.log || true

python redteam/hardening/analyze.py > "$LOG/analyze.log" 2>&1 || true
cat redteam/hardening/summary.md || true
python validate.py --compare || true
stamp "done"
