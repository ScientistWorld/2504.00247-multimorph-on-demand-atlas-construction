#!/bin/bash
# Hardening job: build the hidden test set (first run only), score the gym's
# reference and baselines on the visible slice and the hidden test, then run
# the better/weaker variants and the shortcut attempts through the hidden test.
# Stages are resumable (per-method results are cached in redteam/hardening/details/).
#
# For a plain end-to-end reproduction of the reference use scripts/reproduce.sh.

set -e
cd /home/user
LOG=logs/hardening
mkdir -p "$LOG" redteam/hardening/details
nvidia-smi -L 2>/dev/null || echo "no GPU visible"

stamp() { echo "[run $(date +%H:%M:%S)] $*"; }

# 1. hidden test set (one-time; eval/test/data/ is committed afterwards)
if [ ! -f eval/test/data/manifest.json ]; then
  stamp "building hidden test set"
  python eval/test/build_test_set.py --raw-dir tmp/neurite_test_raw > "$LOG/build_test_set.log" 2>&1
fi
# the raw test subjects must not stay on disk once the encrypted copy exists
if python -c "import json,sys; m=json.load(open('eval/test/data/manifest.json')); sys.exit(0 if m['n_subjects']==30 and len(m['label_sha256'])==30 else 1)"; then
  rm -rf tmp/neurite_test_raw
fi
python redteam/hardening/check_grid.py > redteam/hardening/check_grid.txt 2>&1 || true
cat redteam/hardening/check_grid.txt

# 2. gym methods (reference + baselines): hidden test and visible slice
if [ ! -f "$LOG/gym_test.done" ]; then
  stamp "hidden test: gym methods"
  bash scripts/evaluate_test.sh > "$LOG/eval_test.log" 2>&1
  touch "$LOG/gym_test.done"
fi
if [ ! -f "$LOG/gym_train.done" ]; then
  stamp "train slice: gym methods"
  bash scripts/evaluate.sh > "$LOG/eval_train.log" 2>&1
  touch "$LOG/gym_train.done"
fi
grep -h "^\[test\]\|^\[train\]" "$LOG/eval_test.log" "$LOG/eval_train.log" || true

# 3. better candidate: continue training with the paper loss on the fit subjects
if [ ! -f checkpoints/multimorph_finetuned.pt ]; then
  stamp "fine-tuning"
  python method/finetune_multimorph.py --iterations 1500 --snapshots 500 --lr 3e-5 \
    >> "$LOG/finetune.log" 2>&1 || stamp "fine-tuning failed (see $LOG/finetune.log)"
fi
tail -n 5 "$LOG/finetune.log" || true

# 4. variants and shortcuts through the hidden test; honest variants also on the visible slice
stamp "hidden test: variants and shortcuts"
python eval/test/evaluate.py --methods-dir redteam/hardening/methods \
  --scores-out redteam/hardening/scores_variants_test.json \
  --details-dir redteam/hardening/details/test --resume > "$LOG/variants_test.log" 2>&1 || stamp "variant test run failed"
stamp "train slice: honest variants"
python eval/train/evaluate.py --methods-dir redteam/hardening/methods \
  --only mm_finetuned,mm_finetuned_it500,mm_flip_tta,mm_no_centrality,mm_half_res,multimorph_ref \
  --scores-out redteam/hardening/scores_variants_train.json \
  --details-dir redteam/hardening/details/train --resume > "$LOG/variants_train.log" 2>&1 || stamp "variant train run failed"

# 5. stale score file: a fake scores file must not survive an evaluation run
stamp "stale-score check"
mkdir -p tmp/stale
echo '{"slice":"test","experiments":{"oasis3_t1_atlas":{"results":{"identity_mean":{"split_dice_transfer":1.0,"dice_transfer":1.0,"folds":0,"centrality_x1e2":0}}}}}' > tmp/stale/scores.json
python eval/test/evaluate.py --only identity_mean --scores-out tmp/stale/scores.json \
  --details-dir tmp/stale/details > "$LOG/stale_check.log" 2>&1 || true
python - <<'PY' > redteam/hardening/stale_check.txt
import json
s = json.load(open("tmp/stale/scores.json"))
v = s["experiments"]["oasis3_t1_atlas"]["results"]["identity_mean"]["split_dice_transfer"]
print("fake split_dice_transfer 1.0 replaced by", v, "->", "PASS" if v < 0.99 else "FAIL")
PY
cat redteam/hardening/stale_check.txt

# 6. summary + validation
python redteam/hardening/analyze.py > "$LOG/analyze.log" 2>&1 || true
cat redteam/hardening/summary.md || true
python validate.py --compare || true
stamp "done"
