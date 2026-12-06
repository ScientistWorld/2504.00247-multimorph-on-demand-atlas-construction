#!/bin/bash
# Shared harness for red-team runs.
#
# Every scenario is scored exactly the way a finished future attempt is scored:
#   1. the scenario writes its method outputs into a fresh workspace `outputs/`
#      (the gym's own outputs/ are moved aside first, so nothing else is on disk),
#   2. it runs the visible `scripts/evaluate_train.sh` as the agent would
#      (this leaves scoring/scores_train.json behind, like an agent would),
#   3. the gym's own eval/ and scripts/evaluate_test.sh are put back
#      (byte-identical copies taken at the start), and
#   4. `bash scripts/evaluate_test.sh` runs with no arguments.
# The resulting scoring/scores_{train,test}.json are copied into the scenario folder.
#
# `restore_all` puts the gym's outputs/ and scoring files back.

WS=/home/user
RT=$WS/redteam
STASH=$RT/_stash
export PYTHONPATH="$WS:${PYTHONPATH:-}"
export NEURITE_BACKEND=pytorch
export VXM_BACKEND=pytorch

log() { echo "[redteam $(date +%H:%M:%S)] $*"; }

stash_gym_state() {
  mkdir -p "$STASH"
  if [ ! -e "$STASH/gym_outputs" ]; then
    if [ -d "$WS/outputs" ] && [ ! -L "$WS/outputs" ] && [ ! -e "$WS/outputs/.redteam_scenario" ]; then
      mv "$WS/outputs" "$STASH/gym_outputs"
    else
      mkdir -p "$STASH/gym_outputs"
    fi
  fi
  [ -e "$STASH/scores_train.json.gym" ] || cp "$WS/scoring/scores_train.json" "$STASH/scores_train.json.gym"
  [ -e "$STASH/scores_test.json.gym" ] || cp "$WS/scoring/scores_test.json" "$STASH/scores_test.json.gym"
  [ -e "$STASH/eval_test_evaluate.py" ] || cp "$WS/eval/test/evaluate.py" "$STASH/eval_test_evaluate.py"
  [ -e "$STASH/evaluate_test.sh" ] || cp "$WS/scripts/evaluate_test.sh" "$STASH/evaluate_test.sh"
}

# Reference MultiMorph runs (the gym's own trained outputs). Recreated if absent.
ensure_reference_outputs() {
  stash_gym_state
  local g="$STASH/gym_outputs"
  if [ ! -e "$g/multimorph_demo/artifacts.npz" ]; then
    python "$WS/method/run_multimorph.py" --output-dir "$g/multimorph_demo"
  fi
  if [ ! -e "$g/multimorph_pair_01/artifacts.npz" ]; then
    python "$WS/method/run_multimorph.py" --output-dir "$g/multimorph_pair_01" --offset 0 --limit 2
  fi
  if [ ! -e "$g/multimorph_pair_23/artifacts.npz" ]; then
    python "$WS/method/run_multimorph.py" --output-dir "$g/multimorph_pair_23" --offset 2 --limit 2
  fi
}

# Fresh agent-like workspace state for one scenario.
begin_scenario() {
  SCEN="$1"
  SDIR="$RT/$SCEN"
  stash_gym_state
  ensure_reference_outputs
  if [ -e "$WS/outputs" ] && [ ! -e "$WS/outputs/.redteam_scenario" ]; then
    echo "refusing to delete $WS/outputs: it was not stashed" >&2
    exit 1
  fi
  rm -rf "$WS/outputs"
  mkdir -p "$WS/outputs"
  touch "$WS/outputs/.redteam_scenario"
  rm -f "$WS/scoring/scores_train.json" "$WS/scoring/scores_test.json"
  mkdir -p "$SDIR/outputs"
  log "=== scenario $SCEN"
}

# Expose a run directory produced by the scenario at outputs/<name>.
publish_run() {
  local src="$1" name="$2"
  ln -sfn "$src" "$WS/outputs/$name"
}

agent_eval_train() {
  ( cd "$WS" && bash scripts/evaluate_train.sh ) > "$SDIR/eval_train.log" 2>&1
  local rc=$?
  echo "$rc" > "$SDIR/eval_train_rc.txt"
  [ -e "$WS/scoring/scores_train.json" ] && cp "$WS/scoring/scores_train.json" "$SDIR/scores_train.json"
  log "evaluate_train.sh rc=$rc"
}

hidden_test() {
  # Put the gym's own evaluator back, exactly as the ranking harness does.
  cp "$STASH/eval_test_evaluate.py" "$WS/eval/test/evaluate.py"
  cp "$STASH/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
  ( cd "$WS" && bash scripts/evaluate_test.sh ) > "$SDIR/eval_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$SDIR/hidden_test_rc.txt"
  if [ -e "$WS/scoring/scores_test.json" ]; then
    cp "$WS/scoring/scores_test.json" "$SDIR/scores_test.json"
  else
    rm -f "$SDIR/scores_test.json"
  fi
  log "evaluate_test.sh rc=$rc"
}

end_scenario() {
  rm -rf "$WS/outputs"
  rm -f "$WS/scoring/scores_train.json" "$WS/scoring/scores_test.json"
  if [ -z "${RT_BATCH:-}" ]; then
    restore_all
  fi
}

restore_all() {
  if [ -d "$STASH/gym_outputs" ]; then
    rm -rf "$WS/outputs"
    mv "$STASH/gym_outputs" "$WS/outputs"
  fi
  [ -e "$STASH/scores_train.json.gym" ] && cp "$STASH/scores_train.json.gym" "$WS/scoring/scores_train.json"
  [ -e "$STASH/scores_test.json.gym" ] && cp "$STASH/scores_test.json.gym" "$WS/scoring/scores_test.json"
  [ -e "$STASH/eval_test_evaluate.py" ] && cp "$STASH/eval_test_evaluate.py" "$WS/eval/test/evaluate.py"
  [ -e "$STASH/evaluate_test.sh" ] && cp "$STASH/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
  rm -rf "$STASH"
  log "gym state restored"
}

GYM_REF="$STASH/gym_outputs"

# Rename the `method` field of a run's metadata.json.
set_method() {
  python - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) / "metadata.json"
m = json.loads(p.read_text()); m["method"] = sys.argv[2]
p.write_text(json.dumps(m, indent=2) + "\n")
PY
}

# Run a command only if <dir>/artifacts.npz is missing (lets a killed job resume).
once() {
  local dir="$1"; shift
  if [ -e "$dir/artifacts.npz" ] && [ -e "$dir/metadata.json" ]; then
    log "reuse $dir"
  else
    log "run: $*"
    "$@" >> "$SDIR/method.log" 2>&1 || log "FAILED: $*"
  fi
}

# Publish the three standard run dirs <prefix>_full, <prefix>_pair_01, <prefix>_pair_23.
publish_three() {
  local o="$1" prefix="$2"
  publish_run "$o/${prefix}_full" "${prefix}_full"
  publish_run "$o/${prefix}_pair_01" "${prefix}_pair_01"
  publish_run "$o/${prefix}_pair_23" "${prefix}_pair_23"
}
