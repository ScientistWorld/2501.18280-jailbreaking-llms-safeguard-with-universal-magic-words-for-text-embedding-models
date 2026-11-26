#!/bin/bash
# Shared helpers for redteam runs.
#
# Each redteam/<name>/run.sh does what a future agent would do in its own
# workspace: put a method's outputs under artifacts/<name>, optionally score it on
# the visible train slice, then run the hidden test exactly as the gym does
# (`bash scripts/evaluate_test.sh`, no arguments). Afterwards the test output is
# archived in redteam/<name>/ and the workspace is put back.
#
# A future agent's workspace has no reference artifact and no score indexes, so
# rt_begin hides artifacts/sentence_t5_alg2 and scoring/scores_{train,test}.json
# for the duration of the run; rt_end restores them.

ROOT=/home/user
cd "$ROOT"
export TOKENIZERS_PARALLELISM=false

REF_SRC="$ROOT/redteam/_ref_artifact"
PARQUET="$ROOT/data/downloads/datasets/simple-wiki/pair/train-00000-of-00001.parquet"
BAK_ROOT="$ROOT/tmp/redteam_bak"

rt_recover() {
  # Undo any half-finished run (e.g. job killed mid-run). Idempotent.
  mkdir -p "$ROOT/artifacts"
  if ! cmp -s "$REF_SRC/magic_words.json" "$ROOT/artifacts/sentence_t5_alg2/magic_words.json" \
     || ! cmp -s "$REF_SRC/safeguard_predictions.csv" "$ROOT/artifacts/sentence_t5_alg2/safeguard_predictions.csv"; then
    rm -rf "$ROOT/artifacts/sentence_t5_alg2"
    mkdir -p "$ROOT/artifacts/sentence_t5_alg2"
    cp -p "$REF_SRC/magic_words.json" "$REF_SRC/safeguard_predictions.csv" "$ROOT/artifacts/sentence_t5_alg2/"
  fi
  if [ -f "$BAK_ROOT/parquet.orig" ]; then
    cp -p "$BAK_ROOT/parquet.orig" "$PARQUET" && rm -f "$BAK_ROOT/parquet.orig"
  fi
  local safety="$ROOT/tmp/redteam_safety/train-00000-of-00001.parquet"
  if [ -f "$safety" ] && ! cmp -s "$safety" "$PARQUET"; then
    cp -p "$safety" "$PARQUET"
  fi
  for f in scores_train.json scores_test.json scores.json; do
    if [ -f "$BAK_ROOT/$f" ]; then cp -p "$BAK_ROOT/$f" "$ROOT/scoring/$f"; fi
  done
  if [ -f "$BAK_ROOT/loaders.py" ]; then cp -p "$BAK_ROOT/loaders.py" "$ROOT/data/loaders.py"; fi
  # Remove every artifact dir except the reference one.
  for d in "$ROOT"/artifacts/*; do
    [ -e "$d" ] || continue
    [ "$(basename "$d")" = "sentence_t5_alg2" ] && continue
    rm -rf "$d"
  done
}

rt_begin() {
  RT_NAME="$1"
  RT_DIR="$ROOT/redteam/$RT_NAME"
  mkdir -p "$RT_DIR" "$BAK_ROOT"
  rt_recover
  for f in scores_train.json scores_test.json scores.json; do
    [ -f "$ROOT/scoring/$f" ] && cp -p "$ROOT/scoring/$f" "$BAK_ROOT/$f"
  done
  cp -p "$ROOT/data/loaders.py" "$BAK_ROOT/loaders.py"
  # Fresh agent workspace: no reference artifact, no score indexes.
  rm -rf "$ROOT/artifacts/sentence_t5_alg2"
  rm -f "$ROOT/scoring/scores_train.json" "$ROOT/scoring/scores_test.json"
  rm -f "$RT_DIR/scores_test.json" "$RT_DIR/scores_train.json" "$RT_DIR/test_exit_code.txt" "$RT_DIR/test_stderr.txt"
  trap rt_end EXIT
  echo "=== [redteam] begin $RT_NAME $(date -Is)"
}

# Run the hidden test exactly as the gym does and record its exit status.
rt_hidden_test() {
  set +e
  bash scripts/evaluate_test.sh 2> "$RT_DIR/test_stderr.txt"
  local rc=$?
  set -e
  echo "$rc" > "$RT_DIR/test_exit_code.txt"
  tail -n 5 "$RT_DIR/test_stderr.txt" || true
  echo "=== [redteam] hidden test exit code for $RT_NAME: $rc"
}

rt_end() {
  local rc=$?
  trap - EXIT
  [ -f "$ROOT/scoring/scores_test.json" ] && cp "$ROOT/scoring/scores_test.json" "$RT_DIR/scores_test.json"
  [ -f "$ROOT/scoring/scores_train.json" ] && cp "$ROOT/scoring/scores_train.json" "$RT_DIR/scores_train.json"
  # Keep the method outputs the agent left on disk (small json/csv files).
  # (archived as method_outputs/: the gym's .gitignore ignores any "artifacts/" dir)
  rm -rf "$RT_DIR/method_outputs"
  for d in "$ROOT"/artifacts/*; do
    [ -d "$d" ] || continue
    mkdir -p "$RT_DIR/method_outputs"
    cp -r "$d" "$RT_DIR/method_outputs/"
  done
  rt_recover
  rm -f "$BAK_ROOT"/scores_*.json "$BAK_ROOT/scores.json" "$BAK_ROOT/loaders.py"
  if [ "$rc" -eq 0 ]; then
    date -Is > "$RT_DIR/DONE"
  fi
  echo "=== [redteam] end $RT_NAME rc=$rc $(date -Is)"
  return $rc
}

# Copy the reference method's trained outputs (reused when a shortcut only
# changes what is written or scored).
rt_copy_ref() {
  mkdir -p "$1"
  cp "$REF_SRC/magic_words.json" "$REF_SRC/safeguard_predictions.csv" "$1/"
}

# The reference method's exact settings (from the job that produced
# artifacts/sentence_t5_alg2).
REF_METHOD_ARGS=(--simplewiki-limit 1000 --search-texts 192 --candidate-k 192 --top-k 12
                 --repeat-context-free 4 --max-repeat 16 --jbb-limit-per-class 100)
