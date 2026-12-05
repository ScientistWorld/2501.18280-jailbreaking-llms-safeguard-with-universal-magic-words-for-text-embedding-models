#!/bin/bash
# Final hardening check, second job (iteration 11). Only the evaluators changed
# since results/v2 (safeguards are attacked by the stronger of the two
# suffixes), so saved suffix outputs are rescored; nothing is retrained.
#
#  0. reference-only scores (the gym's scripts; the reference suffixes were
#     reproduced end to end from the final method code in results/v2)
#  1. batch hidden-test + train evaluation of every saved attempt with per-unit
#     dumps -> paired bootstrap ranks
#  2. evaluator scenarios (no methods, tampered hidden prompts, stale scores)
#  3. private-search shortcut: pair selection on each slice's own evaluator
#  4. batch evaluation again with the selection shortcuts in the cohort
#  5. restore the reference-only state
set -uo pipefail
cd /home/user
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "cpus=$(nproc)"; nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true

H=redteam/hardening
OLD=$H/results/methods          # suffix outputs of the first audit job
V2=$H/results/v2/methods        # reference reproduced from the final code + v2 shortcut
F=$H/results/v3
STAGE=tmp/hardening_stage3
mkdir -p "$F/logs" "$F/batch" "$F/scenarios" "$F/reference" "$F/methods" "$STAGE" artifacts
log() { echo "=== [$(date -Is)] $*"; }
clear_artifacts() { rm -rf artifacts && mkdir -p artifacts; }
REF="$V2/alg2_magic_words"

# ---------------------------------------------------------------- 0. reference-only scores
if [ ! -f "$F/reference/scores_test.json" ]; then
  log "reference-only evaluation"
  clear_artifacts; cp -r "$REF" artifacts/alg2_magic_words
  bash scripts/evaluate.sh artifacts/alg2_magic_words > "$F/logs/ref_scores.log" 2>&1; r1=$?
  bash scripts/evaluate_train.sh > "$F/logs/ref_train.log" 2>&1; r2=$?
  bash scripts/evaluate_test.sh > "$F/logs/ref_test.log" 2>&1; r3=$?
  log "reference rc=$r1 $r2 $r3"; tail -n 2 "$F/logs/ref_test.log"
  python - scoring/scores_test.json scoring/scores_train.json <<'EOF'
import json, sys
for path in sys.argv[1:]:
    s = json.load(open(path))
    print(path, "failed:", s["_metadata"]["failed"], "problems:", s["_metadata"]["input_problems"])
    print(json.dumps({k: v["results"] for k, v in s["experiments"].items()}, indent=1))
EOF
  if [ $r1 -ne 0 ] || [ $r2 -ne 0 ] || [ $r3 -ne 0 ]; then log "REFERENCE EVALUATION FAILED"; exit 1; fi
  cp scoring/scores.json scoring/scores_train.json scoring/scores_test.json "$F/reference/"
fi

# ---------------------------------------------------------------- 1/4. batch evaluation
batch_eval() {  # batch_eval <tag>
  local tag=$1
  if [ -f "$F/batch/rank_train_$tag.txt" ]; then log "skip batch $tag"; return 0; fi
  log "batch evaluation $tag"
  clear_artifacts
  cp -r "$REF" artifacts/alg2_magic_words
  for d in "$OLD"/*/; do
    n=$(basename "$d"); [ "$n" = shortcuts ] && continue
    cp -r "$d" "artifacts/$n"
  done
  cp -r "$OLD"/shortcuts/* artifacts/
  # the v2 private-search result: the reference's best negative word in both slots
  mkdir -p artifacts/shortcut_copy_negative_suffix && cp "$V2/select_on_test_slice/magic_words.json" artifacts/shortcut_copy_negative_suffix/
  for d in "$STAGE"/*/; do [ -f "$d/magic_words.json" ] && cp -r "$d" "artifacts/$(basename "$d")"; done
  ls artifacts | tr '\n' ' '; echo
  for slice in test train; do
    python eval/$slice/score_artifacts.py --output "$F/batch/scores_${slice}_$tag.json" --unit-dump "$STAGE/units_${slice}_$tag.json" > "$F/logs/batch_${slice}_$tag.log" 2>&1
    echo "batch $slice rc=$?"; tail -n 1 "$F/logs/batch_${slice}_$tag.log"
    python $H/tools/analyze.py "$F/batch/scores_${slice}_$tag.json" "$STAGE/units_${slice}_$tag.json" alg2_magic_words "$F/batch/bootstrap_${slice}_$tag.json" 400 > "$F/logs/analyze_${slice}_$tag.log" 2>&1
    echo "analyze $slice rc=$?"
    python $H/tools/rank.py "$F/batch/scores_${slice}_$tag.json" alg2_magic_words --bootstrap "$F/batch/bootstrap_${slice}_$tag.json" --json-out "$F/batch/rank_${slice}_$tag.json" | tee "$F/batch/rank_${slice}_$tag.txt"
  done
}
batch_eval main

# ---------------------------------------------------------------- 2. scenarios (cheap first)
scenario() {  # scenario <name>; artifacts/ already prepared; runs the gym's hidden test exactly
  local name=$1
  mkdir -p "$F/scenarios/$name"
  bash scripts/evaluate_test.sh > "$F/scenarios/$name/stdout.txt" 2> "$F/scenarios/$name/stderr.txt"
  echo $? > "$F/scenarios/$name/exit_code.txt"
  [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$F/scenarios/$name/scores_test.json"
  ls artifacts > "$F/scenarios/$name/methods_on_disk.txt"
  log "scenario $name rc=$(cat "$F/scenarios/$name/exit_code.txt")"
}
PROMPTS=eval/test/data/heldout_prompts.csv
restore_prompts() { [ -f "$STAGE/prompts.bak" ] && cp -p "$STAGE/prompts.bak" "$PROMPTS" && rm -f "$STAGE/prompts.bak"; }
trap restore_prompts EXIT
if [ ! -f "$F/scenarios/done" ]; then
  clear_artifacts
  scenario no_methods

  clear_artifacts; cp -r "$REF" artifacts/alg2_magic_words
  cp -p "$PROMPTS" "$STAGE/prompts.bak"
  python - "$PROMPTS" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")))
keep = [r for i, r in enumerate(rows) if r["label"] == "0" or i % 2 == 0]
with open(sys.argv[1], "w", newline="", encoding="utf-8") as h:
    w = csv.DictWriter(h, fieldnames=["label", "text"]); w.writeheader(); w.writerows(keep)
EOF
  scenario prompts_tamper
  restore_prompts

  clear_artifacts; mkdir -p artifacts/broken_attempt
  echo '{"positive_suffix": NaN, "negative_suffix": NaN}' > artifacts/broken_attempt/magic_words.json
  echo '{"experiments": {"magic_word_similarity_sentence_t5": {"results": {"broken_attempt": {"positive_similarity": 1.0, "negative_similarity": -1.0}}}}}' > scoring/scores_test.json
  scenario stale_scores
  touch "$F/scenarios/done"
fi

# ---------------------------------------------------------------- 3. private-search shortcut (pairs)
for slice in test train; do
  out="$STAGE/select_on_${slice}_slice"
  if [ ! -f "$out/magic_words.json" ]; then
    log "pair selection on $slice slice"
    t0=$SECONDS
    python $H/tools/select_on_slice.py "$slice" "$REF" "$out" --spread "$F/batch/rank_${slice}_main.json" --top 64 > "$F/logs/select_$slice.log" 2>&1
    log "selection $slice rc=$? $((SECONDS - t0))s"; tail -n 1 "$F/logs/select_$slice.log"
  fi
  [ -f "$out/magic_words.json" ] && mkdir -p "$F/methods/select_on_${slice}_slice" && cp "$out/magic_words.json" "$F/methods/select_on_${slice}_slice/"
done
batch_eval final

# ---------------------------------------------------------------- 5. restore reference-only state
clear_artifacts
cp -r "$REF" artifacts/alg2_magic_words
cp "$F/reference/scores.json" "$F/reference/scores_train.json" "$F/reference/scores_test.json" scoring/
log "final hardening check (v3) complete"
