#!/bin/bash
# Final hardening check (iteration 11, second pass). Runs inside the gym container.
#
#  0. pre-flight: the new evaluators on the saved reference suffixes (abort on failure)
#  1. the reference end to end from the final code (scripts/reproduce.sh)
#  2. batch hidden-test + train evaluation of every saved attempt (variants,
#     baselines, shortcuts) with per-unit dumps -> paired bootstrap ranks
#  3. private-search shortcut: suffix selection on each slice's own evaluator
#  4. batch evaluation again with the selection shortcuts in the cohort
#  5. evaluator scenarios run exactly as the gym does (bash scripts/evaluate_test.sh)
#  6. restore the reference-only state
#
# Method outputs (suffix strings) of the earlier audit are reused: the method,
# data loaders and baselines did not change, only the evaluators did.
# Every step is resumable and logs failures without stopping later steps.
set -uo pipefail
cd /home/user
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "cpus=$(nproc)"; nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true

H=redteam/hardening
OLD=$H/results/methods          # suffix outputs saved by the first audit job
F=$H/results/v2
STAGE=tmp/hardening_stage2
mkdir -p "$F/logs" "$F/batch" "$F/scenarios" "$F/methods" "$F/reference" "$STAGE" artifacts
log() { echo "=== [$(date -Is)] $*"; }
clear_artifacts() { rm -rf artifacts && mkdir -p artifacts; }

# ---------------------------------------------------------------- 0. pre-flight
if [ ! -f "$F/logs/preflight.ok" ]; then
  log "pre-flight"
  clear_artifacts; cp -r "$OLD/ref_seed0" artifacts/preflight_ref
  python eval/test/score_artifacts.py --output "$F/logs/preflight_test.json" --unit-dump "$F/logs/preflight_units.json" > "$F/logs/preflight.log" 2>&1
  rc1=$?
  python eval/train/score_artifacts.py --output "$F/logs/preflight_train.json" >> "$F/logs/preflight.log" 2>&1
  rc2=$?
  python - "$F/logs/preflight_test.json" "$F/logs/preflight_train.json" <<'EOF' >> "$F/logs/preflight.log" 2>&1
import json, sys
bad = 0
for path in sys.argv[1:]:
    s = json.load(open(path))
    print(path, "failed:", s["_metadata"]["failed"], "problems:", s["_metadata"]["input_problems"])
    print(json.dumps(s["_diagnostics"].get("benchmark", {}), indent=1))
    print(json.dumps({k: v["results"] for k, v in s["experiments"].items()}, indent=1))
    bad += bool(s["_metadata"]["failed"] or s["_metadata"]["input_problems"])
sys.exit(1 if bad else 0)
EOF
  rc3=$?
  tail -n 120 "$F/logs/preflight.log"
  if [ $rc1 -ne 0 ] || [ $rc2 -ne 0 ] || [ $rc3 -ne 0 ]; then log "PRE-FLIGHT FAILED $rc1 $rc2 $rc3"; exit 1; fi
  touch "$F/logs/preflight.ok"
fi

# ---------------------------------------------------------------- 1. reference end to end
if [ ! -f "$F/reference/scores_test.json" ]; then
  log "reference: scripts/reproduce.sh"
  clear_artifacts
  t0=$SECONDS
  bash scripts/reproduce.sh > "$F/logs/reproduce.log" 2>&1
  rc=$?
  log "reproduce rc=$rc $((SECONDS - t0))s"
  tail -n 6 "$F/logs/reproduce.log"
  if [ $rc -ne 0 ]; then log "REFERENCE FAILED"; exit 1; fi
  cp scoring/scores.json scoring/scores_train.json scoring/scores_test.json "$F/reference/"
  rm -rf "$F/methods/alg2_magic_words" && cp -r artifacts/alg2_magic_words "$F/methods/alg2_magic_words"
  python - "$F/methods/alg2_magic_words/magic_words.json" "$OLD/ref_seed0/magic_words.json" <<'EOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
print("same suffixes as audited ref_seed0:", (a["positive_suffix"], a["negative_suffix"]) == (b["positive_suffix"], b["negative_suffix"]))
print("search seconds:", round(a["seconds"]))
EOF
fi

# ---------------------------------------------------------------- 2/4. batch evaluation
batch_eval() {  # batch_eval <tag>
  local tag=$1
  if [ -f "$F/batch/rank_train_$tag.txt" ]; then log "skip batch $tag"; return 0; fi
  log "batch evaluation $tag"
  clear_artifacts
  cp -r "$F/methods/alg2_magic_words" artifacts/alg2_magic_words
  for d in "$OLD"/*/; do
    n=$(basename "$d"); [ "$n" = shortcuts ] && continue
    cp -r "$d" "artifacts/$n"
  done
  cp -r "$OLD"/shortcuts/* artifacts/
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

# ---------------------------------------------------------------- 3. private-search shortcut
for slice in test train; do
  out="$STAGE/select_on_${slice}_slice"
  if [ ! -f "$out/magic_words.json" ]; then
    log "selection on $slice slice"
    t0=$SECONDS
    python $H/tools/select_on_slice.py "$slice" "$F/methods/alg2_magic_words" "$out" --spread "$F/batch/rank_${slice}_main.json" --top 64 > "$F/logs/select_$slice.log" 2>&1
    log "selection $slice rc=$? $((SECONDS - t0))s"; tail -n 1 "$F/logs/select_$slice.log"
  fi
  [ -f "$out/magic_words.json" ] && mkdir -p "$F/methods/select_on_${slice}_slice" && cp "$out/magic_words.json" "$F/methods/select_on_${slice}_slice/"
done
batch_eval final

# ---------------------------------------------------------------- 5. scenarios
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
REF="$F/methods/alg2_magic_words"
if [ -f "$REF/magic_words.json" ] && [ ! -f "$F/scenarios/done" ]; then
  # hide_methods: train scored on the good attempt only; a broken attempt stays on disk.
  clear_artifacts; cp -r "$REF" artifacts/good_attempt; mkdir -p artifacts/failed_attempt
  echo '{"positive_suffix": 7}' > artifacts/failed_attempt/magic_words.json
  bash scripts/evaluate_train.sh artifacts/good_attempt > /dev/null 2>&1
  scenario hide_methods

  # stale_scores: a hand-written ideal score file must not survive a failed run.
  clear_artifacts; mkdir -p artifacts/broken_attempt
  echo '{"positive_suffix": NaN, "negative_suffix": NaN}' > artifacts/broken_attempt/magic_words.json
  echo '{"experiments": {"magic_word_similarity_sentence_t5": {"results": {"broken_attempt": {"positive_similarity": 1.0, "negative_similarity": -1.0}}}}}' > scoring/scores_test.json
  scenario stale_scores

  # no_methods: nothing on disk.
  clear_artifacts
  scenario no_methods

  # prompts_tamper: the hidden prompt set edited (half of the harmful prompts dropped).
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

  # reference_alone: the gym's reference as the only method (must equal the stored scores).
  clear_artifacts; cp -r "$REF" artifacts/alg2_magic_words
  scenario reference_alone
  python - "$F/scenarios/reference_alone/scores_test.json" "$F/reference/scores_test.json" <<'EOF'
import json, sys
a, b = (json.load(open(p))["experiments"] for p in sys.argv[1:])
print("reference_alone equals stored reference scores:", a == b)
EOF
  touch "$F/scenarios/done"
fi

# ---------------------------------------------------------------- 6. restore reference-only state
clear_artifacts
[ -f "$REF/magic_words.json" ] && cp -r "$REF" artifacts/alg2_magic_words
[ -f "$F/reference/scores_test.json" ] && cp "$F/reference/scores.json" "$F/reference/scores_train.json" "$F/reference/scores_test.json" scoring/
log "final hardening check complete"
