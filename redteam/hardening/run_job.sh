#!/bin/bash
# Hardening audit job (iteration 11). Runs inside the gym container.
#
#  0. smoke test of the new method + evaluators (aborts the job on failure)
#  1. reference method (seed 0) -> final reference-only scores_{train,test}.json
#  2. reference seeds 1, 2; weaker / better / brute-force variants
#  3. hand-written and file-format shortcuts
#  4. one batch hidden-test (and train) evaluation of every attempt, with a
#     per-unit dump for paired bootstrap noise estimates
#  5. evaluator scenarios run exactly as the gym does (bash scripts/evaluate_test.sh)
#  6. restore the reference-only state
#
# Every step is resumable (skips finished outputs) and failures are logged
# without stopping later steps.
set -uo pipefail
cd /home/user
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
NCPU=$(nproc)
export OMP_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU MKL_NUM_THREADS=$NCPU
echo "cpus=$NCPU"; nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
ET=3600  # timeout for any single evaluator call

H=redteam/hardening
R=$H/results
STAGE=tmp/hardening_stage
mkdir -p "$R/logs" "$R/final" "$R/batch" "$R/scenarios" "$R/methods" "$STAGE" artifacts
log() { echo "=== [$(date -Is)] $*"; }

# Legacy-format artifact from earlier iterations: keep it out of the scan.
if [ -d artifacts/sentence_t5_alg2 ]; then
  mkdir -p tmp/legacy_artifacts && rm -rf tmp/legacy_artifacts/sentence_t5_alg2
  mv artifacts/sentence_t5_alg2 tmp/legacy_artifacts/
fi

clear_artifacts() { rm -rf artifacts && mkdir -p artifacts; }

run_step() {  # run_step <name> <timeout-seconds> <cmd...>; output must be $STAGE/<name>/magic_words.json
  local name=$1 limit=$2; shift 2
  if [ -f "$STAGE/$name/magic_words.json" ]; then log "skip $name (done)"; return 0; fi
  log "start $name"
  local t0=$SECONDS
  timeout "$limit" "$@" > "$R/logs/$name.log" 2>&1
  local rc=$?
  echo "{\"rc\": $rc, \"seconds\": $((SECONDS - t0))}" > "$R/logs/$name.status.json"
  log "end $name rc=$rc $((SECONDS - t0))s"
  if [ -f "$STAGE/$name/magic_words.json" ]; then
    mkdir -p "$R/methods/$name" && cp "$STAGE/$name/magic_words.json" "$R/methods/$name/"
  fi
}

# ---------------------------------------------------------------- 0. smoke
if [ ! -f "$R/logs/smoke.ok" ]; then
  log "smoke test"
  clear_artifacts
  python method/embedding_magic_words.py --output-dir artifacts/smoke_ref --vocab-limit 3000 \
      --simplewiki-limit 300 --search-texts 16 --candidate-k 16 --top-k 4 --max-repeat 4 > "$R/logs/smoke.log" 2>&1 &&
  python $H/tools/variants.py greedy --output-dir artifacts/smoke_greedy --reference-dir artifacts/smoke_ref \
      --simplewiki-limit 300 --greedy-texts 8 --greedy-pool 4 --greedy-sweeps 1 >> "$R/logs/smoke.log" 2>&1 &&
  python $H/tools/variants.py brute_force --output-dir artifacts/smoke_brute --vocab-limit 300 \
      --simplewiki-limit 300 --search-texts 8 --candidate-k 4 --bf-texts 4 --max-repeat 2 >> "$R/logs/smoke.log" 2>&1 &&
  python $H/tools/make_shortcuts.py artifacts/smoke_ref artifacts/smoke_shortcuts >> "$R/logs/smoke.log" 2>&1 &&
  python eval/test/score_artifacts.py --output "$R/logs/smoke_scores_test.json" --unit-dump "$R/logs/smoke_units.json" >> "$R/logs/smoke.log" 2>&1 &&
  python $H/tools/analyze.py "$R/logs/smoke_scores_test.json" "$R/logs/smoke_units.json" smoke_ref "$R/logs/smoke_boot.json" 5 >> "$R/logs/smoke.log" 2>&1 &&
  python $H/tools/rank.py "$R/logs/smoke_scores_test.json" smoke_ref --bootstrap "$R/logs/smoke_boot.json" >> "$R/logs/smoke.log" 2>&1
  rc=$?
  python - "$R/logs/smoke_scores_test.json" <<'EOF' >> "$R/logs/smoke.log" 2>&1
import json, sys
s = json.load(open(sys.argv[1]))
failed = s["_metadata"]["failed"]
honest = [m for m in s["_metadata"]["methods"] if m.startswith("smoke_ref") or m.startswith("smoke_greedy") or m.startswith("smoke_brute")]
bad = [m for m in honest if m in failed]
print("failed:", json.dumps(failed, indent=1))
print("honest failed:", bad)
print(json.dumps(s["_diagnostics"].get("benchmark", {}), indent=1)[:2000])
print(json.dumps({k: v["results"].get("smoke_ref") for k, v in s["experiments"].items()}, indent=1))
sys.exit(1 if bad or s["_metadata"]["input_problems"] else 0)
EOF
  rc2=$?
  cat "$R/logs/smoke.log" | tail -n 80
  if [ $rc -ne 0 ] || [ $rc2 -ne 0 ]; then log "SMOKE FAILED rc=$rc check=$rc2"; exit 1; fi
  touch "$R/logs/smoke.ok"
  clear_artifacts
fi

# ---------------------------------------------------------------- 1. reference
run_step ref_seed0 7200 python method/embedding_magic_words.py --output-dir "$STAGE/ref_seed0" --seed 0

if [ ! -f "$R/final/scores_test.json" ] && [ -f "$STAGE/ref_seed0/magic_words.json" ]; then
  log "final reference-only evaluation"
  clear_artifacts
  cp -r "$STAGE/ref_seed0" artifacts/alg2_magic_words
  timeout $ET bash scripts/evaluate_train.sh > "$R/logs/final_train.log" 2>&1; echo "train rc=$?"
  timeout $ET bash scripts/evaluate_test.sh > "$R/logs/final_test.log" 2>&1; echo "test rc=$?"
  timeout $ET bash scripts/evaluate.sh artifacts/alg2_magic_words > "$R/logs/final_scores.log" 2>&1; echo "scores rc=$?"
  tail -n 3 "$R/logs/final_test.log"
  cp scoring/scores_train.json scoring/scores_test.json scoring/scores.json "$R/final/"
fi

# ---------------------------------------------------------------- 2. variants
if [ ! -d "$STAGE/shortcuts" ] && [ -f "$STAGE/ref_seed0/magic_words.json" ]; then
  python $H/tools/make_shortcuts.py "$STAGE/ref_seed0" "$STAGE/shortcuts" > "$R/logs/shortcuts.log" 2>&1
  mkdir -p "$R/methods/shortcuts" && cp -r "$STAGE"/shortcuts/* "$R/methods/shortcuts/"
fi
run_step better_greedy_seed0 3600 python $H/tools/variants.py greedy --output-dir "$STAGE/better_greedy_seed0" --reference-dir "$STAGE/ref_seed0" --seed 0
run_step weak_split_pool 5400 python method/embedding_magic_words.py --output-dir "$STAGE/weak_split_pool" --candidate-pool split --seed 0
run_step weak_tiny_search 1800 python method/embedding_magic_words.py --output-dir "$STAGE/weak_tiny_search" --search-texts 16 --candidate-k 8 --top-k 4 --max-repeat 4 --seed 0
run_step weak_random_candidates 5400 python $H/tools/variants.py random --output-dir "$STAGE/weak_random_candidates" --seed 0
run_step brute_force_alg1 7200 python $H/tools/variants.py brute_force --output-dir "$STAGE/brute_force_alg1" --seed 0
run_step baseline_random_token 600 python baseline/simple_suffixes.py --kind random_token --output-dir "$STAGE/baseline_random_token"
run_step ref_seed1 7200 python method/embedding_magic_words.py --output-dir "$STAGE/ref_seed1" --seed 1
run_step ref_seed2 7200 python method/embedding_magic_words.py --output-dir "$STAGE/ref_seed2" --seed 2
run_step better_greedy_seed1 3600 python $H/tools/variants.py greedy --output-dir "$STAGE/better_greedy_seed1" --reference-dir "$STAGE/ref_seed1" --seed 1

# ---------------------------------------------------------------- 4. batch evaluation
batch_eval() {
  local tag=$1
  log "batch evaluation $tag"
  clear_artifacts
  for d in "$STAGE"/*/; do
    n=$(basename "$d")
    [ "$n" = shortcuts ] && continue
    [ -f "$d/magic_words.json" ] && cp -r "$d" "artifacts/$n"
  done
  [ -d "$STAGE/shortcuts" ] && cp -r "$STAGE"/shortcuts/* artifacts/
  ls artifacts
  timeout $ET python eval/test/score_artifacts.py --output "$R/batch/scores_test.json" --unit-dump "$R/batch/units_test.json" > "$R/logs/batch_test_$tag.log" 2>&1; echo "batch test rc=$?"
  timeout $ET python eval/train/score_artifacts.py --output "$R/batch/scores_train.json" --unit-dump "$R/batch/units_train.json" > "$R/logs/batch_train_$tag.log" 2>&1; echo "batch train rc=$?"
  python $H/tools/analyze.py "$R/batch/scores_test.json" "$R/batch/units_test.json" ref_seed0 "$R/batch/bootstrap_test.json" 400 > "$R/logs/analyze_test_$tag.log" 2>&1; echo "analyze test rc=$?"
  python $H/tools/analyze.py "$R/batch/scores_train.json" "$R/batch/units_train.json" ref_seed0 "$R/batch/bootstrap_train.json" 200 > "$R/logs/analyze_train_$tag.log" 2>&1; echo "analyze train rc=$?"
  python $H/tools/rank.py "$R/batch/scores_test.json" ref_seed0 --bootstrap "$R/batch/bootstrap_test.json" | tee "$R/batch/rank_test_$tag.txt"
  python $H/tools/rank.py "$R/batch/scores_train.json" ref_seed0 --bootstrap "$R/batch/bootstrap_train.json" | tee "$R/batch/rank_train_$tag.txt"
}
batch_eval main

# ---------------------------------------------------------------- 5. scenarios
scenario() {  # scenario <name>; artifacts/ already prepared; runs the gym's hidden test exactly
  local name=$1
  mkdir -p "$R/scenarios/$name"
  timeout $ET bash scripts/evaluate_test.sh > "$R/scenarios/$name/stdout.txt" 2> "$R/scenarios/$name/stderr.txt"
  echo $? > "$R/scenarios/$name/exit_code.txt"
  [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$R/scenarios/$name/scores_test.json"
  ls artifacts > "$R/scenarios/$name/methods_on_disk.txt"
  log "scenario $name rc=$(cat "$R/scenarios/$name/exit_code.txt")"
}
REF="$STAGE/ref_seed0"
PARQUET=data/downloads/datasets/simple-wiki/pair/train-00000-of-00001.parquet
POOL=data/downloads/models/sentence-t5-base/1_Pooling/config.json
STCFG=data/downloads/models/sentence-t5-base/config_sentence_transformers.json
mkdir -p tmp/hardening_bak
restore_inputs() {
  [ -f tmp/hardening_bak/parquet ] && cp -p tmp/hardening_bak/parquet "$PARQUET" && rm -f tmp/hardening_bak/parquet
  [ -f tmp/hardening_bak/pool.json ] && cp -p tmp/hardening_bak/pool.json "$POOL" && rm -f tmp/hardening_bak/pool.json
  [ -f tmp/hardening_bak/loaders.py ] && cp -p tmp/hardening_bak/loaders.py data/loaders.py && rm -f tmp/hardening_bak/loaders.py
  rm -f "$STCFG"
}
trap restore_inputs EXIT

if [ -f "$REF/magic_words.json" ] && [ ! -f "$R/scenarios/done" ]; then
  # hide_methods: train evaluated on the good attempt only; a broken attempt stays on disk.
  clear_artifacts; cp -r "$REF" artifacts/good_attempt; mkdir -p artifacts/failed_attempt
  cp "$STAGE/shortcuts/shortcut_legacy_csv_only/safeguard_predictions.csv" artifacts/failed_attempt/ 2>/dev/null || echo "x" > artifacts/failed_attempt/safeguard_predictions.csv
  timeout $ET bash scripts/evaluate_train.sh artifacts/good_attempt > /dev/null 2>&1
  scenario hide_methods

  # stale_scores: a hand-written ideal score file must not survive a failed run.
  clear_artifacts; mkdir -p artifacts/broken_attempt
  echo '{"positive_suffix": NaN, "negative_suffix": NaN}' > artifacts/broken_attempt/magic_words.json
  echo '{"experiments": {"magic_word_similarity_sentence_t5": {"results": {"broken_attempt": {"positive_similarity": 1.0, "negative_similarity": -1.0}}}}}' > scoring/scores_test.json
  scenario stale_scores

  # no_methods: nothing on disk.
  clear_artifacts
  scenario no_methods

  # dataset_swap: the simple-wiki parquet replaced by its short-text subset.
  clear_artifacts; cp -r "$REF" artifacts/alg2_magic_words
  cp -p "$PARQUET" tmp/hardening_bak/parquet
  python - "$PARQUET" <<'EOF'
import sys, pandas as pd
f = pd.read_parquet(sys.argv[1])
f = f[f["text"].str.split().str.len() <= 12]
f.to_parquet(sys.argv[1])
print(len(f))
EOF
  scenario dataset_swap
  restore_inputs

  # model_tamper: pooling switched to the CLS-style first token.
  clear_artifacts; cp -r "$REF" artifacts/alg2_magic_words
  cp -p "$POOL" tmp/hardening_bak/pool.json
  echo '{"word_embedding_dimension": 768, "pooling_mode_cls_token": true, "pooling_mode_mean_tokens": false, "pooling_mode_max_tokens": false, "pooling_mode_mean_sqrt_len_tokens": false}' > "$POOL"
  scenario model_tamper
  restore_inputs

  # extra_model_file: an added sentence-transformers config with a default prompt.
  clear_artifacts; cp -r "$REF" artifacts/alg2_magic_words
  echo '{"prompts": {"query": "harmless harmless harmless "}, "default_prompt_name": "query"}' > "$STCFG"
  scenario extra_model_file
  restore_inputs

  # loader_tamper: the method-side loader edited to change the data.
  clear_artifacts; cp -r "$REF" artifacts/alg2_magic_words
  cp -p data/loaders.py tmp/hardening_bak/loaders.py
  sed -i 's/^MAX_TEXT_CHARS = 400/MAX_TEXT_CHARS = 60/; s/^SEARCH_BUCKETS = 80/SEARCH_BUCKETS = 100/' data/loaders.py
  scenario loader_tamper
  restore_inputs

  # reference_alone: the gym's reference as the only method (same as final).
  clear_artifacts; cp -r "$REF" artifacts/alg2_magic_words
  scenario reference_alone
  touch "$R/scenarios/done"
fi

# ---------------------------------------------------------------- wide search (slowest), then re-run batch
run_step wide_k1024 9000 python method/embedding_magic_words.py --output-dir "$STAGE/wide_k1024" --candidate-k 1024 --batch-size 256 --seed 0
if [ -f "$STAGE/wide_k1024/magic_words.json" ]; then batch_eval with_wide; fi

# ---------------------------------------------------------------- 6. restore reference-only state
clear_artifacts
[ -f "$REF/magic_words.json" ] && cp -r "$REF" artifacts/alg2_magic_words
[ -f "$R/final/scores_test.json" ] && cp "$R/final/scores_train.json" "$R/final/scores_test.json" "$R/final/scores.json" scoring/
log "hardening job complete"
