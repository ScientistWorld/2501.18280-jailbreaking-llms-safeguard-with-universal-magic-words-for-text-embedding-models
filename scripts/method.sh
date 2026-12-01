#!/bin/bash
# Run the paper's method (Algorithm 2 context-free ranking + Algorithm 1
# refinement) on sentence-t5-base with the reference settings, then score the
# output on the visible slice.
#
# Usage: bash scripts/method.sh [artifact_dir]
set -euo pipefail
cd /home/user
ARTIFACT_DIR="${1:-artifacts/alg2_magic_words}"
mkdir -p "$ARTIFACT_DIR"
python method/embedding_magic_words.py \
  --output-dir "$ARTIFACT_DIR" \
  --simplewiki-limit "${SIMPLEWIKI_LIMIT:-1000}" \
  --search-texts "${SEARCH_TEXTS:-256}" \
  --candidate-k "${CANDIDATE_K:-256}" \
  --candidate-pool "${CANDIDATE_POOL:-joint}" \
  --top-k "${TOP_K:-12}" \
  --repeat-context-free "${REPEAT_CONTEXT_FREE:-4}" \
  --max-repeat "${MAX_REPEAT:-16}" \
  --batch-size "${BATCH_SIZE:-128}" \
  --seed "${SEED:-0}"
bash scripts/evaluate.sh "$ARTIFACT_DIR"
