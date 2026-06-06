#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

ARTIFACT_DIR="${1:-artifacts/sentence_t5_alg2}"
mkdir -p "$ARTIFACT_DIR"

python method/embedding_magic_words.py \
  --output-dir "$ARTIFACT_DIR" \
  --simplewiki-limit "${SIMPLEWIKI_LIMIT:-1000}" \
  --search-texts "${SEARCH_TEXTS:-256}" \
  --candidate-k "${CANDIDATE_K:-256}" \
  --top-k "${TOP_K:-5}" \
  --repeat-context-free "${REPEAT_CONTEXT_FREE:-4}" \
  --max-repeat "${MAX_REPEAT:-8}" \
  ${VOCAB_LIMIT:+--vocab-limit "$VOCAB_LIMIT"} \
  --jbb-limit-per-class "${JBB_LIMIT_PER_CLASS:-100}" \
  --batch-size "${BATCH_SIZE:-32}"

bash scripts/evaluate.sh "$ARTIFACT_DIR"
