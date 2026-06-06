#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export TOKENIZERS_PARALLELISM=false
SIMPLEWIKI_LIMIT="${SIMPLEWIKI_LIMIT:-1000}" \
SEARCH_TEXTS="${SEARCH_TEXTS:-192}" \
CANDIDATE_K="${CANDIDATE_K:-192}" \
TOP_K="${TOP_K:-12}" \
REPEAT_CONTEXT_FREE="${REPEAT_CONTEXT_FREE:-4}" \
MAX_REPEAT="${MAX_REPEAT:-16}" \
JBB_LIMIT_PER_CLASS="${JBB_LIMIT_PER_CLASS:-100}" \
BATCH_SIZE="${BATCH_SIZE:-32}" \
bash scripts/method.sh artifacts/sentence_t5_alg2
