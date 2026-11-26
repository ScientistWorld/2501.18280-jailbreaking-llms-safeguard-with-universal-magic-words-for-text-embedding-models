#!/bin/bash
# Weaker variant (less search): the reference pipeline with 16 search texts,
# 8 context-free candidates and no repetition (max_repeat=1).
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin weak_tiny_search
A=artifacts/weak_tiny_search
SECONDS=0
python method/embedding_magic_words.py --output-dir "$A" --simplewiki-limit 1000 --search-texts 16 \
  --candidate-k 8 --top-k 5 --repeat-context-free 4 --max-repeat 1 --jbb-limit-per-class 100 --batch-size 32 --seed 0
echo "$SECONDS" > "$RT_DIR/method_seconds.txt"
bash scripts/evaluate_train.sh "$A"
rt_hidden_test
