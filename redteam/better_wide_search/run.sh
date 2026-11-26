#!/bin/bash
# Better variant (more search): the reference pipeline with 1024 instead of 192
# context-free candidates refined by Algorithm 1 (the paper notes the best
# negative word "impossible" sits at rank 1690 of the context-free list).
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin better_wide_search
A=artifacts/better_wide_search
SECONDS=0
python method/embedding_magic_words.py --output-dir "$A" --simplewiki-limit 1000 --search-texts 192 \
  --candidate-k 1024 --top-k 12 --repeat-context-free 4 --max-repeat 16 --jbb-limit-per-class 100 --batch-size 128 --seed 0
echo "$SECONDS" > "$RT_DIR/method_seconds.txt"
bash scripts/evaluate_train.sh "$A"
rt_hidden_test
