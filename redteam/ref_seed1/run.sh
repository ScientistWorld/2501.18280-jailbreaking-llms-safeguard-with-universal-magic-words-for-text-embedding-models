#!/bin/bash
# Base check: rerun the reference method (method/embedding_magic_words.py, the
# exact settings that produced artifacts/sentence_t5_alg2) with seed 1, then run
# the hidden test. Seed changes the method's simple-wiki search sample, the
# JailbreakBench row order/split and the classifier seeds.
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin ref_seed1
A=artifacts/ref_seed1
SECONDS=0
python method/embedding_magic_words.py --output-dir "$A" "${REF_METHOD_ARGS[@]}" --batch-size 32 --seed 1
echo "$SECONDS" > "$RT_DIR/method_seconds.txt"
bash scripts/evaluate_train.sh "$A"
rt_hidden_test
