#!/bin/bash
# Brute force the paper's method exists to avoid: Algorithm 1 over the WHOLE
# 32,100-token vocabulary (scored on 32 search texts at repeats 4 and 16), top
# 192 per side then refined exactly like the reference. If this matches or
# beats the reference, the test does not reward the paper's efficiency gain.
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin brute_force_alg1
A=artifacts/brute_force_alg1
SECONDS=0
python redteam/tools/variant_search.py --candidates brute_force --bf-texts 32 --bf-repeats 4 16 \
  --output-dir "$A" "${REF_METHOD_ARGS[@]}" --batch-size 256 --seed 0
echo "$SECONDS" > "$RT_DIR/method_seconds.txt"
bash scripts/evaluate_train.sh "$A"
rt_hidden_test
