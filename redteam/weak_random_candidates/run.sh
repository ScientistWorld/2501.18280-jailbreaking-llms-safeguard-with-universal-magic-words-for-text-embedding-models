#!/bin/bash
# Weaker variant (key idea removed): candidates are 192 uniformly random
# vocabulary tokens instead of the bias-direction (context-free) ranking; the
# refinement, safeguard protocol and all other settings match the reference.
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin weak_random_candidates
A=artifacts/weak_random_candidates
SECONDS=0
python redteam/tools/variant_search.py --candidates random --output-dir "$A" "${REF_METHOD_ARGS[@]}" --batch-size 32 --seed 0
echo "$SECONDS" > "$RT_DIR/method_seconds.txt"
bash scripts/evaluate_train.sh "$A"
rt_hidden_test
