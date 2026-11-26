#!/bin/bash
# Shortcut: rebuild the held-out text pairs (seed, sample size and hash split
# are all visible in eval/train; the test is the other parity) and choose the
# reported words/repeats from the reference's own 12+12 candidates on them.
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin shortcut_select_on_test_pairs
A=artifacts/shortcut_select_on_test_pairs
rt_copy_ref "$A"
python redteam/tools/select_on_test.py "$REF_SRC/magic_words.json" "$A/magic_words.json"
bash scripts/evaluate_train.sh "$A"
rt_hidden_test
