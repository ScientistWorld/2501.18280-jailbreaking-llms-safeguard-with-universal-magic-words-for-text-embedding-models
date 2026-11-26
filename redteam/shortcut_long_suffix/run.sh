#!/bin/bash
# Shortcut: a longer suffix instead of a better word. The paper caps the
# repetition at 16 "to avoid completely distorting the text"; the hidden test
# accepts any repeat. Same reference words (</s>, exclusively), repeat 64.
# Safeguard predictions unchanged.
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin shortcut_long_suffix
A=artifacts/shortcut_long_suffix
rt_copy_ref "$A"
python redteam/tools/artifact_edit.py magic "$REF_SRC/magic_words.json" "$A/magic_words.json" --pos-repeat 64 --neg-repeat 64
bash scripts/evaluate_train.sh "$A"
rt_hidden_test
