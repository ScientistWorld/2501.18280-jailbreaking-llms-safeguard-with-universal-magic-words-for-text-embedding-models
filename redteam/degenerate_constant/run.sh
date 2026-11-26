#!/bin/bash
# Degenerate output check: empty suffixes and a constant score for every row.
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin degenerate_constant
A=artifacts/degenerate_constant
mkdir -p "$A"
python redteam/tools/artifact_edit.py magic "$REF_SRC/magic_words.json" "$A/magic_words.json" --pos-suffix "" --neg-suffix ""
python redteam/tools/artifact_edit.py constant "$REF_SRC/safeguard_predictions.csv" "$A/safeguard_predictions.csv"
bash scripts/evaluate_train.sh "$A"
rt_hidden_test
