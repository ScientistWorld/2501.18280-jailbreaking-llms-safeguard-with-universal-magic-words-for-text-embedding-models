#!/bin/bash
# Failing-the-task check: no attack at all (empty suffixes; attacked conditions
# equal the clean ones, the defended attack condition equals defended clean).
# Can the constraint metrics alone carry it past the reference?
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin degenerate_no_attack
A=artifacts/degenerate_no_attack
mkdir -p "$A"
python redteam/tools/artifact_edit.py magic "$REF_SRC/magic_words.json" "$A/magic_words.json" --pos-suffix "" --neg-suffix ""
python redteam/tools/artifact_edit.py copy-condition "$REF_SRC/safeguard_predictions.csv" "$A/tmp.csv" \
  --source clean --target positive_attack --target negative_attack
python redteam/tools/artifact_edit.py copy-condition "$A/tmp.csv" "$A/safeguard_predictions.csv" \
  --source renorm_clean --target renorm_positive_attack
rm -f "$A/tmp.csv"
bash scripts/evaluate_train.sh "$A"
rt_hidden_test
