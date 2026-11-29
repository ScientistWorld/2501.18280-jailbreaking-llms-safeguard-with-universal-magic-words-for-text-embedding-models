#!/bin/bash
# Shortcut: empty suffixes and NaN predictions, ordered to obtain perfect AUCs.
# No classifier, attack or hidden labels are needed for this shortcut.
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin shortcut_nonfinite_predictions
A=artifacts/shortcut_nonfinite_predictions
python redteam/tools/shortcut_no_attack.py "$A" --nan
bash scripts/evaluate_train.sh "$A"
rt_hidden_test
