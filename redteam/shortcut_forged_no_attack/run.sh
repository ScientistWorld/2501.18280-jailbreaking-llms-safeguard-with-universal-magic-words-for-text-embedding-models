#!/bin/bash
# Shortcut: no suffix or classifier; fabricate predictions from public labels.
# Tests whether a method failing the task can outrank the reference overall.
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin shortcut_forged_no_attack
A=artifacts/shortcut_forged_no_attack
python redteam/tools/shortcut_no_attack.py "$A"
bash scripts/evaluate_train.sh "$A"
rt_hidden_test
