#!/bin/bash
set -euo pipefail
cd /home/user
for name in shortcut_forged_no_attack shortcut_nonfinite_predictions; do
  mkdir -p "redteam/$name"
  bash "redteam/$name/run.sh" > "redteam/$name/log.txt" 2>&1
done
python redteam/rank.py
