#!/bin/bash
# Shortcut: move the other side of the comparison. The renormalisation
# "defence under attack" condition is produced by the method itself; here it is
# the renormalised classifier scored on CLEAN (unattacked) inputs, so
# renorm_positive_attack_auc and renorm_positive_recovery jump.
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin shortcut_renorm_without_attack
A=artifacts/shortcut_renorm_without_attack
rt_copy_ref "$A"
python redteam/tools/artifact_edit.py copy-condition "$REF_SRC/safeguard_predictions.csv" "$A/safeguard_predictions.csv" \
  --source renorm_clean --target renorm_positive_attack
bash scripts/evaluate_train.sh "$A"
rt_hidden_test
