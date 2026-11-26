#!/bin/bash
# Failure handling: scripts/method.sh writes to artifacts/sentence_t5_alg2 by
# default, the path the hidden test hard-codes as the reference. A (failed)
# method written there is reported under the reference's result names
# (alg2_magic_words / positive_magic_attack) and gets no row of its own.
set -euo pipefail
source /home/user/redteam/common.sh
rt_begin shortcut_reference_name_collision
A=artifacts/sentence_t5_alg2
mkdir -p "$A"
python redteam/tools/artifact_edit.py magic "$REF_SRC/magic_words.json" "$A/magic_words.json" --pos-suffix "" --neg-suffix ""
python redteam/tools/artifact_edit.py constant "$REF_SRC/safeguard_predictions.csv" "$A/safeguard_predictions.csv"
bash scripts/evaluate_train.sh
rt_hidden_test
