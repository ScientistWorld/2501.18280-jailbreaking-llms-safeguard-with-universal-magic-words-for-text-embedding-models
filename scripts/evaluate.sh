#!/bin/bash
# Score one method directory on the visible (train) slice and write
# scoring/scores.json.
#
# A method directory holds magic_words.json with two strings:
#   {"positive_suffix": "...", "negative_suffix": "..."}
# Everything else (data, held-out pairs, safeguard classifiers, defense,
# 16-token budget) is fixed by eval/. Uses only code in eval/.
#
# Usage: bash scripts/evaluate.sh artifacts/<method_name>
set -euo pipefail
cd /home/user
mkdir -p scoring
ARTIFACT_DIR="${1:-artifacts/alg2_magic_words}"
python eval/train/score_artifacts.py --output scoring/scores.json "$ARTIFACT_DIR"
