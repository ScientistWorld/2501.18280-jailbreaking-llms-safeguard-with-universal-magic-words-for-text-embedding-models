#!/bin/bash
# Visible evaluation slice for method development.
#
# Usage:
#   bash scripts/evaluate_train.sh                  # every method under artifacts/ and checkpoints/
#   bash scripts/evaluate_train.sh artifacts/<name> # only the given method directories
#
# Writes scoring/scores_train.json.
set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/train/score_artifacts.py --output scoring/scores_train.json "$@"
