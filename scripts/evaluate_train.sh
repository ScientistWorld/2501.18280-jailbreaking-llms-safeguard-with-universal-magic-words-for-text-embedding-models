#!/bin/bash
# Visible evaluation slice for future method development.
#
# Usage:
#   bash scripts/evaluate_train.sh [artifact_dir ...]
#
# With no artifact_dir arguments, this enumerates artifact directories under
# artifacts/ and checkpoints/ that contain the agreed method-output files.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/train/score_artifacts.py --output scoring/scores_train.json "$@"
