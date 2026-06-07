#!/bin/bash
# Held-out evaluation slice for final method scoring.
#
# Usage:
#   bash scripts/evaluate_test.sh [artifact_dir ...]
#
# With no artifact_dir arguments, this scores every method recorded by
# scoring/scores_train.json. If train scores are absent, it falls back to the
# same artifact-directory enumeration used by the train evaluator.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/test/score_artifacts.py --output scoring/scores_test.json "$@"
