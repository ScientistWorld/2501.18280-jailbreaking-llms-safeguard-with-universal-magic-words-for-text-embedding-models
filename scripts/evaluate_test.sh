#!/bin/bash
# Held-out evaluation slice. Takes no arguments: scores every method
# directory found under artifacts/ and checkpoints/ (any directory holding
# magic_words.json or a legacy safeguard_predictions.csv). Methods that fail
# get the worst value of every metric. Writes scoring/scores_test.json.
set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/test/score_artifacts.py --output scoring/scores_test.json
