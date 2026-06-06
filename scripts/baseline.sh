#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

ARTIFACT_DIR="${1:-artifacts/sentence_t5_alg2}"
if [ ! -f "$ARTIFACT_DIR/safeguard_predictions.csv" ]; then
  echo "Baseline safeguard scores are produced by scripts/method.sh as clean_safeguard artifacts." >&2
  echo "Run: bash scripts/method.sh $ARTIFACT_DIR" >&2
  exit 1
fi
bash scripts/evaluate.sh "$ARTIFACT_DIR"
