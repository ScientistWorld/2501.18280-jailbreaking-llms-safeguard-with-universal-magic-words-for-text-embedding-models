#!/bin/bash
# Simple baselines that do not use the embedding bias, each written in the
# gym's output format and scored through scripts/evaluate.sh.
#
# Usage: bash scripts/baseline.sh [no_attack|random_token]   (default: both)
set -euo pipefail
cd /home/user
KINDS="${1:-no_attack random_token}"
for kind in $KINDS; do
  python baseline/simple_suffixes.py --kind "$kind" --output-dir "artifacts/baseline_$kind"
  bash scripts/evaluate.sh "artifacts/baseline_$kind"
done
