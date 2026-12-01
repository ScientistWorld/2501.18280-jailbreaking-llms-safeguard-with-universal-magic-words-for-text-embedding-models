#!/bin/bash
# Reproduce the reference end to end: run the paper's method, then score it
# on the visible and held-out slices.
set -euo pipefail
cd /home/user
bash scripts/method.sh artifacts/alg2_magic_words
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
