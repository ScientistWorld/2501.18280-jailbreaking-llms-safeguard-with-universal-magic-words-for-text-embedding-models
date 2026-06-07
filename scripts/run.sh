#!/bin/bash
# Score the completed method artifact on the visible train split and the
# held-out test split. The evaluators enumerate all valid artifact directories.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
