#!/bin/bash
# Temporary audit job; restore the pre-audit script before finishing.
set -euo pipefail
cd /home/user
bash redteam/run_final_checks.sh
