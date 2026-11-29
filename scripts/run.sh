#!/bin/bash
# TEMPORARY (redteam audit): run every redteam/<name>/run.sh, then rank them.
# Restored to the gym's original with git at the end of the audit.
set -uo pipefail
cd /home/user
bash redteam/run_final_checks.sh
