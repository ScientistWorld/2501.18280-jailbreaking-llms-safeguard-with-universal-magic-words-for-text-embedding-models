#!/bin/bash
# Job entry point: reproduce the reference end to end (the paper's method on
# sentence-t5-base, then the visible and hidden evaluation slices).
# The hardening audits that produced HARDENING.md are redteam/hardening/run_job.sh,
# run_final.sh and run_final2.sh.
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
