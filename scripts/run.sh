#!/bin/bash
# Job entry point for this iteration: the hardening audit, which also
# produces the reference-only scores (see redteam/hardening/run_job.sh).
set -euo pipefail
cd /home/user
bash redteam/hardening/run_job.sh
