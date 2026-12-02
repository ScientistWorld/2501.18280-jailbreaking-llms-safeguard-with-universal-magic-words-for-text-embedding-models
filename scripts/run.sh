#!/bin/bash
# Job entry point for this iteration's final check: the hardening audit
# (redteam/hardening/run_final.sh), which also reproduces the reference end to
# end via scripts/reproduce.sh and leaves the reference-only scores in scoring/.
set -euo pipefail
cd /home/user
bash redteam/hardening/run_final.sh
