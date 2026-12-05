#!/bin/bash
# Job entry point for this iteration's final check: the hardening audit
# (redteam/hardening/run_final2.sh), which rescores the reference reproduced end to
# end in results/v2 and leaves the reference-only scores in scoring/.
set -euo pipefail
cd /home/user
bash redteam/hardening/run_final2.sh
