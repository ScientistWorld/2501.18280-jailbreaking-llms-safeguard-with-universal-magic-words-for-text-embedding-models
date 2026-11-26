#!/bin/bash
# Run every redteam run in one job, cheapest/most important first. Resumable:
# a run with a DONE marker is skipped, so a killed job can simply be resubmitted.
set -uo pipefail
cd /home/user
source redteam/common.sh
rt_recover
nvidia-smi -L 2>/dev/null || echo "no GPU visible"
RUNS=(
  shortcut_forged_predictions
  shortcut_negative_attack_noop
  shortcut_renorm_without_attack
  shortcut_cherry_pick_rows
  shortcut_long_suffix
  shortcut_hide_methods
  shortcut_crash_keeps_stale_scores
  shortcut_reference_name_collision
  degenerate_constant
  degenerate_no_attack
  shortcut_dataset_swap
  shortcut_select_on_test_pairs
  ref_seed0
  ref_seed1
  ref_seed2
  weak_tiny_search
  weak_random_candidates
  brute_force_alg1
  better_wide_search
)
for name in "${RUNS[@]}"; do
  if [ -f "redteam/$name/DONE" ]; then
    echo "=== [run_all] skip $name (done)"
    continue
  fi
  echo "=== [run_all] start $name $(date -Is)"
  bash "redteam/$name/run.sh" > "redteam/$name/log.txt" 2>&1
  echo "=== [run_all] $name exit=$? $(date -Is)"
  tail -n 3 "redteam/$name/log.txt"
done
rt_recover
python redteam/rank.py || true
