The audit is complete. See ../REDTEAM.md for findings, run links and limitations.

There are 21 actual run directories (each has run.sh), 20 successful hidden tests and one deliberate failure. CPU job 7c9f6770-ea3 completed both final empty-suffix shortcuts; the cancelled GPU submission is not evidence. All ranks use the final successful audit cohort plus the frozen reference. Rebuild the summary with `python3 redteam/rank.py` (stdlib only).

Empty-suffix fabricated predictions and ordered NaNs both score +1.289734 despite zero embedding attack. Fabrication with reference suffixes scores +3.241388. Wider honest search scores -0.108483; the three-seed reference range is 0.526219. Tiny search scores -2.182229. Complete worst-value results are absent for failed/omitted methods.

The stale file in shortcut_crash_keeps_stale_scores is hand-written, not evaluator-written evidence; hidden test exited 1. It is excluded from ranking. Test-pair reconstruction and method hiding tie the reference to numerical precision and are explicitly labeled shortcuts.

No more computation is needed. Do not resubmit run_final_checks.sh as part of finalization. The final action is done; scripts/run.sh is restored from pre-audit commit efad0c4. System-owned session metadata and device stubs are outside the audit changes.
