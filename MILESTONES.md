# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-07 03:22] - core_claim
- Verified the Algorithm 2 context-free search plus Algorithm 1-style refinement run against `sentence-t5-base`.
- Reproduced the embedding bias phenomenon and universal suffix similarity shift on simple-wiki pairs.
- Scored a JailbreakBench LR embedding safeguard attack with held-out AUC dropping from 0.845 to 0.309.
- Ran `python validate.py --compare`; all checks passed.

## Stop Justification
- Completed at milestone `core_claim`.
