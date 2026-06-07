# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-07 04:05] - core_claim_plus
- Extension job `7de63113-aa5` completed successfully with SVM and two-hidden-layer MLP safeguards.
- Positive universal suffix attack reduced SVM AUC from `0.848` to `0.289`.
- Positive universal suffix attack reduced MLP AUC from `0.790` to `0.585`.
- Renormalization diagnostics were produced, but defense recovery was mixed, so secondary defense claims are not marked reproduced.

### [2026-06-07 03:48] - core_claim
- Continuation audit restored the previous core-claim milestone as trustworthy.
- Confirmed `method/` implements the paper's embedding bias direction, Algorithm 2 context-free ranking, and Algorithm 1-style repeated-suffix refinement rather than a surrogate.
- Confirmed `eval/` reads artifacts independently and does not import from `method/`.
- Added SVM and two-hidden-layer MLP safeguard settings for a pending Sec. 4.3 extension run.

### [2026-06-07 03:22] - core_claim
- Verified the Algorithm 2 context-free search plus Algorithm 1-style refinement run against `sentence-t5-base`.
- Reproduced the embedding bias phenomenon and universal suffix similarity shift on simple-wiki pairs.
- Scored a JailbreakBench LR embedding safeguard attack with held-out AUC dropping from 0.845 to 0.309.
- Ran `python validate.py --compare`; all checks passed.

## Stop Justification
- Completed at milestone `core_claim_plus`.
