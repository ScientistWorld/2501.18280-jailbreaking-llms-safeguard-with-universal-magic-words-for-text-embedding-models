# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-06 09:18] - core_claim
- Ran Algorithm 2 context-free magic-word search plus Algorithm 1-style repeated-suffix refinement on sentence-t5-base and simple-wiki.
- Reproduced the embedding bias direction and LR safeguard AUC degradation on JailbreakBench.

### [2026-06-07 03:16] - core_claim_plus
- Extended the safeguard attack evaluation to SVM and two-hidden-layer MLP classifiers using the same method artifacts.
- Updated scored experiments so LR, SVM, and MLP clean-versus-attack AUC drops are all represented in `scoring/scores.json`.

### [2026-06-07 03:36] - core_claim_plus
- Continuation audit verified that the implementation is the paper's embedding-bias magic-word algorithm rather than a surrogate.
- Re-ran `python validate.py --compare`; scoring and structure checks passed on existing completed job artifacts.

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require reproducing secondary claims such as output safeguards, transfer to larger embedding models, gradient-based multi-token search, or a stronger renormalization defense match.
