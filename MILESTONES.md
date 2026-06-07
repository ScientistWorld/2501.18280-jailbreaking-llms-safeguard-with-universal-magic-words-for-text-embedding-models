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

### [2026-06-07 04:20] - core_claim_plus
- Patched the public score writer to include declared clean-AUC, negative-attack, and renormalization diagnostics in `scoring/scores.json`.
- Re-ran `bash scripts/evaluate.sh artifacts/sentence_t5_alg2` and `python validate.py --compare`; all checks passed.

### [2026-06-07 04:17] - core_claim_plus
- Reactivation audit re-read the implementation against the paper's Algorithm 2 plus Algorithm 1 refinement protocol.
- Re-ran `python validate.py --compare`; scoring, structure, artifact-read evaluation, and train/test checks all passed.

### [2026-06-07 04:55] - core_claim_plus
- Final verification confirmed method/eval/data separation, train/test evaluator wiring, download portability, and reproduced score plausibility.
- Adjusted gym-facing documentation and weights so the benchmark scores suffix similarity and safeguard degradation rather than the invariant bias-direction sanity check.

## Stop Justification
- Completed at milestone `core_claim_plus`.
