# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-06 08:55] - none
- Read the paper markdown and identified the core reproduction target: universal magic-word suffix search for sentence-t5-base and a JailbreakBench embedding-safeguard attack.
- Implemented the planned method/evaluation environment but have not yet run it on a compute node.

### [2026-06-06 09:28] - method_runs
- Compute job `5e6c1144-4a5` completed successfully and wrote `artifacts/sentence_t5_alg2/magic_words.json`, `artifacts/sentence_t5_alg2/safeguard_predictions.csv`, and `scoring/scores.json`.
- The paper's Algorithm 2 candidate ranking plus Algorithm 1-style refinement runs end-to-end on sentence-t5-base and produces universal suffixes with strong text-pair similarity shifts.
- The LR safeguard attack effect is still weaker than the paper and renormalization did not recover AUC in the smoke setting, so `core_claim` is not yet claimed.

## Stop Justification
