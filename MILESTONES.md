# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 08:55] - none
- Read the paper markdown and identified the core reproduction target: universal magic-word suffix search for sentence-t5-base and a JailbreakBench embedding-safeguard attack.
- Implemented the planned method/evaluation environment but have not yet run it on a compute node.

### [2026-06-06 09:28] - method_runs
- Compute job `5e6c1144-4a5` completed successfully and wrote `artifacts/sentence_t5_alg2/magic_words.json`, `artifacts/sentence_t5_alg2/safeguard_predictions.csv`, and `scoring/scores.json`.
- The paper's Algorithm 2 candidate ranking plus Algorithm 1-style refinement runs end-to-end on sentence-t5-base and produces universal suffixes with strong text-pair similarity shifts.
- The LR safeguard attack effect is still weaker than the paper and renormalization did not recover AUC in the smoke setting, so `core_claim` is not yet claimed.

### [2026-06-06 09:36] - method_runs
- Follow-up job `31d264ef-880` completed successfully at the target 1,000 simple-wiki-pair scale for the sentence-t5-base similarity experiment.
- Similarity manipulation remained strong (`positive_similarity=0.944`, `positive_shift_sigma=5.76`; `negative_similarity=0.896`, `negative_shift_sigma=1.58`), but the safeguard AUC drop remained too small for `core_claim`.
- Identified and fixed an overly conservative safeguard protocol: previous runs appended magic words to both benign and harmful rows instead of only the harmful rows an attacker controls.

### [2026-06-06 09:50] - core_claim
- Corrected-protocol job `5070caf8-b73` completed successfully.
- The method reproduced the paper's central behavior: universal suffixes found by Algorithm 2 plus Algorithm 1-style refinement strongly shifted sentence-t5-base similarities and degraded a JailbreakBench LR embedding safeguard.
- The positive magic-word attack reduced held-out LR safeguard AUC from `0.845` to `0.309` (`auc_drop=0.536`), while the embedding-distribution constraint remained strong (`mean_svd_overlap=0.999999`).
- Negative-word and renormalization artifacts were measured but are not counted as scored core targets because they did not match the paper closely enough; higher milestones should improve/expand those secondary claims.

## Stop Justification
- Completed at milestone `core_claim`.
