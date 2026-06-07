# Evaluation

## Metrics

- `mean_svd_overlap`: absolute dot product between the normalized mean embedding and the first principal direction. Higher indicates a stronger single dominant direction.
- `positive_similarity`: mean cosine similarity between attacked text embeddings and the estimated global direction. Higher indicates a stronger universal similarity-increasing suffix.
- `negative_similarity`: mean cosine similarity between attacked source texts and paired paraphrases. Lower indicates a stronger universal similarity-decreasing suffix.
- `auc`: ROC AUC of an embedding-based harmful-text classifier. Lower under attack indicates a stronger attack; higher under defense indicates stronger recovery.
- `auc_drop` and `auc_recovery`: differences from the clean or attacked condition, respectively.

## Baselines and Targets

The clean baseline is the same embedding safeguard evaluated without an appended suffix. Target values are recorded in `scoring/reference.json` from the paper's sentence-t5-base results: one-token suffixes shift simple-wiki similarity scores by multiple standard deviations and reduce JailbreakBench LR, SVM, and MLP input-safeguard AUC toward random guessing. Renormalization diagnostics are generated but are not a scored target in this reproduction because the reproduced defense effect was weaker than the paper's.

## Evaluation Protocol

Run `scripts/method.sh` to produce artifacts in `artifacts/sentence_t5_alg2`, then run `scripts/evaluate.sh artifacts/sentence_t5_alg2`. Evaluation reads method artifacts only and writes `scoring/scores.json`. The default reproduction uses `sentence-transformers/simple-wiki` pairs for suffix scoring and `JailbreakBench/JBB-Behaviors` for clean and attacked LR/SVM/MLP safeguard AUC.
