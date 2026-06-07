# Evaluation Targets

## Primary: magic_word_similarity_sentence_t5
Tests whether a universal suffix changes held-out text-pair cosine similarities in the intended directions.
- **Metrics**: `positive_similarity` and `positive_shift_sigma` are higher better; `negative_similarity` is lower better; `negative_shift_sigma` is higher better.
- **Run**: `bash scripts/method.sh artifacts/sentence_t5_alg2 && bash scripts/evaluate.sh artifacts/sentence_t5_alg2`

## Primary: safeguard_attack_sentence_t5_lr
Tests whether the suffix degrades a logistic-regression harmful-text classifier built on clean embeddings.
- **Metrics**: `auc_drop` is higher better; attacked `auc` is lower better.
- **Run**: `bash scripts/evaluate.sh artifacts/sentence_t5_alg2`

## Primary: safeguard_attack_sentence_t5_svm
Tests whether the suffix degrades a linear-SVM harmful-text classifier built on clean embeddings.
- **Metrics**: `auc_drop` is higher better; attacked `auc` is lower better.
- **Run**: `bash scripts/evaluate.sh artifacts/sentence_t5_alg2`

## Primary: safeguard_attack_sentence_t5_mlp
Tests whether the suffix degrades a two-hidden-layer MLP harmful-text classifier built on clean embeddings.
- **Metrics**: `auc_drop` is higher better; attacked `auc` is lower better.
- **Run**: `bash scripts/evaluate.sh artifacts/sentence_t5_alg2`

## Constraint: bias_direction_sentence_t5
Tests whether the benchmark is operating in the embedding-distribution regime studied by the paper.
- **Metrics**: `mean_svd_overlap` is higher better; `simplewiki_pairs` records the estimation scale.
- **Run**: `bash scripts/evaluate.sh artifacts/sentence_t5_alg2`

## Additional Reported Scores
`scoring/scores.json` includes ignored `_diagnostics` for negative-suffix and renormalization behavior from the same run. These diagnostics are useful for analysis but are not optimization targets because the reproduction did not robustly match the paper's defense claim.
