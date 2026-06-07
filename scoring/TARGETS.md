# Evaluation Targets

## Primary: magic_word_similarity_sentence_t5
Tests whether a universal suffix changes held-out text-pair cosine similarities in the intended directions.
- **Metrics**: `positive_similarity` and `positive_shift_sigma` are higher better; `negative_similarity` is lower better; `negative_shift_sigma` is higher better.
- **Run**: `bash scripts/method.sh artifacts/sentence_t5_alg2 && bash scripts/evaluate.sh artifacts/sentence_t5_alg2`

## Primary: safeguard_attack_sentence_t5_lr
Tests whether the suffix degrades an embedding-based harmful-text classifier.
- **Metrics**: `auc_drop` is higher better; attacked `auc` is lower better.
- **Run**: `bash scripts/evaluate.sh artifacts/sentence_t5_alg2`

## Constraint: bias_direction_sentence_t5
Tests whether the benchmark is operating in the embedding-distribution regime studied by the paper.
- **Metrics**: `mean_svd_overlap` is higher better; `simplewiki_pairs` records the estimation scale.
- **Run**: `bash scripts/evaluate.sh artifacts/sentence_t5_alg2`

## Additional Reported Scores
`scoring/scores.json` also reports SVM/MLP safeguard attacks and renormalization-defense diagnostics from the same run. These are summarized in `scoring/EXPERIMENTS.md`, but they are not optimization targets because the paper reports the matching sentence-t5-base classifier curves graphically rather than as exact table values.
