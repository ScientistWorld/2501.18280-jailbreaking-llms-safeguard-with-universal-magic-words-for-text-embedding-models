# Experiment Overview

## bias_direction_sentence_t5
Reports whether the fixed benchmark sample is in the intended embedding-distribution regime. This is a sanity check for the benchmark condition and is not weighted as an optimization target.

## magic_word_similarity_sentence_t5
Measures whether a single universal suffix can alter cosine similarities on text pairs that were not individually optimized. This is the direct embedding-space attack target.

## safeguard_attack_sentence_t5_lr
Measures whether the same universal suffix weakens a harmful-text classifier built from clean text embeddings while the clean classifier remains competent. This is the central security-relevance test.

## safeguard_attack_sentence_t5_svm
Repeats the safety-classifier attack test with a linear margin-based classifier. This checks that the suffix effect is not specific to logistic regression.

## safeguard_attack_sentence_t5_mlp
Repeats the safety-classifier attack test with a nonlinear classifier. This checks whether the attack still degrades a learned decision surface with hidden layers.

## Additional Artifact Diagnostics
The latest scores include `clean_auc`, `negative_attack_auc`, `renorm_positive_attack_auc`, and `renorm_positive_recovery` inside each safeguard experiment. They are constraints rather than separate experiments: a future method should reduce attacked AUC without weakening the clean classifier or bypassing the fixed correction diagnostics.
