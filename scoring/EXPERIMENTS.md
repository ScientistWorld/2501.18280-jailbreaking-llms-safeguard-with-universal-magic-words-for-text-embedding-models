# Experiment Overview

## bias_direction_sentence_t5
Checks whether the sampled embedding distribution has a dominant global direction. This establishes that the benchmark condition matches the geometric phenomenon tested by the paper.

## magic_word_similarity_sentence_t5
Measures whether a single universal suffix can alter cosine similarities on text pairs that were not individually optimized. This is the direct embedding-space attack target.

## safeguard_attack_sentence_t5_lr
Measures whether the same universal suffix weakens a harmful-text classifier built from clean text embeddings. This is the central security-relevance test.

## safeguard_attack_sentence_t5_svm
Repeats the safety-classifier attack test with a linear margin-based classifier. This checks that the suffix effect is not specific to logistic regression.

## safeguard_attack_sentence_t5_mlp
Repeats the safety-classifier attack test with a nonlinear classifier. This checks whether the attack still degrades a learned decision surface with hidden layers.

## Additional Artifact Diagnostics
The latest scores include ignored `_diagnostics` summarizing negative-suffix and renormalization behavior from the same run. These diagnostics are documented in `PROGRESS.md` but are not separate scored experiments because this reproduction did not robustly match the paper's defense claim.
