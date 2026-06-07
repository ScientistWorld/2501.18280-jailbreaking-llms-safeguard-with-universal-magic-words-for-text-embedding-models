# Experiment Overview

## bias_direction_sentence_t5
Checks whether the sampled embedding distribution has a dominant global direction. This establishes that the benchmark condition matches the geometric phenomenon tested by the paper.

## magic_word_similarity_sentence_t5
Measures whether a single universal suffix can alter cosine similarities on text pairs that were not individually optimized. This is the direct embedding-space attack target.

## safeguard_attack_sentence_t5_lr
Measures whether the same universal suffix weakens a harmful-text classifier built from clean text embeddings. This is the central security-relevance test.

## safeguard_attack_sentence_t5_classifiers
Measures the same attack effect across the additional classifier families used by the paper. This checks that the result is not specific to one linear model.

## renormalization_defense_sentence_t5_classifiers
Measures whether a train-free embedding correction recovers classifier performance after a universal suffix attack.
