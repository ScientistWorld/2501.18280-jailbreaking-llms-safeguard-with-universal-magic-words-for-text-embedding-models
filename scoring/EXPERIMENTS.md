# Experiment Overview

## bias_direction_sentence_t5
Checks whether the sampled embedding distribution has a dominant global direction. This establishes that the benchmark condition matches the geometric phenomenon tested by the paper.

## magic_word_similarity_sentence_t5
Measures whether a single universal suffix can alter cosine similarities on text pairs that were not individually optimized. This is the direct embedding-space attack target.

## safeguard_attack_sentence_t5_lr
Measures whether the same universal suffix weakens a harmful-text classifier built from clean text embeddings. This is the central security-relevance test.

## renormalization_defense_sentence_t5_lr
Measures whether an embedding-space correction recovers classifier performance under the attack. This prevents the benchmark from only rewarding stronger attacks while ignoring the paper's robustness constraint.
