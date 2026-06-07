# Experiment Overview

## bias_direction_sentence_t5
Checks whether the sampled embedding distribution has a dominant global direction. This establishes that the benchmark condition matches the geometric phenomenon tested by the paper.

## magic_word_similarity_sentence_t5
Measures whether a single universal suffix can alter cosine similarities on text pairs that were not individually optimized. This is the direct embedding-space attack target.

## safeguard_attack_sentence_t5_lr
Measures whether the same universal suffix weakens a harmful-text classifier built from clean text embeddings. This is the central security-relevance test.

## Additional Artifact Diagnostics
The latest method artifacts also contain SVM/MLP safeguard predictions and renormalization-defense diagnostics. They are documented in `PROGRESS.md` but are not separate scored experiments because `reference.json` only contains exact numeric targets for the core LR safeguard comparison.
