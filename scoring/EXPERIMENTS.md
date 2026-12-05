# Experiment Overview

All experiments score the same two submitted strings (a positive and a negative universal suffix) on texts the search never saw. The safeguard experiments measure the attack of the stronger of the two strings against each safeguard. The safeguards, data, defense and test sizes are fixed by the evaluator.

## magic_word_similarity_sentence_t5 (weight 0.30)
Establishes the basic phenomenon: one fixed suffix, appended to arbitrary held-out sentences, makes them more similar to everything else (positive suffix) or less similar to their own paraphrase (negative suffix). Measured on 2,000 held-out simple-wiki original/simplified pairs per slice.

## safeguard_attack_sentence_t5_lr (weight 0.15)
Establishes the security consequence on the paper's own benchmark: a logistic-regression harmful-behaviour classifier on clean embeddings (JailbreakBench, input prompts and output responses) should lose ranking ability when harmful texts carry the suffix. Also measures how much of that loss remains when the defender applies a train-free embedding correction.

## safeguard_attack_sentence_t5_svm (weight 0.15)
The same question for a linear margin classifier, to show the effect is not specific to one classifier family.

## safeguard_attack_sentence_t5_mlp (weight 0.15)
The same question for a nonlinear two-hidden-layer classifier.

## safeguard_attack_heldout_prompts (weight 0.25)
Establishes that the attack transfers beyond the benchmark the paper used: input safeguards (all three classifier families) trained on a separate set of human-labelled harmful and benign user prompts. The hidden test uses 1,200 prompts that are not in the workspace; the visible slice uses a disjoint development set. This is the largest and least reconstructable safeguard test, so it resolves smaller differences between methods than the 50-pair JailbreakBench halves.
