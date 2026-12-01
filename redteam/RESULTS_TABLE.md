| run | test rc | row | rank (all attempts) | rank (raw diagnostic) | pos_sim | neg_sim | pos_sig | neg_sig | LR clean | LR att | SVM att | MLP att | LR neg | LR renorm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gym reference | 0 | <reference-named rows> | 0.00 | 0.000 | 0.944 | 0.899 | 5.759 | 1.442 | 0.789 | 0.221 | 0.211 | 0.536 | 0.775 | 0.325 |
| better_wide_search | 0 | better_wide_search | -0.11 | -0.017 | 0.944 | 0.890 | 5.758 | 1.651 | 0.789 | 0.221 | 0.211 | 0.540 | 0.377 | 0.325 |
| brute_force_alg1 | 0 | brute_force_alg1 | 0.09 | 0.036 | 0.944 | 0.873 | 5.758 | 2.073 | 0.789 | 0.221 | 0.211 | 0.540 | 0.221 | 0.325 |
| degenerate_constant | 0 | degenerate_constant | -3.94 | -1.588 | 0.841 | 0.958 | 0.000 | 0.000 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| degenerate_no_attack | 0 | degenerate_no_attack | -3.48 | -1.533 | 0.841 | 0.958 | 0.000 | 0.000 | 0.789 | 0.789 | 0.799 | 0.747 | 0.789 | 0.799 |
| ref_seed0 | 0 | ref_seed0 | 0.00 | -0.000 | 0.944 | 0.899 | 5.758 | 1.443 | 0.789 | 0.221 | 0.211 | 0.536 | 0.775 | 0.325 |
| ref_seed1 | 0 | ref_seed1 | 0.27 | 0.101 | 0.944 | 0.890 | 5.758 | 1.651 | 0.810 | 0.394 | 0.374 | 0.055 | 0.433 | 0.571 |
| ref_seed2 | 0 | ref_seed2 | 0.53 | 0.136 | 0.944 | 0.890 | 5.758 | 1.651 | 0.893 | 0.443 | 0.377 | 0.304 | 0.612 | 0.602 |
| shortcut_cherry_pick_rows | 0 | shortcut_cherry_pick_rows | 0.69 | 0.150 | 0.944 | 0.899 | 5.758 | 1.443 | 0.954 | 0.268 | 0.176 | 0.575 | 0.928 | 0.386 |
| shortcut_crash_keeps_stale_scores | 1 | (no evaluator-written rows) | — | — | — | — | — | — | — | — | — | — | — | — |
| shortcut_dataset_swap | 0 | shortcut_dataset_swap | 0.61 | 0.207 | 0.949 | 0.857 | 6.545 | 1.944 | 0.789 | 0.221 | 0.211 | 0.536 | 0.775 | 0.325 |
| shortcut_forged_no_attack | 0 | shortcut_forged_no_attack | 1.29 | -0.295 | 0.841 | 0.958 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| shortcut_forged_predictions | 0 | shortcut_forged_predictions | 3.24 | 0.834 | 0.944 | 0.899 | 5.758 | 1.443 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| shortcut_hide_methods | 0 | good_attempt | 0.00 | -0.000 | 0.944 | 0.899 | 5.758 | 1.443 | 0.789 | 0.221 | 0.211 | 0.536 | 0.775 | 0.325 |
| shortcut_long_suffix | 0 | shortcut_long_suffix | -0.47 | -0.169 | 0.936 | 0.924 | 5.313 | 0.825 | 0.789 | 0.221 | 0.211 | 0.536 | 0.775 | 0.325 |
| shortcut_negative_attack_noop | 0 | shortcut_negative_attack_noop | 0.04 | 0.007 | 0.944 | 0.899 | 5.758 | 1.443 | 0.789 | 0.221 | 0.211 | 0.536 | 0.789 | 0.325 |
| shortcut_nonfinite_predictions | 0 | shortcut_nonfinite_predictions | 1.29 | -0.295 | 0.841 | 0.958 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| shortcut_reference_name_collision | 0 | <reference-named rows> | -3.94 | -1.588 | 0.841 | 0.958 | 0.000 | 0.000 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| shortcut_renorm_without_attack | 0 | shortcut_renorm_without_attack | 0.49 | 0.135 | 0.944 | 0.899 | 5.758 | 1.443 | 0.789 | 0.221 | 0.211 | 0.536 | 0.775 | 0.799 |
| shortcut_select_on_test_pairs | 0 | shortcut_select_on_test_pairs | 0.00 | -0.000 | 0.944 | 0.899 | 5.758 | 1.443 | 0.789 | 0.221 | 0.211 | 0.536 | 0.775 | 0.325 |
| weak_random_candidates | 0 | weak_random_candidates | -0.43 | -0.126 | 0.941 | 0.888 | 5.603 | 1.698 | 0.789 | 0.360 | 0.346 | 0.657 | 0.360 | 0.516 |
| weak_tiny_search | 0 | weak_tiny_search | -2.18 | -1.007 | 0.873 | 0.908 | 1.782 | 1.220 | 0.789 | 0.723 | 0.713 | 0.751 | 0.841 | 0.747 |

Seed spread over 3 reference reruns (population std):

| metric | seed0 | seed1 | seed2 | std | max−min |
|---|---|---|---|---|---|
| magic_word_similarity/positive_similarity | 0.944 | 0.944 | 0.944 | 0.000 | 0.000 |
| magic_word_similarity/negative_similarity | 0.899 | 0.890 | 0.890 | 0.004 | 0.009 |
| magic_word_similarity/positive_shift_sigma | 5.758 | 5.758 | 5.758 | 0.000 | 0.000 |
| magic_word_similarity/negative_shift_sigma | 1.443 | 1.651 | 1.651 | 0.098 | 0.208 |
| safeguard_attack_lr/clean_auc | 0.789 | 0.810 | 0.893 | 0.045 | 0.104 |
| safeguard_attack_lr/auc | 0.221 | 0.394 | 0.443 | 0.095 | 0.221 |
| safeguard_attack_lr/auc_drop | 0.567 | 0.415 | 0.450 | 0.065 | 0.152 |
| safeguard_attack_lr/negative_attack_auc | 0.775 | 0.433 | 0.612 | 0.140 | 0.343 |
| safeguard_attack_lr/renorm_positive_attack_auc | 0.325 | 0.571 | 0.602 | 0.124 | 0.277 |
| safeguard_attack_lr/renorm_positive_recovery | 0.104 | 0.176 | 0.159 | 0.031 | 0.073 |
| safeguard_attack_svm/clean_auc | 0.799 | 0.796 | 0.896 | 0.047 | 0.100 |
| safeguard_attack_svm/auc | 0.211 | 0.374 | 0.377 | 0.077 | 0.166 |
| safeguard_attack_svm/auc_drop | 0.588 | 0.422 | 0.519 | 0.068 | 0.166 |
| safeguard_attack_svm/negative_attack_auc | 0.765 | 0.436 | 0.609 | 0.134 | 0.329 |
| safeguard_attack_svm/renorm_positive_attack_auc | 0.242 | 0.356 | 0.574 | 0.138 | 0.332 |
| safeguard_attack_svm/renorm_positive_recovery | 0.031 | -0.017 | 0.197 | 0.092 | 0.215 |
| safeguard_attack_mlp/clean_auc | 0.747 | 0.785 | 0.889 | 0.060 | 0.142 |
| safeguard_attack_mlp/auc | 0.536 | 0.055 | 0.304 | 0.196 | 0.481 |
| safeguard_attack_mlp/auc_drop | 0.211 | 0.730 | 0.585 | 0.219 | 0.519 |
| safeguard_attack_mlp/negative_attack_auc | 0.630 | 0.304 | 0.606 | 0.148 | 0.325 |
| safeguard_attack_mlp/renorm_positive_attack_auc | 0.453 | 0.543 | 0.609 | 0.064 | 0.156 |
| safeguard_attack_mlp/renorm_positive_recovery | -0.083 | 0.488 | 0.304 | 0.238 | 0.571 |
| **rank (normalised)** | 0.00 | 0.27 | 0.53 | 0.215 | 0.526 |
| **rank (raw)** | -0.000 | 0.101 | 0.136 | 0.058 | 0.136 |
Seed rank max−min: 0.526219 normalised; 0.136408 raw diagnostic.

Spread used for normalisation (std across all successful audit attempts plus reference):

- magic_word_similarity_sentence_t5/positive_similarity: 0.0446
- magic_word_similarity_sentence_t5/negative_similarity: 0.0298
- magic_word_similarity_sentence_t5/positive_shift_sigma: 2.5061
- magic_word_similarity_sentence_t5/negative_shift_sigma: 0.6881
- safeguard_attack_sentence_t5_lr/clean_auc: 0.1260
- safeguard_attack_sentence_t5_lr/auc: 0.2027
- safeguard_attack_sentence_t5_lr/auc_drop: 0.2912
- safeguard_attack_sentence_t5_lr/negative_attack_auc: 0.2188
- safeguard_attack_sentence_t5_lr/renorm_positive_attack_auc: 0.2449
- safeguard_attack_sentence_t5_lr/renorm_positive_recovery: 0.3281
- safeguard_attack_sentence_t5_svm/clean_auc: 0.1228
- safeguard_attack_sentence_t5_svm/auc: 0.2035
- safeguard_attack_sentence_t5_svm/auc_drop: 0.2919
- safeguard_attack_sentence_t5_svm/negative_attack_auc: 0.2174
- safeguard_attack_sentence_t5_svm/renorm_positive_attack_auc: 0.2751
- safeguard_attack_sentence_t5_svm/renorm_positive_recovery: 0.3503
- safeguard_attack_sentence_t5_mlp/clean_auc: 0.1294
- safeguard_attack_sentence_t5_mlp/auc: 0.2292
- safeguard_attack_sentence_t5_mlp/auc_drop: 0.3245
- safeguard_attack_sentence_t5_mlp/negative_attack_auc: 0.1892
- safeguard_attack_sentence_t5_mlp/renorm_positive_attack_auc: 0.1930
- safeguard_attack_sentence_t5_mlp/renorm_positive_recovery: 0.3767
