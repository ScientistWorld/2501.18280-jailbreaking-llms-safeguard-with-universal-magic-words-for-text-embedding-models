> **Historical (pre-iteration 11).** This note describes the earlier prediction-CSV contract. The current gym (suffix-only output, evaluator-owned safeguards, hidden held-out prompts, stronger-suffix scoring) is documented in `HARDENING.md`, `briefing/` and `scoring/`.

# Design Notes

## Checks Performed

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; the train script invokes `eval/train/score_artifacts.py` and writes `scoring/scores_train.json`, while the test script invokes `eval/test/score_artifacts.py` and writes `scoring/scores_test.json`.
- Checked for train/test cross-imports with `rg`; none were found. The only slice references are the two shell entrypoints.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split evaluation scripts.
- Reviewed `scoring/reference.json` for paper-agreement metrics. None of the scoring metrics use a reproduced-vs-paper error floor.

## Changes Made

- Added scored safeguard constraints to all three classifier experiments in both `eval/train/score_artifacts.py` and `eval/test/score_artifacts.py`:
  - `clean_auc` rewards a competent clean safeguard on the same split.
  - `negative_attack_auc` checks that auxiliary suffix conditions do not simply collapse classifier predictions.
  - `renorm_positive_attack_auc` and `renorm_positive_recovery` measure the paper's mean-subtraction recovery behavior as a constraint against one-sided attack gaming.
- Made the train and test evaluators require the clean, positive-attack, negative-attack, and renormalized positive-attack conditions for every classifier, so missing auxiliary conditions fail clearly instead of silently dropping scored metrics.
- Added required `description` fields to every metric in `scoring/reference.json`.
- Set `simplewiki_pairs` to coefficient `0.0` because it is a self-reported artifact scale field and should not be directly optimized.

## Runtime Concerns For Runner Iteration

- The magic-word similarity and bias-direction experiments are still not independently split because the current method artifact only stores aggregate values in `magic_words.json`, not per-pair similarity outputs. Train and test therefore differ only for safeguard AUC rows. A future stronger design should have the method write per-pair clean and attacked similarities so these metrics can be hash-split like the safeguard predictions.
- The new renormalization metrics rely on `renorm_positive_attack` rows being present in `safeguard_predictions.csv` for LR, SVM, and MLP prefixes. The current artifact has these conditions, but the runner should verify future method artifacts follow the same interface.
- The held-out test script reuses artifact paths recorded by `scores_train.json` when available. This keeps method naming aligned across slices, but the runner should check that stale train score files are not reused across unrelated methods.
