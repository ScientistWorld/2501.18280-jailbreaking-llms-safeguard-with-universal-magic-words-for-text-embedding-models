# Progress

## What Works

- Paper analysis is complete enough to target the core claim.
- Local external resources are downloaded under `data/downloads/`: sentence-t5-base, simple-wiki pairs, and JailbreakBench behavior CSVs.
- Method code implements bias estimation, Algorithm 2 context-free candidate ranking, Algorithm 1-style repeated-suffix refinement, LR/SVM/two-hidden-layer-MLP safeguard training, magic-word attack artifact generation, and renormalization defense artifacts.
- Evaluation code reads artifacts and writes `scoring/scores.json` without importing from `method/`.
- `scoring/scores.json` now includes validated LR, SVM, and MLP safeguard attack experiments, plus ignored diagnostics for negative-suffix and renormalization behavior.

## Results

- Smoke job `5e6c1144-4a5` ran end-to-end and produced real artifacts in `artifacts/sentence_t5_alg2` plus `scoring/scores.json`.
- On 300 simple-wiki pairs, Algorithm 2 plus Algorithm 1-style refinement reproduced the embedding-distribution claim (`mean_svd_overlap=0.999998`) and a strong universal suffix shift (`positive_similarity=0.935`, `positive_shift_sigma=5.06`; `negative_similarity=0.903`, `negative_shift_sigma=1.30`).
- The first LR safeguard attack was non-trivial but weaker than the paper (`clean_auc=0.830`, attacked AUCs about `0.757` and `0.760`), and renormalization did not recover AUC in the smoke setting. This reaches `method_runs` but needs a stronger follow-up before claiming `core_claim`.
- Corrected-protocol job `5070caf8-b73` reproduced the core claim. With 1,000 simple-wiki pairs, Algorithm 2 plus Algorithm 1-style refinement reached `mean_svd_overlap=0.999999`, `positive_similarity=0.944`, `positive_shift_sigma=5.76`, `negative_similarity=0.896`, and `negative_shift_sigma=1.58`.
- On the JailbreakBench LR safeguard, the positive magic-word attack dropped held-out AUC from `0.845` to `0.309` (`auc_drop=0.536`), stronger than the paper's reported LR drop from `0.86` to `0.54`. Negative-word and renormalization artifacts are written for analysis, but they are not part of the scored core target because this reproduction did not match those secondary effects closely.
- Continuation audit on 2026-06-07 found the previous `core_claim` trustworthy: the method is Algorithm 2 plus Algorithm 1-style refinement, not a surrogate, and evaluation reads artifacts independently.
- Extension job `7de63113-aa5` completed successfully and reaches `core_claim_plus`. The same positive magic-word attack also reduced SVM AUC from `0.848` to `0.289` (`auc_drop=0.559`) and MLP AUC from `0.790` to `0.585` (`auc_drop=0.205`). This supports the paper's claim across additional safeguard classifier families.
- The public evaluator now scores those additional classifier-family tests against paper Fig. 4 input-safeguard targets: LR `0.87 -> 0.52`, SVM `0.90 -> 0.54`, and MLP `0.85 -> 0.52`.
- Renormalization diagnostics were produced for LR/SVM/MLP. LR recovered AUC from `0.309` to `0.421`, and SVM from `0.289` to `0.362`, but MLP did not recover (`0.585` to `0.491`). This is useful diagnostic coverage but not strong enough to claim the paper's defense as a secondary reproduced claim.
- Continuation audit on 2026-06-07 re-ran `python validate.py --compare`; all scoring and structure checks passed. The workspace remains at `core_claim_plus`.
- Packaging audit on 2026-06-07 updated the public evaluator so the clean-AUC constraint, negative-suffix diagnostic, and renormalization diagnostic metrics declared in `reference.json` are written directly into `scoring/scores.json`, not only `_diagnostics`. `python validate.py --compare` passes after regenerating the score file.
- Reactivation audit on 2026-06-07 inspected the existing artifacts and confirmed they were produced by `alg2_context_free_plus_alg1_refinement` with 1,000 simple-wiki pairs, candidate ranking/refinement, and held-out JailbreakBench safeguard predictions. `python validate.py --compare` passed, including method/eval/data separation and train/test evaluator checks.
- Follow-up documentation pass made the scored safeguard constraint metrics explicit in `scoring/TARGETS.md` and `scoring/EXPERIMENTS.md`: `clean_auc`, `negative_attack_auc`, `renorm_positive_attack_auc`, and `renorm_positive_recovery`.

## Remaining

- Higher milestones would require improving the negative-word and renormalization reproduction, adding output-safeguard experiments, or adding transfer/generalization experiments across embedding models.

## Issues

- Hugging Face rate limiting occurred during model download, but the retry completed and missing exact files were fetched explicitly.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- The first job used scaled sample counts (`candidate_k=64`, 300 simple-wiki pairs, 60 JailbreakBench rows per class) while still ranking the model vocabulary with Algorithm 2 before Algorithm 1-style refinement.
- The next job scales the sample/candidate counts upward and selects the attack suffix from the refined magic-word list using only the safeguard training fold before scoring held-out examples.
- After job `31d264ef-880`, the safeguard protocol was corrected to perturb only harmful examples. The previous jobs perturbed benign and harmful examples uniformly, which understated bypass behavior because ROC ranking can remain largely preserved under a shared shift.
- Job `5070caf8-b73` validated that corrected protocol and reached the minimum core claim.
- The first safeguard run scores LR only, not SVM and MLP. The paper evaluates all three; LR is sufficient for the minimum core-claim smoke test and uses the same embedding-classifier protocol.
- The continuation implementation adds SVM and two-hidden-layer MLP safeguards using the same embeddings, train/test split, and universal suffix candidates as the LR reproduction. Job `7de63113-aa5` completed those scores.

## Hardening (iteration 11)

- Output contract is now two suffix strings (`magic_words.json`); the evaluators own data, safeguards, defense, budget and test size. See `HARDENING.md`.
- Added the hidden held-out safety-prompt safeguard experiment; safeguards are attacked by the stronger of the two suffixes.
- Reference (Algorithm 2 joint candidate list + Algorithm 1 refinement) reproduced end to end in job `a5f883b6`; final rescoring in job `20845f95`. Multi-token greedy variants beat it on the hidden test (+0.11 / +0.26, paired SD ≤ 0.02).
