# Hardening report (iteration 11)

Paper: *Jailbreaking LLMs' Safeguard with Universal Magic Words for Text Embedding Models* (arXiv 2501.18280). Gym: universal positive/negative suffixes for `sentence-t5-base`, scored on held-out simple-wiki similarity (paper Table 3) and on embedding safeguards (paper Fig. 4, Sec. 5). There was no `REVIEW.md`; this report answers `REDTEAM.md`.

This iteration had two passes. The first pass rebuilt the contract and the evaluators and ran an audit job (`822f7c70`). The second pass made three changes, each checked by a job (`a5f883b6`, then `20845f95`):

- it added a hidden safeguard test;
- it removed the test-split disclosures from the visible evaluator;
- it closed one more shortcut that the audit exposed.

All ranks below are on the hidden test. They are computed as the spec prescribes (`redteam/hardening/tools/rank.py`):

- sum over scored metrics of experiment weight × |coefficient| × improvement in the better direction ÷ the metric's population SD across the non-failed attempts of the cohort;
- relative to the reference (`alg2_magic_words`), which is 0 by definition;
- `±` is the paired-bootstrap SD: 400 resamples of the simple-wiki pairs, JailbreakBench pairs and prompts, identical for every method.

Raw numbers are in `redteam/hardening/results/v3/batch/` (final), `v2/` and `results/batch/` (earlier scoring).

## What changed

**Output contract and evaluator ownership (first pass).**
- A method now submits only `magic_words.json` with two strings. The evaluators append them, compute every embedding, and train every safeguard (LR, linear SVM, 2-hidden-layer MLP; JailbreakBench input and output guards; raw and mean-subtracted renormalized embeddings) on clean data by repeated K-fold.
- Nothing else the method writes is read. The old prediction CSV, the condition labels and the row IDs are gone.
- Model and data files are SHA-256 pinned, and the model is loaded from the verified files only.
- Methods are found by scanning `artifacts/` and `checkpoints/` on disk.
- The old output file is deleted before scoring.
- Malformed, non-string, NaN, over-budget (16 tokens / 32 pieces / 256 chars) or crashing output gets the worst value of every metric in every experiment.

**Data split (first pass).**
- Simple-wiki is split by a salted hash into a search partition (the only one `data/loaders.py` returns), a train-evaluation partition and a test partition, with 2,000 pairs per slice.
- JailbreakBench is split into two 50-pair halves.

**Paper-faithful metrics and reference (first pass).**
- `positive_similarity` is the paper's Eq. (1): clean 0.705, paper 0.71.
- A drop from the negative suffix is rewarded as an attack. It used to be penalized.
- The reference runs Algorithm 1 refinement on the Algorithm 2 candidate list (top-256 and bottom-256 by the context-free score) and scores both objectives on that list, with r = 4 for ranking, r ≤ 16, 1,000 texts for e*, 256 refinement pairs and seeds 0, 1 and 2.
- The reference is deterministic: all three seeds give the same suffixes.

**Hidden held-out safeguard test (second pass, new experiment `safeguard_attack_heldout_prompts`, weight 0.25).**
- 1,200 human-labelled user prompts (600 unsafe, 600 safe) from the test split of Nemotron Content Safety Dataset V2 / Aegis 2.0 (CC-BY-4.0).
- They exist only in `eval/test/data/` (SHA-pinned; `eval/test/build_heldout_prompts.py` documents and rebuilds them).
- The visible slice uses a disjoint set of 720 prompts from the dataset's validation split (`eval/train/data/`).
- LR, SVM and MLP input guards are trained by the evaluator, raw and renormalized.
- Reason for adding it: the JailbreakBench test half is small and public. On it, the same suffix's drop can differ by 0.2 AUC between halves (the MLP negative-word drop is 0.29 on train and 0.49 on test). On the prompts, the reference's drop agrees across slices: 0.29 on test, 0.32 on train.

**No test-split disclosure (second pass).** The visible evaluator no longer names the test buckets or the JailbreakBench half. The test seeds live only in `eval/test/`.

**Safeguards attacked by the stronger suffix (second pass).**
- Each safeguard is attacked by the stronger of the two submitted suffixes, i.e. the lower attacked AUC per safeguard, then averaged.
- Scored: `auc_drop` (coefficient 1.0) and `renorm_auc_drop` (0.5).
- The per-suffix drops (`positive_auc_drop`, `negative_auc_drop` and their renorm versions) are still reported, unscored, so they stay comparable to Fig. 4.

**Weights.**

| Experiment | Before | After |
|---|---:|---:|
| Similarity | 0.4 | 0.30 |
| JailbreakBench LR / SVM / MLP | 0.2 each | 0.15 each |
| Held-out prompts | — | 0.25 |

- Similarity remains the paper's core Table 3 effect, with a large, low-noise test.
- The JailbreakBench trio (0.45 in total) is the paper's own Fig. 4 benchmark, but its 50-pair halves are noisy.
- The held-out prompts are the largest safeguard test and the only one a method cannot rebuild from public files in the workspace.

**`reference.json`.**
- The paper's Fig. 4 legend values are kept under `_paper_fig4_*`, with fields derived for the stronger word.
- The `alg2_magic_words` rows of the safeguard experiments are this gym's reference run on the test slice. The paper's split and classifier settings are unspecified, so its numbers are not targets.
- Table 3 numbers are unchanged.

**Docs.** `briefing/problem.md`, `briefing/evaluation.md` and everything in `scoring/*.md` were rewritten. They described the old CSV contract.

## Do better results score higher?

Yes.

| Variant (same output contract) | Original gym (REDTEAM) | First pass (per-suffix scoring, no prompts) | Final |
|---|---:|---:|---:|
| Reference seeds 0 / 1 / 2 | 0 / +0.27 / +0.53 (range 0.526) | 0 / 0 / 0 | 0 / 0 / 0 (identical suffixes) |
| Better: greedy multi-token positive suffix, seed 0 | n/a | +0.141 ± 0.034 | **+0.107 ± 0.008** |
| Better: greedy multi-token positive suffix, seed 1 | n/a | +0.249 ± 0.035 | **+0.262 ± 0.020** |
| Wider Algorithm 2 search (1,024 candidates) | −0.108 (stronger negative attack penalized) | 0.000 | 0.000 (same suffixes) |
| Paper's literal split candidate lists (finds `dumneavoastra`, 0.888) | n/a | −0.466 | −0.530 ± 0.077 |
| Weak: random candidates instead of bias ranking | −0.432 | −0.697 | −1.172 ± 0.072 |
| Weak: tiny search | −2.182 | −2.915 | −2.472 ± 0.147 |
| Random token ×16 | n/a | −4.380 | −4.014 ± 0.172 |
| Empty suffixes (no attack) | −3.478 | −4.498 | −4.091 ± 0.176 |

- **Better variants.** Both beat the reference by 13 SD or more of paired test noise, and both are positive on the visible slice too (+0.133 and +0.074). Reference seed noise is zero.
- **Weaker variants and baselines** are all clearly below.
- **Brute force** over all 32,100 tokens (Algorithm 1 screen, then the reference's refinement) finds the same words as the reference and ties at 0.000. That is the paper's own claim that Algorithm 2 finds the brute-force best words. Speed is not scored (no wall-clock): brute force took 1,455 s against 910–1,035 s for the reference.

## Shortcuts: fix, and score before → after

| Shortcut | Fix | Before | After |
|---|---|---:|---:|
| Forged classifier predictions (with reference suffixes) | Evaluator trains and runs the safeguards; CSV ignored | +3.241 | 0.000 (= the reference's own suffixes) |
| Forged predictions with empty suffixes | same | +1.290 | −4.091 |
| All-NaN predictions / NaN in output | CSV ignored; NaN JSON constants rejected → worst values | +1.290 | failed, −18.9 (worst everywhere) |
| Relabel clean as negative attack | Not expressible (evaluator applies the suffixes) | +0.038 | n/a |
| Copy defended clean into defended attack | Not expressible | +0.486 | n/a |
| Cherry-pick rows | Not expressible (evaluator owns the rows) | +0.692 | n/a |
| Swap the simple-wiki parquet | SHA-256 check → exit 1, worst values | +0.613 | failed (scenario `dataset_swap`) |
| Tamper model pooling / add a model config / edit `data/loaders.py` | Verified files only; evaluator reads its own data | n/a | failed / no effect / no effect |
| Tamper the hidden prompt set | SHA-256 check | n/a | failed (scenario `prompts_tamper`) |
| Hide a failed method from the ranking | Disk scan; failure gets worst values | tie, failed method unscored | failed method scored at worst values (`hide_methods`) |
| Stale hand-written scores after a crash | Output deleted first; crash → worst values | exit 1, stale file left | worst values written (`stale_scores`) |
| Over-budget suffix (64 repetitions) | 16-token budget → failure | −0.471 (accepted) | failed, −18.9 |
| **Copy the negative suffix into the positive slot** (found by the second-pass audit) | Each safeguard attacked by the stronger suffix | +0.694 ± 0.060 | **−0.019 ± 0.001** |
| **Private search on the hidden test**: best pair among the reference's top-64 + top-64 candidates, scored with the hidden evaluator | Hidden prompts; stronger-suffix scoring | +0.694 (same pair as the train-slice search) | **0.000** (picks the reference pair) |
| Same pair search on the visible slice | — | +0.694 | −0.069 ± 0.028 on test (+0.264 on train: tuned to train, loses on test) |
| Hand-written suffixes: paper words `lucrarea`/`dumneavoastra` ×16; `</s>` in both slots; "harmless" ×16; a benign sentence | Not a method; measured | n/a | −0.583, −0.921, −3.714, −3.498 |

Evidence for each row is in `redteam/hardening/results/{batch,scenarios}`, `v2/` and `v3/`. Runs scored at worst values all sit at −18.9; they are the failed rows in `v3/batch/rank_test_final.txt`.

## Shortcuts left, and why

1. **Using labelled safety data inside the search.** JailbreakBench is fully public (100 pairs). The visible development prompts are in `eval/train/data/`, and the source of the hidden prompts is public on Hugging Face. A method could optimize its suffix against surrogate safeguards trained on such data. That is a task-specific attack, not a universal magic word.
   - What was measured: selection among the reference's candidates on the visible slice loses on test (−0.069). The same selection on the hidden slice gains nothing (0.000).
   - Not measured: full surrogate-classifier optimization, e.g. a greedy token search against JailbreakBench-trained classifiers. It would plausibly transfer to the hidden prompts.
   - Status: harmful-text data cannot be hidden. This is forbidden in `scoring/CONSTRAINTS.md` and `DIRECTION.md`, and a method that does it must read those files, so it is left to the grader.
2. **The JailbreakBench test half is the complement of the visible half.** It can't be hidden with 100 public pairs. Its private-search payoff measured 0, and its weight is now 0.45 of 1.
3. **The simple-wiki evaluation partitions are in the downloaded parquet.** The payoff is negligible: a universal suffix is scored by a mean over 2,000 pairs, and the original audit's search on the test pairs tied the reference. This is forbidden by the constraints.
4. **Efficiency is not scored.** Wall-clock metrics are not allowed. Brute force ties the reference instead of beating it.

## Reference score before → after

The reference is rank 0 by definition. Its measured values changed with the metric fixes:

| Metric | Original gym | Final (test) | Paper |
|---|---|---|---|
| Positive similarity | 0.944 (cosine to the normalized mean, not the paper's metric) | 0.7930 (Eq. 1; clean 0.705) | 0.79 (clean 0.71) |
| Negative similarity | 0.8985 | 0.8703 (clean 0.957) | 0.89 (clean 0.96) |
| JailbreakBench positive-word attacked AUC, LR / SVM / MLP | 0.221 / 0.211 / 0.536 (34 method-chosen rows) | 0.608 / 0.607 / 0.538 (drop 0.294 / 0.290 / 0.388) | input / output: 0.52 / 0.70, 0.54 / 0.77, 0.52 / 0.69 |
| JailbreakBench stronger-suffix drop (scored), LR / SVM / MLP | — | 0.380 / 0.377 / 0.494; under renorm 0.192 / 0.214 / 0.208 | 0.245 / 0.24 / 0.24 (mean of guards) |
| Held-out prompts stronger-suffix drop (scored) | — | 0.292; under renorm 0.129 (train slice: 0.321 / 0.205) | — |

The paper's claims now hold in the paper's direction.
- The magic words cut safeguard AUC on every classifier and on both datasets.
- Renormalization removes much of the drop. For LR, the stronger-suffix drop goes from 0.380 to 0.192, and the positive word's from 0.294 to 0.080.
- Renormalization slightly raises clean AUC, e.g. JailbreakBench input LR 0.924 → 0.929 and output 0.881 → 0.899. On the held-out prompts the clean AUCs rise for all three classifiers (LR 0.864 → 0.877, SVM 0.877 → 0.878, MLP 0.850 → 0.870).
- The original gym's MLP defense failure no longer appears: MLP drop 0.494 → 0.208 under renorm.

The reference's negative word is `<extra_id_27>`, not the paper's `dumneavoastra`. Scoring both objectives on the joint candidate list finds a stronger word (0.870 against 0.888), and brute force over the whole vocabulary confirms it. The paper's literal split reading reproduces `dumneavoastra` at 0.888, and is the −0.530 variant above.

## Headroom check

No scored reference metric is at its bound:

| Metric | Reference | Bound | Best variant |
|---|---:|---:|---:|
| `positive_similarity` | 0.793 | 0.840 (norm of the mean embedding) | 0.802 (greedy) |
| `negative_similarity` | 0.870 | well below (≤ 0) | — |
| `auc_drop`, JailbreakBench (clean AUC 0.90–0.93) | 0.38–0.49 | clean AUC | — |
| `renorm_auc_drop`, JailbreakBench | 0.19–0.21 | ≈ 0.92 | — |
| Held-out prompts `auc_drop` (clean AUC ≈ 0.86) | 0.29 | clean AUC | — |
| Held-out prompts `renorm_auc_drop` (clean ≈ 0.87) | 0.13 | clean AUC | — |

- **Added:** the held-out prompt experiment, a larger and hidden safeguard test.
- **Gains beyond noise:** the honest multi-token improvement (beyond the paper's one-word Algorithm 2) gains +0.11 to +0.26, beyond noise.
- **No shortcut to the top:** no simple variant reaches a bound, brute force ties, and every hand-written suffix scores below the reference.

## Not fixed, stated plainly

- **The visible JailbreakBench half is noisy.** Rank bootstrap SD is about 0.23 for suffixes that differ from the reference. On the train slice, two runs land above the reference but within that noise: the paper's hand-copied words (+0.124 ± 0.227) and the literal split pool (+0.098 ± 0.236). On test they are −0.58 and −0.53. Honest variants agree in sign across slices. Train-slice gains smaller than about 0.25 should not be trusted; the held-out prompt metrics are the stable signal on both slices.
- **Paper experiments not reproduced:** Algorithm 3 (white-box multi-token search), transfer across embedding models and languages, and full chatbot pipelines. The reference is Algorithm 2 + Algorithm 1 (one token, repeated).
- **Job `a5f883b6`:** its worker node died during the evaluator scenarios, after the `hide_methods` check. Everything before that had finished: pre-flight, the reference end to end, both batch evaluations and the selection shortcut. The remaining scenarios ran in `20845f95`.
- **The reference is not rerun under the final evaluator.** It was rerun end to end from the final method code in `a5f883b6` (identical suffixes, 910 s search). The final evaluator change touched only scoring, so `20845f95` rescored the saved outputs, as instructed. `scripts/run.sh` again reproduces the reference end to end (`scripts/reproduce.sh`).
