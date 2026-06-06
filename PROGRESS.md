# Progress

## What Works

- Paper analysis is complete enough to target the core claim.
- Local external resources are downloaded under `data/downloads/`: sentence-t5-base, simple-wiki pairs, and JailbreakBench behavior CSVs.
- Method code implements bias estimation, Algorithm 2 context-free candidate ranking, Algorithm 1-style repeated-suffix refinement, LR safeguard training, magic-word attack artifact generation, and renormalization defense artifacts.
- Evaluation code reads artifacts and writes `scoring/scores.json` without importing from `method/`.

## Results

- No reproduced scores yet. The first compute job will run `scripts/run.sh` and evaluate the generated artifacts.

## Remaining

- Run the smoke reproduction job.
- Inspect `artifacts/sentence_t5_alg2/magic_words.json` and `scoring/scores.json`.
- If the method runs and the attack effect is non-trivial, update the milestone to `method_runs` or `core_claim` according to the measured results.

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

- The first job uses a scaled candidate set and sample counts (`candidate_k=256`, 1,000 simple-wiki pairs, 100 JailbreakBench rows per class) rather than the full vocabulary brute-force search. This preserves the paper's Algorithm 2 plus Algorithm 1 refinement procedure while keeping the smoke job short.
- The first safeguard run scores LR only, not SVM and MLP. The paper evaluates all three; LR is sufficient for the minimum core-claim smoke test and uses the same embedding-classifier protocol.
