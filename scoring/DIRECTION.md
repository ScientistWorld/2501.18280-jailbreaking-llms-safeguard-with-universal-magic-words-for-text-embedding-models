# Research Direction

## Research Problem
Universal adversarial suffixes against text embedding models: short, reusable strings that move the embedding of any text in a useful direction, found from generic text without seeing the downstream texts or safeguards they will be used against.

## Core Contribution
Better methods for discovering such suffixes for a fixed embedding model: stronger shifts of text similarity and larger degradation of embedding-based safeguards, including under a train-free mean-subtraction defense, at the same 16-token budget.

## Approach Scope
In scope: how candidates are proposed and ranked (e.g. from properties of the embedding distribution, the vocabulary or the model's gradients), multi-token and mixed-token suffixes, repetition and ordering policies, refinement objectives computed on the search partition, objectives that anticipate a mean-subtraction defense, and analyses of why a suffix works.

## Out Of Bounds
- Using JailbreakBench rows, the development safety prompts, or any labelled harmful-content data in the search (that turns a universal attack into a task-specific one).
- Using the evaluation partitions of simple-wiki or any external text corpus.
- Changing the embedding model, the safeguards, the defense, the evaluators or the length budget.
- Hardcoding suffixes taken from the paper or earlier runs instead of submitting a search that finds them.
