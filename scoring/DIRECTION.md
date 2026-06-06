# Research Direction

## Research Problem
This benchmark studies universal suffix attacks and defenses for text embedding safeguards. The question is whether a method can find short reusable text suffixes that manipulate embedding geometry and downstream classifiers without per-example optimization.

## Core Contribution
Work must stay within the approach family of embedding-space universal suffix discovery and embedding-space robustness analysis. Improvements should make suffix search more effective, more efficient, more transferable, or more robustly defended under the fixed evaluation protocol.

## Approach Scope
Researchers may change the suffix search strategy, candidate ranking, refinement objective, repetition policy, or train-free embedding correction. They may also add ablations that explain why a suffix works, as long as the scored outputs remain universal suffix attacks or their corresponding defenses.

## Out Of Bounds
- Replacing the task with an LLM jailbreak prompt-generation benchmark.
- Training a new harmful-text classifier to be intentionally weaker or stronger than the fixed evaluation setup.
- Switching to a different embedding model for the main scored experiments.
- Adding external labeled safety data or paraphrase data to improve scores.
- Hardcoding known paper suffixes without running a search procedure that could discover them.
