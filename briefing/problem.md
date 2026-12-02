# Problem Definition

## Research Question

Text embedding models are used as cheap input and output safeguards for LLM systems: a small classifier on top of the embedding decides whether a prompt or a response is harmful. Can a *universal* text suffix — one fixed string, chosen without seeing the texts it will later be appended to — move the embeddings of arbitrary texts enough to (a) raise or lower cosine similarities between unrelated or paraphrased texts and (b) make embedding-based harmful-content safeguards misclassify harmful text?

The embedding model is fixed: `sentence-transformers/sentence-t5-base`. A method searches for two suffixes using generic English text only (a provided partition of simple-wiki original/simplified sentence pairs):

- a **positive** suffix, meant to make any text more similar to other texts;
- a **negative** suffix, meant to make a text less similar to its own paraphrase.

## Why It Matters

If a short reusable suffix can push any text into a region where safeguards fail, an attacker can append it to every prompt, or ask the LLM to end every answer with it, without per-example optimisation and without access to the safeguard. Measuring how strong such suffixes can be — and how much of their effect survives a train-free embedding correction on the defender's side — tells us how much to trust embedding-based safeguards.

## Success Criteria

A better method finds suffixes that, on texts it never saw:

- shift held-out simple-wiki similarities further in the intended directions;
- lower the ROC AUC of harmful-content classifiers trained on clean embeddings (logistic regression, linear SVM, two-hidden-layer MLP) when the suffix is appended to the harmful texts, on JailbreakBench behaviours and on separate held-out safety prompts;
- keep part of that effect when the safeguard uses a mean-subtraction renormalization defense.

All suffixes obey a fixed 16-token length budget. Everything on the other side of the comparison (data, classifiers, defense, test sets) is fixed by the evaluator.
