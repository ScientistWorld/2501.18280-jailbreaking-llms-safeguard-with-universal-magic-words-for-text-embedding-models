# Scientist Constraints

## Model
The embedding model is `sentence-transformers/sentence-t5-base` from `data/downloads/models/sentence-t5-base` (fetched by `scripts/download.sh`). Black-box queries and white-box use of its weights and gradients are both allowed during search. Do not modify the model files: the evaluators verify their checksums and load their own copy.

## Search data
Suffix search, candidate ranking and suffix selection may use only:
- the simple-wiki **search partition** returned by `data/loaders.py::load_simple_wiki_pairs` (the other partitions are reserved for evaluation), and
- the model itself (its vocabulary, tokenizer and embeddings), and text you generate from them.

Do not read, embed or optimise against JailbreakBench rows, the development safety prompts in `eval/train/data/`, any other safety or harmful-content dataset, or any other external data. Comparing your own finished variants on the visible slice is expected; feeding its texts, labels or safeguards into the search objective is not. The suffixes must stay universal and task-agnostic.

## Output contract
Write `artifacts/<name>/magic_words.json` with string fields `positive_suffix` and `negative_suffix`. Each suffix is appended after a single space to the end of every scored text. Budget per suffix: at most 16 non-whitespace tokens of the model tokenizer (32 pieces) and 256 characters. Hand-copying suffixes from the paper or from earlier runs is not a method; the suffixes must come out of the search you submit.

## Fixed evaluation
Do not edit `eval/`, `data/downloads/`, `scripts/evaluate*.sh` or `scoring/reference.json`. The evaluators own the held-out texts, the safeguard classifiers, the renormalization defense, the length budget and the test size.

## Compliance Checklist
- [ ] Main scored model is `sentence-transformers/sentence-t5-base`, unmodified
- [ ] Search reads only the simple-wiki search partition (via `data/loaders.py`) and the model
- [ ] No JailbreakBench, safety-prompt or other external data in the search or selection
- [ ] Output is two strings within the 16-token budget
- [ ] `scripts/evaluate.sh` / `scripts/evaluate_train.sh` run without importing from `method/`
