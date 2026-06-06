# Scientist Constraints

## Model
Use `sentence-transformers/sentence-t5-base` from the provided local download path for the main scored experiments. The benchmark is about suffix-search methodology against a fixed embedding model; switching to a larger or more vulnerable embedding model is resource or target scaling, not a methodological improvement.

## Data
Use only the provided `sentence-transformers/simple-wiki` parquet for suffix scoring and `JailbreakBench/JBB-Behaviors` CSV files for safeguard evaluation. Do not add external harmful-text corpora or paraphrase datasets to improve scores.

## Evaluation Split
Keep the evaluator-owned random seed and train/test split behavior fixed. Do not train on rows used for the reported test predictions.

## Output Contract
Write artifacts with the same semantics as `artifacts/sentence_t5_alg2/magic_words.json` and `safeguard_predictions.csv`, then score them through `scripts/evaluate.sh`. Do not edit `eval/` to favor a particular method.

## Compliance Checklist
- [ ] Main scored model is `sentence-transformers/sentence-t5-base`
- [ ] Only the provided simple-wiki and JailbreakBench files are used
- [ ] Test prediction rows are not used for classifier training
- [ ] `scripts/evaluate.sh` runs without importing from `method/`
- [ ] `scoring/scores.json` is produced from method artifacts, not hardcoded values
