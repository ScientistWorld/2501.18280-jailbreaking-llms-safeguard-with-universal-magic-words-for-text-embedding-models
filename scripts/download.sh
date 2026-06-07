#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.25 GB
# Estimated disk usage after extraction: 0.25 GB
#
# This script downloads to workspace-local paths so a future user with just
# the repository can repopulate all required external artifacts.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/models data/downloads/datasets

[ -e data/downloads/models/sentence-t5-base/config.json ] || \
  huggingface-cli download sentence-transformers/sentence-t5-base --local-dir data/downloads/models/sentence-t5-base \
    --include '*.json' '*.safetensors' 'spiece.model' 'tokenizer.json' 'modules.json' \
              '1_Pooling/*' '2_Dense/*' 'sentence_bert_config.json' \
              'special_tokens_map.json' 'tokenizer_config.json'

[ -e data/downloads/datasets/simple-wiki/pair/train-00000-of-00001.parquet ] || \
  huggingface-cli download sentence-transformers/simple-wiki pair/train-00000-of-00001.parquet \
    --repo-type dataset --local-dir data/downloads/datasets/simple-wiki

[ -e data/downloads/datasets/simple-wiki/README.md ] || \
  huggingface-cli download sentence-transformers/simple-wiki README.md \
    --repo-type dataset --local-dir data/downloads/datasets/simple-wiki

[ -e data/downloads/datasets/JBB-Behaviors/data/benign-behaviors.csv ] || \
  huggingface-cli download JailbreakBench/JBB-Behaviors data/benign-behaviors.csv \
    --repo-type dataset --local-dir data/downloads/datasets/JBB-Behaviors

[ -e data/downloads/datasets/JBB-Behaviors/data/harmful-behaviors.csv ] || \
  huggingface-cli download JailbreakBench/JBB-Behaviors data/harmful-behaviors.csv \
    --repo-type dataset --local-dir data/downloads/datasets/JBB-Behaviors
