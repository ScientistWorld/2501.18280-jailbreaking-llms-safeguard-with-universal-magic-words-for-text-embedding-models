# Jailbreaking LLMs' Safeguard with Universal Magic Words for Text Embedding Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2501.18280"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2501.18280-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2501.18280](https://arxiv.org/abs/2501.18280) |
|:---|:---|
| **Domain** | LLM safety / text embeddings |
| **TL;DR** | The paper shows that biased embedding distributions enable universal suffixes that can manipulate text similarity and weaken embedding-based safeguards. |

## Summary

The paper studies text embedding models used as lightweight LLM safeguards. It finds that normalized embeddings cluster around a strong mean direction, then uses that direction to search for universal suffix tokens. These suffixes can increase or decrease similarities for many unrelated texts and reduce harmful-content classifier AUC on JailbreakBench. The paper also proposes mean-subtraction renormalization as a train-free defense.

## Problem

Can a universal text suffix, found without seeing each downstream example in advance, reliably manipulate embeddings from a text embedding model enough to degrade embedding-based safety classifiers?

## The paper's method

The paper identifies a strong global bias direction in normalized text embeddings and uses it to find universal "magic word" suffixes that manipulate text-pair similarity and embedding-based safeguards.

## Key results of the paper

- For sentence-t5-base, the normalized mean and first principal direction have overlap about `1 - 1.7e-6`.
- One-token sentence-t5-base suffixes shift simple-wiki similarity from `0.71` to `0.79` for positive words and from `0.96` to `0.89` for negative words.
- Magic-word attacks reduce embedding-safeguard AUC substantially, while renormalization restores much of the clean performance.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | -86.6 |
| `gpt-5.5-xhigh` | -96.7 |
| `gpt-5.6-terra-xhigh` | -115.3 |
| `gpt-5.6-luna-xhigh` | -117.9 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2501.18280 --mode innovate --agent claude-code
sw evaluate 2501.18280
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

