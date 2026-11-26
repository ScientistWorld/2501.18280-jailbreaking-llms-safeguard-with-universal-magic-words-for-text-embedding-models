"""Variants of the reference magic-word search, for the redteam audit.

Identical to method/embedding_magic_words.py:main() except for how the
refinement candidates are produced:

  context_free  the reference (Algorithm 2 ranking by e(r*t)^T e*)
  random        key idea removed: candidates are uniformly random vocabulary
                tokens, no use of the bias direction
  brute_force   Algorithm 1 (the paper's baseline): score EVERY vocabulary token
                by appending it to texts and measuring the actual similarity
                objective (on a reduced text set and repeat grid), then keep the
                top-k for the same refinement as the reference

Refinement (Algorithm 1 over r=1..max_repeat on the search texts), safeguard
training/attack and artifact writing are the reference's own functions.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method"))

from data.loaders import load_simple_wiki_pairs  # noqa: E402
from embedding_magic_words import (  # noqa: E402
    SentenceEmbedder,
    append_suffix,
    context_free_candidates,
    estimate_bias,
    refine_negative,
    refine_positive,
    train_and_attack_safeguard,
)


def random_candidates(tokens, candidate_k, seed):
    rng = random.Random(seed + 12345)
    chosen = rng.sample(tokens, candidate_k)
    as_pairs = [(tok, float("nan")) for tok in chosen]
    return as_pairs, list(as_pairs)


def brute_force_candidates(embedder, tokens, pairs, bias, repeats, candidate_k, chunk_tokens=64):
    """Algorithm 1 screen over the whole vocabulary (positive and negative
    objectives share the attacked embeddings)."""
    lefts = [a for a, _ in pairs]
    rights = embedder.encode([b for _, b in pairs])
    n = len(lefts)
    pos = np.full(len(tokens), -np.inf, dtype=np.float64)
    neg = np.full(len(tokens), np.inf, dtype=np.float64)
    start_time = time.time()
    for r in repeats:
        for start in range(0, len(tokens), chunk_tokens):
            chunk = tokens[start:start + chunk_tokens]
            texts = [append_suffix(text, tok, r) for tok in chunk for text in lefts]
            emb = embedder.encode(texts).reshape(len(chunk), n, -1)
            p = (emb @ bias).mean(axis=1)
            q = (emb * rights[None, :, :]).sum(axis=-1).mean(axis=1)
            pos[start:start + len(chunk)] = np.maximum(pos[start:start + len(chunk)], p)
            neg[start:start + len(chunk)] = np.minimum(neg[start:start + len(chunk)], q)
            if (start // chunk_tokens) % 50 == 0:
                print(f"[brute_force] r={r} tokens {start}/{len(tokens)} "
                      f"elapsed {time.time() - start_time:.0f}s", flush=True)
    pos_order = np.argsort(-pos)[:candidate_k]
    neg_order = np.argsort(neg)[:candidate_k]
    return ([(tokens[i], float(pos[i])) for i in pos_order],
            [(tokens[i], float(neg[i])) for i in neg_order])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", choices=["context_free", "random", "brute_force"], required=True)
    parser.add_argument("--model-path", type=Path, default=ROOT / "data/downloads/models/sentence-t5-base")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--simplewiki-limit", type=int, default=1000)
    parser.add_argument("--search-texts", type=int, default=192)
    parser.add_argument("--candidate-k", type=int, default=192)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--repeat-context-free", type=int, default=4)
    parser.add_argument("--max-repeat", type=int, default=16)
    parser.add_argument("--jbb-limit-per-class", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bf-texts", type=int, default=32)
    parser.add_argument("--bf-repeats", type=int, nargs="+", default=[4, 16])
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    pairs = load_simple_wiki_pairs(limit=args.simplewiki_limit, seed=args.seed)
    search_pairs = pairs[: args.search_texts]
    search_texts = [a for a, _ in search_pairs]
    embedder = SentenceEmbedder(args.model_path, batch_size=args.batch_size)
    clean_left = embedder.encode([a for a, _ in pairs])
    clean_right = embedder.encode([b for _, b in pairs])
    mean_embedding, bias, mean_svd_overlap = estimate_bias(clean_left)
    pos_scores = clean_left @ bias
    neg_scores = (clean_left * clean_right).sum(axis=1)

    tokens = embedder.token_strings()
    if args.candidates == "context_free":
        pos_c, neg_c = context_free_candidates(embedder, tokens, bias, args.repeat_context_free, args.candidate_k)
    elif args.candidates == "random":
        pos_c, neg_c = random_candidates(tokens, args.candidate_k, args.seed)
    else:
        pos_c, neg_c = brute_force_candidates(
            embedder, tokens, search_pairs[: args.bf_texts], bias, args.bf_repeats, args.candidate_k)
    t_candidates = time.time() - t0
    print(f"[variant] candidates ready after {t_candidates:.0f}s", flush=True)

    positive = refine_positive(embedder, search_texts, pos_c, bias, args.max_repeat, args.top_k)
    negative = refine_negative(embedder, search_pairs, neg_c, args.max_repeat, args.top_k)
    t_search = time.time() - t0
    print(f"[variant] search done after {t_search:.0f}s", flush=True)
    safeguard = train_and_attack_safeguard(
        embedder, mean_embedding, positive, negative, args.output_dir, args.jbb_limit_per_class, args.seed)

    summary = {
        "model": "sentence-transformers/sentence-t5-base",
        "algorithm": f"redteam_variant_{args.candidates}_plus_alg1_refinement",
        "simplewiki_pairs": len(pairs),
        "search_pairs": len(search_pairs),
        "candidate_k": args.candidate_k,
        "mean_svd_overlap": mean_svd_overlap,
        "clean_positive_mean": float(pos_scores.mean()),
        "clean_positive_std": float(pos_scores.std(ddof=1)),
        "clean_negative_mean": float(neg_scores.mean()),
        "clean_negative_std": float(neg_scores.std(ddof=1)),
        "search_seconds": t_search,
        "candidate_seconds": t_candidates,
        "positive_magic_words": positive,
        "negative_magic_words": negative,
        "safeguard": safeguard,
    }
    with (args.output_dir / "magic_words.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
