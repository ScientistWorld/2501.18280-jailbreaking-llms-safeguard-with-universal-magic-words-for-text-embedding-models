"""Universal magic words for sentence-t5-base (paper arXiv:2501.18280).

Reference implementation of the paper's context-free method (Algorithm 2)
followed by the brute-force refinement (Algorithm 1) on its candidate list:

1. Estimate the bias direction e* (normalized mean embedding) from simple-wiki
   text and check it against the principal singular vector v* (Sec. 3.1).
2. Algorithm 2: score every vocabulary token t by c = e(r * t)^T e* with
   r = 4 and keep the top-k (T+) and bottom-k (T-) tokens as candidates.
3. Algorithm 1 on the candidate list T+ u T-: for each candidate and each
   repetition 1 <= r <= 16 compute
       c+ = mean_j cos(s_j + r*t, e*)          (Eq. 2)
       c- = mean_j cos(s_j + r*t, s'_j)        (Eq. 3)
   keep the best repetition per objective, and output the top-k0 positive
   (max c+) and negative (min c-) magic words.

Algorithm 1 computes both scores for every token it is given, so both
objectives are evaluated on the whole candidate list (``--candidate-pool
joint``, the default). ``--candidate-pool split`` restricts c+ to T+ and c- to
T- (an earlier, narrower reading kept for ablation).

The method output is ``magic_words.json`` with two suffix strings that the
evaluator appends (after one space) to texts:
    {"positive_suffix": "...", "negative_suffix": "..."}
Everything else in the file is diagnostic. Suffixes are limited to 16 tokens
of the model tokenizer (whitespace-only pieces not counted), the paper's
r <= 16 cap for one-token words.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loaders import load_simple_wiki_pairs  # noqa: E402

TOKEN_BUDGET = 16


def l2_normalize(array: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.maximum(norms, eps)


class SentenceEmbedder:
    def __init__(self, model_path: Path, batch_size: int = 128):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(model_path), local_files_only=True)
        self.batch_size = batch_size
        self.tokenizer = self.model.tokenizer

    def encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.astype(np.float32)

    def token_strings(self, limit: int | None = None) -> list[str]:
        vocab = self.tokenizer.get_vocab()
        tokens = [tok for tok, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
        return tokens[:limit] if limit is not None else tokens

    def within_budget(self, suffix: str, budget: int = TOKEN_BUDGET) -> bool:
        """Evaluator's length rule: at most ``budget`` non-whitespace tokenizer
        pieces, at most 2*budget pieces in total, at most 256 characters."""
        if len(suffix) > 256:
            return False
        ids = self.tokenizer(suffix, add_special_tokens=False)["input_ids"]
        pieces = self.tokenizer.convert_ids_to_tokens(ids)
        content = sum(1 for piece in pieces if piece.strip("▁ ") != "")
        return content <= budget and len(pieces) <= 2 * budget


def word_from_token(token: str) -> str:
    if token.startswith("▁"):
        token = token[1:]
    elif token.startswith("##"):
        token = token[2:]
    return token.strip()


def build_suffix(token: str, repeat: int) -> str:
    return " ".join([word_from_token(token)] * repeat)


def attack(text: str, suffix: str) -> str:
    return text + " " + suffix if suffix else text


def estimate_bias(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    mean = embeddings.mean(axis=0)
    mean_norm = mean / np.linalg.norm(mean)
    _, _, vh = np.linalg.svd(embeddings, full_matrices=False)
    overlap = float(abs(mean_norm @ vh[0]))
    return mean.astype(np.float32), mean_norm.astype(np.float32), overlap


def context_free_scores(
    embedder: SentenceEmbedder, tokens: list[str], bias: np.ndarray, repeat: int
) -> np.ndarray:
    """Algorithm 2 score c_i = e(r * t_i)^T e*."""
    texts = [build_suffix(tok, repeat) or tok for tok in tokens]
    return embedder.encode(texts) @ bias


def algorithm1(
    embedder: SentenceEmbedder,
    pairs: list[tuple[str, str]],
    candidates: list[str],
    bias: np.ndarray,
    max_repeat: int,
    budget: int = TOKEN_BUDGET,
    positive_pool: set[str] | None = None,
    negative_pool: set[str] | None = None,
    log_every: int = 50,
) -> tuple[list[dict], list[dict]]:
    """Algorithm 1 (brute-force refinement) over ``candidates``.

    Returns (positive_scores, negative_scores), one entry per eligible token,
    each with its best repetition for that objective.
    """
    lefts = [a for a, _ in pairs]
    rights = embedder.encode([b for _, b in pairs])
    n = len(lefts)
    positive, negative = [], []
    start = time.time()
    for index, token in enumerate(candidates):
        repeats = []
        if word_from_token(token):
            for r in range(1, max_repeat + 1):
                if not embedder.within_budget(build_suffix(token, r), budget):
                    break
                repeats.append(r)
        if not repeats:
            continue
        texts = [attack(text, build_suffix(token, r)) for r in repeats for text in lefts]
        emb = embedder.encode(texts).reshape(len(repeats), n, -1)
        pos = (emb @ bias).mean(axis=1)
        neg = (emb * rights[None]).sum(axis=-1).mean(axis=1)
        if positive_pool is None or token in positive_pool:
            best = int(np.argmax(pos))
            positive.append({"token": token, "repeat": repeats[best], "score": float(pos[best])})
        if negative_pool is None or token in negative_pool:
            best = int(np.argmin(neg))
            negative.append({"token": token, "repeat": repeats[best], "score": float(neg[best])})
        if log_every and (index + 1) % log_every == 0:
            print(f"[alg1] {index + 1}/{len(candidates)} tokens, {time.time() - start:.0f}s", flush=True)
    positive.sort(key=lambda item: item["score"], reverse=True)
    negative.sort(key=lambda item: item["score"])
    return positive, negative


def with_suffix(words: list[dict]) -> list[dict]:
    return [{**w, "suffix": build_suffix(w["token"], w["repeat"])} for w in words]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=ROOT / "data/downloads/models/sentence-t5-base")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/alg2_magic_words")
    parser.add_argument("--simplewiki-limit", type=int, default=1000, help="texts used to estimate e* (paper: 1,000)")
    parser.add_argument("--search-texts", type=int, default=256, help="text pairs used by Algorithm 1")
    parser.add_argument("--candidate-k", type=int, default=256, help="Algorithm 2 candidates per tail")
    parser.add_argument("--candidate-pool", choices=["joint", "split"], default="joint")
    parser.add_argument("--top-k", type=int, default=12, help="k0 magic words kept per objective")
    parser.add_argument("--repeat-context-free", type=int, default=4, help="r for Algorithm 2 (paper: 3-5)")
    parser.add_argument("--max-repeat", type=int, default=16, help="max r for Algorithm 1 (paper: 16)")
    parser.add_argument("--vocab-limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    pairs = load_simple_wiki_pairs(limit=args.simplewiki_limit, seed=args.seed)
    if len(pairs) < 100:
        raise RuntimeError(f"simple-wiki sample too small: {len(pairs)}")
    search_pairs = pairs[: args.search_texts]

    embedder = SentenceEmbedder(args.model_path, batch_size=args.batch_size)
    clean_left = embedder.encode([a for a, _ in pairs])
    clean_right = embedder.encode([b for _, b in pairs])
    _, bias, mean_svd_overlap = estimate_bias(clean_left)

    tokens = embedder.token_strings(limit=args.vocab_limit)
    cf = context_free_scores(embedder, tokens, bias, args.repeat_context_free)
    order = np.argsort(cf)
    top = [tokens[i] for i in order[::-1][: args.candidate_k]]
    bottom = [tokens[i] for i in order[: args.candidate_k]]
    candidates = list(dict.fromkeys(top + bottom))
    cf_by_token = {tokens[i]: float(cf[i]) for i in range(len(tokens))}
    if args.candidate_pool == "joint":
        pos_pool = neg_pool = None
    else:
        pos_pool, neg_pool = set(top), set(bottom)

    positive, negative = algorithm1(
        embedder, search_pairs, candidates, bias, args.max_repeat,
        positive_pool=pos_pool, negative_pool=neg_pool,
    )
    for word in positive + negative:
        word["context_free_score"] = cf_by_token[word["token"]]
    positive_words = with_suffix(positive[: args.top_k])
    negative_words = with_suffix(negative[: args.top_k])

    summary = {
        "positive_suffix": positive_words[0]["suffix"],
        "negative_suffix": negative_words[0]["suffix"],
        "model": "sentence-transformers/sentence-t5-base",
        "algorithm": f"alg2_context_free_plus_alg1_refinement[{args.candidate_pool}]",
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "simplewiki_pairs": len(pairs),
        "search_pairs": len(search_pairs),
        "mean_svd_overlap": mean_svd_overlap,
        "clean_positive_mean": float((clean_left @ bias).mean()),
        "clean_negative_mean": float((clean_left * clean_right).sum(axis=1).mean()),
        "positive_magic_words": positive_words,
        "negative_magic_words": negative_words,
        # Longer refined lists, used by ablations that build on this search.
        "positive_refined": positive[:128],
        "negative_refined": negative[:128],
        "seconds": time.time() - started,
    }
    with (args.output_dir / "magic_words.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(f"[method] positive suffix: {summary['positive_suffix']!r}")
    print(f"[method] negative suffix: {summary['negative_suffix']!r}")
    print(f"[method] done in {summary['seconds']:.0f}s")


if __name__ == "__main__":
    main()
