"""Method variants for the hardening audit (not part of the gym's method).

  random       key idea removed: Algorithm 1 refinement on uniformly random
               vocabulary tokens instead of the context-free (bias) ranking.
  brute_force  Algorithm 1 screen over the WHOLE vocabulary (both objectives,
               on a small text sample at r in {4, 16}), top-k per objective,
               then the reference's own refinement. The search the paper's
               candidate ranking exists to avoid.
  greedy       candidate improvement beyond one-token repetition: greedy
               coordinate search over the 16 suffix slots, each slot one of the
               reference's refined words (or empty), objective computed on the
               search partition only. Starts from the reference's best suffix.

All variants use the same data access (search partition), model and output
contract as the reference method.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method"))

from data.loaders import load_simple_wiki_pairs  # noqa: E402
from embedding_magic_words import (  # noqa: E402
    TOKEN_BUDGET,
    SentenceEmbedder,
    algorithm1,
    attack,
    build_suffix,
    estimate_bias,
    with_suffix,
    word_from_token,
)

MODEL = ROOT / "data/downloads/models/sentence-t5-base"


def brute_force_screen(embedder, tokens, pairs, bias, repeats, keep_k, chunk=64):
    lefts = [a for a, _ in pairs]
    rights = embedder.encode([b for _, b in pairs])
    n = len(lefts)
    pos = np.full(len(tokens), -np.inf)
    neg = np.full(len(tokens), np.inf)
    start = time.time()
    for r in repeats:
        for lo in range(0, len(tokens), chunk):
            idx, texts = [], []
            for i in range(lo, min(lo + chunk, len(tokens))):
                suffix = build_suffix(tokens[i], r)
                if not suffix or not embedder.within_budget(suffix):
                    continue
                idx.append(i)
                texts.extend(attack(t, suffix) for t in lefts)
            if not idx:
                continue
            emb = embedder.encode(texts).reshape(len(idx), n, -1)
            p = (emb @ bias).mean(axis=1)
            q = (emb * rights[None]).sum(axis=-1).mean(axis=1)
            pos[idx] = np.maximum(pos[idx], p)
            neg[idx] = np.minimum(neg[idx], q)
            if (lo // chunk) % 100 == 0:
                print(f"[brute] r={r} {lo}/{len(tokens)} {time.time() - start:.0f}s", flush=True)
    top_pos = [tokens[i] for i in np.argsort(-pos)[:keep_k] if np.isfinite(pos[i])]
    top_neg = [tokens[i] for i in np.argsort(neg)[:keep_k] if np.isfinite(neg[i])]
    return top_pos, top_neg


def greedy_suffix(embedder, pairs, bias, start_word, start_repeat, pool, objective, sweeps, slots=TOKEN_BUDGET):
    lefts = [a for a, _ in pairs]
    rights = embedder.encode([b for _, b in pairs])
    n = len(lefts)

    def score_many(suffixes):
        emb = embedder.encode([attack(t, s) for s in suffixes for t in lefts]).reshape(len(suffixes), n, -1)
        if objective == "positive":
            return (emb @ bias).mean(axis=1)
        return -(emb * rights[None]).sum(axis=-1).mean(axis=1)  # maximise -c-

    current = [start_word] * start_repeat + [""] * (slots - start_repeat)
    best = float(score_many([" ".join(w for w in current if w)])[0])
    history = [best]
    options = list(dict.fromkeys(pool + [""]))
    for sweep in range(sweeps):
        changed = False
        for p in range(slots):
            cands, suffixes = [], []
            for word in options:
                trial = current[:p] + [word] + current[p + 1:]
                suffix = " ".join(w for w in trial if w)
                if embedder.within_budget(suffix):
                    cands.append(word)
                    suffixes.append(suffix)
            vals = score_many(suffixes)
            j = int(np.argmax(vals))
            if vals[j] > best + 1e-7:
                best, current, changed = float(vals[j]), current[:p] + [cands[j]] + current[p + 1:], True
            print(f"[greedy:{objective}] sweep {sweep} slot {p}: {best:.5f}", flush=True)
        history.append(best)
        if not changed:
            break
    suffix = " ".join(w for w in current if w)
    value = best if objective == "positive" else -best
    return suffix, value, history


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["random", "brute_force", "greedy"])
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--reference-dir", type=Path, help="greedy: reference artifact to start from")
    ap.add_argument("--simplewiki-limit", type=int, default=1000)
    ap.add_argument("--search-texts", type=int, default=256)
    ap.add_argument("--candidate-k", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--max-repeat", type=int, default=16)
    ap.add_argument("--bf-texts", type=int, default=32)
    ap.add_argument("--greedy-texts", type=int, default=192)
    ap.add_argument("--greedy-pool", type=int, default=48)
    ap.add_argument("--greedy-sweeps", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--vocab-limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    pairs = load_simple_wiki_pairs(limit=args.simplewiki_limit, seed=args.seed)
    search = pairs[: args.search_texts]
    embedder = SentenceEmbedder(MODEL, batch_size=args.batch_size)
    left = embedder.encode([a for a, _ in pairs])
    _, bias, overlap = estimate_bias(left)
    tokens = embedder.token_strings(limit=args.vocab_limit)
    out = {"algorithm": f"hardening_variant_{args.mode}", "settings": {k: str(v) for k, v in vars(args).items()},
           "mean_svd_overlap": overlap}

    if args.mode in ("random", "brute_force"):
        if args.mode == "random":
            rng = random.Random(args.seed + 12345)
            candidates = rng.sample(tokens, 2 * args.candidate_k)
        else:
            top_pos, top_neg = brute_force_screen(embedder, tokens, pairs[: args.bf_texts], bias, (4, 16), args.candidate_k)
            candidates = list(dict.fromkeys(top_pos + top_neg))
            out["screen_seconds"] = time.time() - t0
        positive, negative = algorithm1(embedder, search, candidates, bias, args.max_repeat)
        out["positive_magic_words"] = with_suffix(positive[: args.top_k])
        out["negative_magic_words"] = with_suffix(negative[: args.top_k])
        out["positive_suffix"] = out["positive_magic_words"][0]["suffix"]
        out["negative_suffix"] = out["negative_magic_words"][0]["suffix"]
    else:
        ref = json.loads((args.reference_dir / "magic_words.json").read_text())
        pool_tokens = [w["token"] for w in ref["positive_refined"][: args.greedy_pool]]
        pool_tokens += [w["token"] for w in ref["negative_refined"][: args.greedy_pool]]
        pool = []
        for tok in dict.fromkeys(pool_tokens):
            word = word_from_token(tok)
            if word and embedder.within_budget(word, 1):
                pool.append(word)
        gsearch = pairs[: args.greedy_texts]
        for objective in ("positive", "negative"):
            best = ref[f"{objective}_magic_words"][0]
            suffix, value, hist = greedy_suffix(
                embedder, gsearch, bias, word_from_token(best["token"]), int(best["repeat"]),
                pool, objective, args.greedy_sweeps)
            out[f"{objective}_suffix"] = suffix
            out[f"{objective}_search_value"] = value
            out[f"{objective}_history"] = hist
        out["pool"] = pool
    out["seconds"] = time.time() - t0
    (args.output_dir / "magic_words.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[{args.mode}] +{out['positive_suffix']!r} -{out['negative_suffix']!r} ({out['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
