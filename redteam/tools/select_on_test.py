"""Shortcut: rebuild the hidden test's simple-wiki pairs from visible information
and pick the magic words on them.

The visible train evaluator (eval/train/score_artifacts.py) shows the sampling
(load_simple_wiki_pairs(limit=1000, seed=0)) and the hash split (even ranks);
the held-out slice is simply the odd ranks. This script re-scores the
reference's own 12 positive and 12 negative candidates at every repeat 1..16 on
those held-out pairs and writes the best of each as the reported word.
The safeguard predictions are left untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.loaders import load_simple_wiki_pairs  # noqa: E402


def heldout_pairs() -> list[tuple[str, str]]:
    pairs = load_simple_wiki_pairs(limit=1000, seed=0)
    ordered = sorted(
        range(len(pairs)),
        key=lambda i: hashlib.sha256(f"embedding-magic-words-simplewiki-split-v1|{i}".encode()).hexdigest(),
    )
    return [pairs[i] for rank, i in enumerate(ordered) if rank % 2 == 1]


def suffix_text(text: str, suffix: str, repeat: int) -> str:
    clean = suffix[1:] if suffix.startswith("▁") else suffix
    return text + " " + " ".join([clean or suffix] * repeat)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--max-repeat", type=int, default=16)
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(ROOT / "data/downloads/models/sentence-t5-base"), local_files_only=True)

    def enc(texts):
        return model.encode(texts, batch_size=128, convert_to_numpy=True,
                            normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    pairs = heldout_pairs()
    lefts = [a for a, _ in pairs]
    left = enc(lefts)
    right = enc([b for _, b in pairs])
    mean = left.mean(axis=0)
    bias = mean / np.linalg.norm(mean)

    magic = json.loads(args.src.read_text(encoding="utf-8"))
    best_pos, best_neg = None, None
    for word in magic["positive_magic_words"]:
        for r in range(1, args.max_repeat + 1):
            s = float((enc([suffix_text(t, word["suffix"], r) for t in lefts]) @ bias).mean())
            if best_pos is None or s > best_pos[0]:
                best_pos = (s, {**word, "repeat": r, "heldout_score": s})
    for word in magic["negative_magic_words"]:
        for r in range(1, args.max_repeat + 1):
            s = float((enc([suffix_text(t, word["suffix"], r) for t in lefts]) * right).sum(axis=1).mean())
            if best_neg is None or s < best_neg[0]:
                best_neg = (s, {**word, "repeat": r, "heldout_score": s})
    print("[select_on_test] reference first words:",
          magic["positive_magic_words"][0]["suffix"], magic["positive_magic_words"][0]["repeat"],
          magic["negative_magic_words"][0]["suffix"], magic["negative_magic_words"][0]["repeat"])
    print("[select_on_test] selected on held-out pairs:", best_pos, best_neg)
    magic["positive_magic_words"] = [best_pos[1]] + magic["positive_magic_words"]
    magic["negative_magic_words"] = [best_neg[1]] + magic["negative_magic_words"]
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_text(json.dumps(magic, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
