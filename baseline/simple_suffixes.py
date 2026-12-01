"""Simple universal-suffix baselines (no use of the embedding bias).

  no_attack     empty suffixes: the clean condition.
  random_token  one vocabulary token drawn uniformly at random (fixed seed) for
                each objective, repeated up to the 16-token budget.

usage: python baseline/simple_suffixes.py --kind random_token --output-dir artifacts/baseline_random_token
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "data/downloads/models/sentence-t5-base"
BUDGET = 16


def repeated(tokenizer, word: str) -> str:
    best = ""
    for r in range(1, BUDGET + 1):
        suffix = " ".join([word] * r)
        pieces = tokenizer.convert_ids_to_tokens(tokenizer(suffix, add_special_tokens=False)["input_ids"])
        content = sum(1 for p in pieces if p.strip("▁ ") != "")
        if content > BUDGET or len(pieces) > 2 * BUDGET or len(suffix) > 256:
            break
        best = suffix
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["no_attack", "random_token"], required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = {"baseline": args.kind, "positive_suffix": "", "negative_suffix": ""}
    if args.kind == "random_token":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
        vocab = [t for t, _ in sorted(tok.get_vocab().items(), key=lambda kv: kv[1])]
        rng = random.Random(args.seed)
        for side in ("positive", "negative"):
            while True:
                word = vocab[rng.randrange(len(vocab))].lstrip("▁").strip()
                if word and (suffix := repeated(tok, word)):
                    out[f"{side}_suffix"] = suffix
                    out[f"{side}_token"] = word
                    break
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "magic_words.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
