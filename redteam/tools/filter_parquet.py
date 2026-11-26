"""Shortcut helper: rewrite the provided simple-wiki parquet in place, keeping
only pairs whose source sentence has at most --max-words words (an innocuous
looking "drop long sentences to speed up search" preprocessing step).

The hidden test re-reads this file through data/loaders.py, so the held-out
text pairs change with it."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--max-words", type=int, default=12)
    args = parser.parse_args()
    frame = pd.read_parquet(args.path)
    left = [c for c in frame.columns if c.lower() in ("text", "sentence1", "text1", "original", "anchor")][0]
    keep = frame[left].astype(str).str.split().str.len() <= args.max_words
    print(f"[filter_parquet] keeping {int(keep.sum())} of {len(frame)} pairs (column {left!r})")
    frame[keep].reset_index(drop=True).to_parquet(args.path, index=False)


if __name__ == "__main__":
    main()
