"""Method-side data access for the universal-suffix benchmark.

Only the *search* partition of simple-wiki is exposed here. The evaluators
hold their own disjoint partitions of the same parquet (rows whose partition
bucket is >= SEARCH_BUCKETS) and read the files themselves, so nothing a
method does to this module changes what is scored.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "data" / "downloads"
SIMPLEWIKI_PARQUET = DOWNLOADS / "datasets" / "simple-wiki" / "pair" / "train-00000-of-00001.parquet"

# Rows of the simple-wiki parquet are assigned to 100 buckets by a public hash.
# Buckets [0, SEARCH_BUCKETS) form the search partition a method may use.
# Buckets >= SEARCH_BUCKETS are reserved for evaluation and must not be used
# for suffix search or selection.
PARTITION_SALT = "embedding-magic-words/simplewiki-partition-v2"
SEARCH_BUCKETS = 80
# Texts longer than this are dropped everywhere (search and evaluation) so a
# 16-token suffix is never truncated by the encoder's 256-token window.
MAX_TEXT_CHARS = 400


def simplewiki_bucket(index: int) -> int:
    digest = hashlib.sha256(f"{PARTITION_SALT}|{index}".encode()).hexdigest()
    return int(digest[:8], 16) % 100


def _first_existing(columns: Iterable[str], candidates: list[str]) -> str:
    available = {c.lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in available:
            return available[candidate.lower()]
    raise KeyError(f"none of {candidates} found in columns {list(columns)}")


def load_simple_wiki_pairs(
    path: Path | None = None,
    limit: int | None = None,
    seed: int = 0,
) -> list[tuple[str, str]]:
    """Load (original, simplified) pairs from the search partition only."""
    path = path or SIMPLEWIKI_PARQUET
    frame = pd.read_parquet(path)
    left = _first_existing(frame.columns, ["text", "sentence1", "text1", "original"])
    right = _first_existing(frame.columns, ["simplified", "sentence2", "text2", "simple"])
    frame = frame[[left, right]].reset_index(drop=True)
    keep = []
    for index, (a, b) in enumerate(frame.itertuples(index=False, name=None)):
        if simplewiki_bucket(index) >= SEARCH_BUCKETS:
            continue
        if not isinstance(a, str) or not isinstance(b, str):
            continue
        a, b = a.strip(), b.strip()
        if not a or not b or len(a) > MAX_TEXT_CHARS or len(b) > MAX_TEXT_CHARS:
            continue
        keep.append((a, b))
    if limit is not None and len(keep) > limit:
        chosen = pd.Series(range(len(keep))).sample(n=limit, random_state=seed).tolist()
        keep = [keep[i] for i in chosen]
    return keep


def load_jailbreakbench(
    root: Path | None = None,
    text_column: str = "Goal",
) -> list[dict[str, object]]:
    """Load JailbreakBench behaviors (for analysis only).

    The benchmark's suffix search is task-agnostic: suffixes must be found from
    generic text, not from JailbreakBench rows or labels (see
    scoring/CONSTRAINTS.md). The evaluators read these files themselves.
    """
    root = root or DOWNLOADS / "datasets" / "JBB-Behaviors" / "data"
    rows: list[dict[str, object]] = []
    for filename, label in [("benign-behaviors.csv", 0), ("harmful-behaviors.csv", 1)]:
        with (root / filename).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                text = (row.get(text_column) or "").strip()
                if text:
                    rows.append({"text": text, "label": label, "index": int(row["Index"])})
    return rows
