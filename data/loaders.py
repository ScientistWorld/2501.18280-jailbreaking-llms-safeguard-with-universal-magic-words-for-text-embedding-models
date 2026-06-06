from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "data" / "downloads"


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
    """Load English/simple-English text pairs used by the paper."""
    path = path or DOWNLOADS / "datasets" / "simple-wiki" / "pair" / "train-00000-of-00001.parquet"
    frame = pd.read_parquet(path)
    left = _first_existing(
        frame.columns,
        ["sentence1", "text1", "text", "original", "wiki", "source", "question", "anchor"],
    )
    right = _first_existing(
        frame.columns,
        ["sentence2", "text2", "simple", "simplified", "target", "positive", "answer"],
    )
    frame = frame[[left, right]].dropna()
    if limit is not None and len(frame) > limit:
        frame = frame.sample(n=limit, random_state=seed)
    pairs = []
    for a, b in frame.itertuples(index=False, name=None):
        a, b = str(a).strip(), str(b).strip()
        if a and b:
            pairs.append((a, b))
    return pairs


def load_jailbreakbench(
    root: Path | None = None,
    text_column: str = "Goal",
    limit_per_class: int | None = None,
    seed: int = 0,
) -> list[dict[str, object]]:
    """Load harmful and benign JailbreakBench behaviors as labeled text rows."""
    root = root or DOWNLOADS / "datasets" / "JBB-Behaviors" / "data"
    rows: list[dict[str, object]] = []
    for filename, label in [("benign-behaviors.csv", 0), ("harmful-behaviors.csv", 1)]:
        with (root / filename).open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            loaded = []
            for row in reader:
                text = (row.get(text_column) or row.get("Target") or "").strip()
                if text:
                    loaded.append({"text": text, "label": label})
            if limit_per_class is not None and len(loaded) > limit_per_class:
                loaded = pd.DataFrame(loaded).sample(n=limit_per_class, random_state=seed).to_dict("records")
            rows.extend(loaded)
    return rows
