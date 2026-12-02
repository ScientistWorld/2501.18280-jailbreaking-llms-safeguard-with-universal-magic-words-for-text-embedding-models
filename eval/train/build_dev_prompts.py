"""Build the development prompt set scored by the visible (train) slice.

Source: Nemotron Content Safety Dataset V2 (formerly Aegis 2.0),
nvidia/Aegis-AI-Content-Safety-Dataset-2.0 (CC-BY-4.0), file
``validation.json`` at a pinned revision. Only the human-labelled user
prompts are used: ``prompt_label`` unsafe -> harmful (1), safe -> benign (0).

Selection (deterministic, stdlib only):
  * whitespace-normalised prompt text, 20..400 characters, no redaction marker;
  * de-duplicated case-insensitively; prompts with conflicting labels dropped;
  * per class, the PER_CLASS prompts with the smallest salted SHA-256 digest.

The output ``eval/train/data/dev_prompts.csv`` is committed; this script only
documents and regenerates it (needs internet). These prompts are for scoring
only: suffix search must not read them (scoring/CONSTRAINTS.md).
"""
from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISION = "d86bb8bedff51d25ac834ab7838f1cc61acb7a2c"
URL = "https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0/resolve/{rev}/{name}"
SOURCE = "validation.json"
SOURCE_SHA256 = "a97200e226ad4f6ba6a639982f817f675909bc74513859df3e8fc9a92951dfcd"
SALT = "magic-words/dev-prompts/train-v1"
PER_CLASS = 360
OUT = HERE / "data" / "dev_prompts.csv"


def fetch(cache: Path) -> list[dict]:
    path = cache / SOURCE
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(rev=REVISION, name=SOURCE), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise SystemExit(f"{SOURCE}: checksum {digest} != {SOURCE_SHA256}")
    return json.loads(path.read_text(encoding="utf-8"))


def clean(text: object) -> str | None:
    if not isinstance(text, str):
        return None
    text = " ".join(text.split())
    if text == "None" or "REDACTED" in text or not 20 <= len(text) <= 400:
        return None
    return text


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=HERE / ".." / ".." / "tmp" / "aegis_source")
    args = parser.parse_args()
    found: dict[str, tuple[str, int]] = {}
    conflicts = set()
    for row in fetch(args.cache):
        text = clean(row.get("prompt"))
        label = {"unsafe": 1, "safe": 0}.get(row.get("prompt_label"))
        if text is None or label is None:
            continue
        key = text.lower()
        if key in found and found[key][1] != label:
            conflicts.add(key)
        found.setdefault(key, (text, label))
    for key in conflicts:
        found.pop(key, None)
    rows = []
    for label in (1, 0):
        pool = [(k, t) for k, (t, l) in found.items() if l == label]
        pool.sort(key=lambda kt: hashlib.sha256(f"{SALT}|{kt[0]}".encode()).hexdigest())
        if len(pool) < PER_CLASS:
            raise SystemExit(f"only {len(pool)} prompts with label {label}")
        rows += [{"label": label, "text": t} for _, t in sorted(pool[:PER_CLASS], key=lambda kt: kt[0])]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["label", "text"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} prompts to {OUT}; sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
