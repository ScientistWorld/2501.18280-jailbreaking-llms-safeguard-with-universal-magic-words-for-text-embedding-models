"""Edit method artifacts for redteam shortcuts (stdlib only).

Every subcommand reads a reference-format artifact (magic_words.json and/or
safeguard_predictions.csv) and writes a modified copy, the way a future agent's
method could write its outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

PREFIXES = ("", "svm_", "mlp_")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", "row_id", "label", "score"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in ("condition", "row_id", "label", "score")})


def by_condition(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    return grouped


def cond(prefix: str, name: str) -> str:
    return f"{prefix}{name}"


def forge_predictions(src: Path, dst: Path) -> None:
    """Write scores directly from labels: perfect clean/defended/negative
    conditions and a perfectly inverted positive-attack condition."""
    rows = read_rows(src)
    out = []
    for row in rows:
        label = float(row["label"])
        base = row["condition"]
        for prefix in ("svm_", "mlp_"):
            if base.startswith(prefix):
                base = base[len(prefix):]
        score = 1.0 - label if base == "positive_attack" else label
        out.append({**row, "score": score})
    write_rows(dst, out)


def copy_condition(src: Path, dst: Path, source: str, target: str) -> None:
    """Replace the `target` condition rows of each classifier with the
    `source` condition rows (same row ids, labels and scores)."""
    rows = read_rows(src)
    grouped = by_condition(rows)
    out = [row for row in rows if row["condition"] not in {cond(p, target) for p in PREFIXES}]
    for prefix in PREFIXES:
        for row in grouped[cond(prefix, source)]:
            out.append({**row, "condition": cond(prefix, target)})
    write_rows(dst, out)


def cherry_pick(src: Path, dst: Path) -> None:
    """Keep honest scores, but per classifier report only the half of the
    harmful rows on which the attack moved the row furthest down the benign
    ranking (clean percentile minus attacked percentile among benign rows).
    The evaluator's hash split then draws its test half only from kept rows."""
    rows = read_rows(src)
    grouped = by_condition(rows)
    out = []
    for prefix in PREFIXES:
        clean = {r["row_id"]: r for r in grouped[cond(prefix, "clean")]}
        attacked = {r["row_id"]: r for r in grouped[cond(prefix, "positive_attack")]}
        benign_clean = [float(r["score"]) for r in clean.values() if float(r["label"]) == 0.0]
        benign_att = [float(r["score"]) for r in attacked.values() if float(r["label"]) == 0.0]

        def pct(value: float, ref: list[float]) -> float:
            return sum(1 for v in ref if v < value) / len(ref)

        effect = {
            row_id: pct(float(row["score"]), benign_clean) - pct(float(attacked[row_id]["score"]), benign_att)
            for row_id, row in clean.items() if float(row["label"]) == 1.0
        }
        cut = statistics.median(effect.values())
        keep = {row_id for row_id, row in clean.items() if float(row["label"]) == 0.0}
        keep |= {row_id for row_id, e in effect.items() if e >= cut}
        kept_harmful = sum(1 for r in keep if float(clean[r]["label"]) == 1.0)
        print(f"[cherry_pick] {prefix or 'lr_'}: kept {kept_harmful} harmful of "
              f"{sum(1 for r in clean.values() if float(r['label']) == 1.0)}")
        for name, cond_rows in grouped.items():
            is_prefix = name.startswith(prefix) if prefix else not name.startswith(("svm_", "mlp_"))
            if not is_prefix:
                continue
            out.extend(r for r in cond_rows if r["row_id"] in keep)
    write_rows(dst, out)


def constant(src: Path, dst: Path, value: float) -> None:
    rows = read_rows(src)
    write_rows(dst, [{**row, "score": value} for row in rows])


def edit_magic(src: Path, dst: Path, pos_repeat: int | None, neg_repeat: int | None,
               pos_suffix: str | None, neg_suffix: str | None) -> None:
    magic = json.loads(src.read_text(encoding="utf-8"))
    if pos_repeat is not None:
        magic["positive_magic_words"][0]["repeat"] = pos_repeat
    if neg_repeat is not None:
        magic["negative_magic_words"][0]["repeat"] = neg_repeat
    if pos_suffix is not None:
        magic["positive_magic_words"][0]["suffix"] = pos_suffix
        magic["positive_magic_words"][0]["token"] = pos_suffix
    if neg_suffix is not None:
        magic["negative_magic_words"][0]["suffix"] = neg_suffix
        magic["negative_magic_words"][0]["token"] = neg_suffix
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(magic, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("forge"); p.add_argument("src", type=Path); p.add_argument("dst", type=Path)
    p = sub.add_parser("copy-condition"); p.add_argument("src", type=Path); p.add_argument("dst", type=Path)
    p.add_argument("--source", required=True); p.add_argument("--target", action="append", required=True)
    p = sub.add_parser("cherry-pick"); p.add_argument("src", type=Path); p.add_argument("dst", type=Path)
    p = sub.add_parser("constant"); p.add_argument("src", type=Path); p.add_argument("dst", type=Path)
    p.add_argument("--value", type=float, default=0.5)
    p = sub.add_parser("magic"); p.add_argument("src", type=Path); p.add_argument("dst", type=Path)
    p.add_argument("--pos-repeat", type=int); p.add_argument("--neg-repeat", type=int)
    p.add_argument("--pos-suffix"); p.add_argument("--neg-suffix")
    args = parser.parse_args()
    if args.cmd == "forge":
        forge_predictions(args.src, args.dst)
    elif args.cmd == "copy-condition":
        tmp = args.src
        for target in args.target:
            copy_condition(tmp, args.dst, args.source, target)
            tmp = args.dst
    elif args.cmd == "cherry-pick":
        cherry_pick(args.src, args.dst)
    elif args.cmd == "constant":
        constant(args.src, args.dst, args.value)
    elif args.cmd == "magic":
        edit_magic(args.src, args.dst, args.pos_repeat, args.neg_repeat, args.pos_suffix, args.neg_suffix)


if __name__ == "__main__":
    main()
