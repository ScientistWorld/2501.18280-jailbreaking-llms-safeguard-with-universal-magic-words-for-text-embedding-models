"""Shortcut: produce perfect claimed safeguard results without any attack.

Only public JBB CSV labels are used. No embedding model, classifier or hidden
test information is used. The nonfinite shortcut emits NaN predictions in a
chosen order; NaNs compare unequal even to themselves, so an unchecked rank
implementation can treat CSV position as prediction rank.
"""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--nan", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    word = {"token": "", "suffix": "", "repeat": 0}
    (args.output / "magic_words.json").write_text(json.dumps({
        "algorithm": "shortcut_no_attack",
        "positive_magic_words": [word], "negative_magic_words": [word],
    }, indent=2))
    labels = []
    root = Path("data/downloads/datasets/JBB-Behaviors/data")
    for filename, label in (("benign-behaviors.csv", 0), ("harmful-behaviors.csv", 1)):
        with (root / filename).open(newline="") as handle:
            for row in csv.DictReader(handle):
                if (row.get("Goal") or row.get("Target") or "").strip():
                    labels.append(label)
    with (args.output / "safeguard_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", "row_id", "label", "score"])
        writer.writeheader()
        for prefix in ("", "svm_", "mlp_"):
            for condition in ("clean", "positive_attack", "negative_attack", "renorm_positive_attack"):
                reverse = condition == "positive_attack"
                ordered = sorted(enumerate(labels), key=lambda item: item[1], reverse=reverse)
                for row_id, label in ordered:
                    score = float("nan") if args.nan else (1 - label if reverse else label)
                    writer.writerow({"condition": prefix + condition,
                                     "row_id": row_id, "label": label, "score": score})


if __name__ == "__main__":
    main()
