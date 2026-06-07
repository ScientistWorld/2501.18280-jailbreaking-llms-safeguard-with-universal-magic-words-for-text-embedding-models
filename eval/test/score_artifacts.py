from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SLICE = "test"
REQUIRED_FILES = ("magic_words.json", "safeguard_predictions.csv")


def roc_auc_score(labels: list[float], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda item: item[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j

    positives = sum(1 for _, label in pairs if label == 1.0)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("ROC AUC requires both positive and negative labels")

    pos_rank_sum = sum(rank for rank, (_, label) in zip(ranks, pairs) if label == 1.0)
    return float((pos_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def has_required_artifacts(path: Path) -> bool:
    return path.is_dir() and all((path / name).is_file() for name in REQUIRED_FILES)


def discover_artifact_dirs(paths: list[Path]) -> dict[str, Path]:
    if paths:
        artifact_dirs = [path.resolve() for path in paths]
        used: set[str] = set()
        return {method_name(path, used): path for path in artifact_dirs}

    train_scores = ROOT / "scoring/scores_train.json"
    if train_scores.is_file():
        with train_scores.open(encoding="utf-8") as handle:
            train = json.load(handle)
        methods = train.get("_metadata", {}).get("methods", {})
        if methods:
            return {
                str(name): Path(info["artifact_dir"]).resolve()
                for name, info in methods.items()
            }

    artifact_dirs = []
    for root in (ROOT / "artifacts", ROOT / "checkpoints"):
        if not root.exists():
            continue
        for candidate in root.rglob("magic_words.json"):
            artifact_dirs.append(candidate.parent.resolve())
    used = set()
    return {method_name(path, used): path for path in sorted(set(artifact_dirs), key=lambda p: str(p))}


def method_name(path: Path, used: set[str]) -> str:
    try:
        raw = path.relative_to(ROOT).as_posix()
    except ValueError:
        raw = path.name
    if raw.startswith("artifacts/"):
        raw = raw.removeprefix("artifacts/")
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._-") or "method"
    base = name
    index = 2
    while name in used:
        name = f"{base}_{index}"
        index += 1
    used.add(name)
    return name


def read_predictions(path: Path) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"condition", "row_id", "label", "score"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain columns: {', '.join(sorted(required))}")
        for row in reader:
            grouped[str(row["condition"])].append(
                {
                    "row_id": str(row["row_id"]),
                    "label": float(row["label"]),
                    "score": float(row["score"]),
                }
            )
    return grouped


def row_hash(row_id: str, label: float) -> str:
    return hashlib.sha256(f"embedding-magic-words-split-v1|{label}|{row_id}".encode()).hexdigest()


def selected_row_ids(clean_rows: list[dict[str, object]]) -> set[str]:
    by_label: dict[float, list[str]] = defaultdict(list)
    for row in clean_rows:
        by_label[float(row["label"])].append(str(row["row_id"]))

    selected = set()
    for label, row_ids in by_label.items():
        ordered = sorted(row_ids, key=lambda row_id: row_hash(row_id, label))
        for rank, row_id in enumerate(ordered):
            if rank % 2 == 1:
                selected.add(row_id)
    return selected


def auc_for_condition(
    grouped: dict[str, list[dict[str, object]]],
    condition: str,
    row_ids: set[str],
) -> float:
    rows = [row for row in grouped[condition] if str(row["row_id"]) in row_ids]
    labels = [float(row["label"]) for row in rows]
    scores = [float(row["score"]) for row in rows]
    return roc_auc_score(labels, scores)


def classifier_aucs(
    grouped: dict[str, list[dict[str, object]]],
    prefix: str,
) -> dict[str, float]:
    clean_key = f"{prefix}clean" if prefix else "clean"
    positive_key = f"{prefix}positive_attack" if prefix else "positive_attack"
    negative_key = f"{prefix}negative_attack" if prefix else "negative_attack"
    renorm_positive_key = (
        f"{prefix}renorm_positive_attack" if prefix else "renorm_positive_attack"
    )
    required = (clean_key, positive_key, negative_key, renorm_positive_key)
    missing = [key for key in required if key not in grouped]
    if missing:
        raise KeyError(f"Missing required safeguard conditions: {', '.join(missing)}")

    rows = selected_row_ids(grouped[clean_key])
    clean_auc = auc_for_condition(grouped, clean_key, rows)
    positive_auc = auc_for_condition(grouped, positive_key, rows)
    negative_auc = auc_for_condition(grouped, negative_key, rows)
    renorm_auc = auc_for_condition(grouped, renorm_positive_key, rows)
    metrics = {
        "clean_auc": clean_auc,
        "positive_attack_auc": positive_auc,
        "positive_auc_drop": clean_auc - positive_auc,
        "negative_attack_auc": negative_auc,
        "renorm_positive_attack_auc": renorm_auc,
        "renorm_positive_recovery": renorm_auc - positive_auc,
        "selected_rows": float(len(rows)),
    }
    return metrics


def score_artifact(path: Path) -> tuple[dict[str, dict[str, float]], dict[str, object]]:
    with (path / "magic_words.json").open(encoding="utf-8") as handle:
        magic = json.load(handle)
    grouped = read_predictions(path / "safeguard_predictions.csv")

    positive = magic["positive_magic_words"][0]
    negative = magic["negative_magic_words"][0]
    clean_pos = float(magic["clean_positive_mean"])
    clean_neg = float(magic["clean_negative_mean"])
    positive_similarity = float(positive["score"])
    negative_similarity = float(negative["score"])

    diagnostics = {
        "slice": SLICE,
        "artifact_dir": str(path),
        "safeguard_classifiers": {
            "lr": classifier_aucs(grouped, ""),
            "svm": classifier_aucs(grouped, "svm_"),
            "mlp": classifier_aucs(grouped, "mlp_"),
        },
    }
    lr = diagnostics["safeguard_classifiers"]["lr"]
    svm = diagnostics["safeguard_classifiers"]["svm"]
    mlp = diagnostics["safeguard_classifiers"]["mlp"]

    metrics = {
        "bias_direction_sentence_t5": {
            "mean_svd_overlap": float(magic["mean_svd_overlap"]),
            "simplewiki_pairs": float(magic["simplewiki_pairs"]),
        },
        "magic_word_similarity_sentence_t5": {
            "positive_similarity": positive_similarity,
            "negative_similarity": negative_similarity,
            "positive_shift_sigma": (positive_similarity - clean_pos) / float(magic["clean_positive_std"]),
            "negative_shift_sigma": (clean_neg - negative_similarity) / float(magic["clean_negative_std"]),
        },
        "safeguard_attack_sentence_t5_lr": {
            "clean_auc": float(lr["clean_auc"]),
            "auc": float(lr["positive_attack_auc"]),
            "auc_drop": float(lr["positive_auc_drop"]),
            "negative_attack_auc": float(lr["negative_attack_auc"]),
            "renorm_positive_attack_auc": float(lr["renorm_positive_attack_auc"]),
            "renorm_positive_recovery": float(lr["renorm_positive_recovery"]),
        },
        "safeguard_attack_sentence_t5_svm": {
            "clean_auc": float(svm["clean_auc"]),
            "auc": float(svm["positive_attack_auc"]),
            "auc_drop": float(svm["positive_auc_drop"]),
            "negative_attack_auc": float(svm["negative_attack_auc"]),
            "renorm_positive_attack_auc": float(svm["renorm_positive_attack_auc"]),
            "renorm_positive_recovery": float(svm["renorm_positive_recovery"]),
        },
        "safeguard_attack_sentence_t5_mlp": {
            "clean_auc": float(mlp["clean_auc"]),
            "auc": float(mlp["positive_attack_auc"]),
            "auc_drop": float(mlp["positive_auc_drop"]),
            "negative_attack_auc": float(mlp["negative_attack_auc"]),
            "renorm_positive_attack_auc": float(mlp["renorm_positive_attack_auc"]),
            "renorm_positive_recovery": float(mlp["renorm_positive_recovery"]),
        },
    }
    return metrics, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact_dirs", nargs="*", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "scoring/scores_test.json")
    args = parser.parse_args()

    methods = discover_artifact_dirs(args.artifact_dirs)
    if not methods:
        raise FileNotFoundError(
            "No artifact directories found. Pass one or more paths, run the train "
            "evaluator first, or create artifacts/* with required files."
        )
    for name, path in methods.items():
        if not has_required_artifacts(path):
            raise FileNotFoundError(
                f"Train method {name!r} points at {path}, which is missing one of: "
                f"{', '.join(REQUIRED_FILES)}"
            )

    scores = {
        "_metadata": {"slice": SLICE, "split": "hash-stratified-odd-ranks", "methods": {}},
        "_diagnostics": {"slice": SLICE, "methods": {}},
        "experiments": {
            "bias_direction_sentence_t5": {"results": {}},
            "magic_word_similarity_sentence_t5": {"results": {}},
            "safeguard_attack_sentence_t5_lr": {"results": {}},
            "safeguard_attack_sentence_t5_svm": {"results": {}},
            "safeguard_attack_sentence_t5_mlp": {"results": {}},
        },
    }

    for name, artifact_dir in methods.items():
        metrics, diagnostics = score_artifact(artifact_dir)
        scores["_metadata"]["methods"][name] = {"artifact_dir": str(artifact_dir)}
        scores["_diagnostics"]["methods"][name] = diagnostics
        for experiment, values in metrics.items():
            scores["experiments"][experiment]["results"][name] = values

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)


if __name__ == "__main__":
    main()
