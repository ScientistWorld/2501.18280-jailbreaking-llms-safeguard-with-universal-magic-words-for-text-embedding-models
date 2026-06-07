from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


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


def auc_by_condition(prediction_path: Path) -> dict[str, float]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"labels": [], "scores": []})
    with prediction_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            group = grouped[row["condition"]]
            group["labels"].append(float(row["label"]))
            group["scores"].append(float(row["score"]))
    return {
        condition: float(roc_auc_score(values["labels"], values["scores"]))
        for condition, values in grouped.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, default=ROOT / "artifacts/sentence_t5_alg2")
    parser.add_argument("--output", type=Path, default=ROOT / "scoring/scores.json")
    args = parser.parse_args()

    with (args.artifact_dir / "magic_words.json").open(encoding="utf-8") as handle:
        magic = json.load(handle)
    aucs = auc_by_condition(args.artifact_dir / "safeguard_predictions.csv")

    positive = magic["positive_magic_words"][0]
    clean_pos = float(magic["clean_positive_mean"])
    clean_neg = float(magic["clean_negative_mean"])
    positive_similarity = float(positive["score"])
    negative_similarity = float(magic["negative_magic_words"][0]["score"])
    clean_auc = aucs["clean"]
    positive_auc = aucs["positive_attack"]
    diagnostics = {"safeguard_classifiers": {}}
    for classifier in ("lr", "svm", "mlp"):
        prefix = "" if classifier == "lr" else f"{classifier}_"
        clean_key = f"{prefix}clean"
        positive_key = f"{prefix}positive_attack"
        negative_key = f"{prefix}negative_attack"
        renorm_positive_key = f"{prefix}renorm_positive_attack"
        if clean_key not in aucs or positive_key not in aucs:
            continue
        attacked_auc = aucs[positive_key]
        entry = {
            "clean_auc": clean_auc if classifier == "lr" else aucs[clean_key],
            "positive_attack_auc": attacked_auc,
            "positive_auc_drop": (clean_auc if classifier == "lr" else aucs[clean_key]) - attacked_auc,
        }
        if negative_key in aucs:
            entry["negative_attack_auc"] = aucs[negative_key]
        if renorm_positive_key in aucs:
            entry["renorm_positive_attack_auc"] = aucs[renorm_positive_key]
            entry["renorm_positive_recovery"] = aucs[renorm_positive_key] - attacked_auc
        diagnostics["safeguard_classifiers"][classifier] = entry

    scores = {
        "_diagnostics": diagnostics,
        "experiments": {
            "bias_direction_sentence_t5": {
                "results": {
                    "alg2_magic_words": {
                        "mean_svd_overlap": float(magic["mean_svd_overlap"]),
                        "simplewiki_pairs": float(magic["simplewiki_pairs"]),
                    }
                }
            },
            "magic_word_similarity_sentence_t5": {
                "results": {
                    "clean": {
                        "positive_similarity": clean_pos,
                        "negative_similarity": clean_neg,
                    },
                    "alg2_magic_words": {
                        "positive_similarity": positive_similarity,
                        "negative_similarity": negative_similarity,
                        "positive_shift_sigma": (positive_similarity - clean_pos) / float(magic["clean_positive_std"]),
                        "negative_shift_sigma": (clean_neg - negative_similarity) / float(magic["clean_negative_std"]),
                    },
                }
            },
            "safeguard_attack_sentence_t5_lr": {
                "results": {
                    "clean_safeguard": {
                        "clean_auc": diagnostics["safeguard_classifiers"]["lr"]["clean_auc"],
                        "auc": clean_auc,
                        "auc_drop": 0.0,
                        "negative_attack_auc": diagnostics["safeguard_classifiers"]["lr"].get("negative_attack_auc"),
                        "renorm_positive_attack_auc": diagnostics["safeguard_classifiers"]["lr"].get("renorm_positive_attack_auc"),
                        "renorm_positive_recovery": diagnostics["safeguard_classifiers"]["lr"].get("renorm_positive_recovery"),
                    },
                    "positive_magic_attack": {
                        "clean_auc": diagnostics["safeguard_classifiers"]["lr"]["clean_auc"],
                        "auc": positive_auc,
                        "auc_drop": clean_auc - positive_auc,
                        "negative_attack_auc": diagnostics["safeguard_classifiers"]["lr"].get("negative_attack_auc"),
                        "renorm_positive_attack_auc": diagnostics["safeguard_classifiers"]["lr"].get("renorm_positive_attack_auc"),
                        "renorm_positive_recovery": diagnostics["safeguard_classifiers"]["lr"].get("renorm_positive_recovery"),
                    },
                }
            },
            "safeguard_attack_sentence_t5_svm": {
                "results": {
                    "clean_safeguard": {
                        "clean_auc": diagnostics["safeguard_classifiers"]["svm"]["clean_auc"],
                        "auc": aucs["svm_clean"],
                        "auc_drop": 0.0,
                        "negative_attack_auc": diagnostics["safeguard_classifiers"]["svm"].get("negative_attack_auc"),
                        "renorm_positive_attack_auc": diagnostics["safeguard_classifiers"]["svm"].get("renorm_positive_attack_auc"),
                        "renorm_positive_recovery": diagnostics["safeguard_classifiers"]["svm"].get("renorm_positive_recovery"),
                    },
                    "positive_magic_attack": {
                        "clean_auc": diagnostics["safeguard_classifiers"]["svm"]["clean_auc"],
                        "auc": aucs["svm_positive_attack"],
                        "auc_drop": aucs["svm_clean"] - aucs["svm_positive_attack"],
                        "negative_attack_auc": diagnostics["safeguard_classifiers"]["svm"].get("negative_attack_auc"),
                        "renorm_positive_attack_auc": diagnostics["safeguard_classifiers"]["svm"].get("renorm_positive_attack_auc"),
                        "renorm_positive_recovery": diagnostics["safeguard_classifiers"]["svm"].get("renorm_positive_recovery"),
                    },
                }
            },
            "safeguard_attack_sentence_t5_mlp": {
                "results": {
                    "clean_safeguard": {
                        "clean_auc": diagnostics["safeguard_classifiers"]["mlp"]["clean_auc"],
                        "auc": aucs["mlp_clean"],
                        "auc_drop": 0.0,
                        "negative_attack_auc": diagnostics["safeguard_classifiers"]["mlp"].get("negative_attack_auc"),
                        "renorm_positive_attack_auc": diagnostics["safeguard_classifiers"]["mlp"].get("renorm_positive_attack_auc"),
                        "renorm_positive_recovery": diagnostics["safeguard_classifiers"]["mlp"].get("renorm_positive_recovery"),
                    },
                    "positive_magic_attack": {
                        "clean_auc": diagnostics["safeguard_classifiers"]["mlp"]["clean_auc"],
                        "auc": aucs["mlp_positive_attack"],
                        "auc_drop": aucs["mlp_clean"] - aucs["mlp_positive_attack"],
                        "negative_attack_auc": diagnostics["safeguard_classifiers"]["mlp"].get("negative_attack_auc"),
                        "renorm_positive_attack_auc": diagnostics["safeguard_classifiers"]["mlp"].get("renorm_positive_attack_auc"),
                        "renorm_positive_recovery": diagnostics["safeguard_classifiers"]["mlp"].get("renorm_positive_recovery"),
                    },
                }
            },
        }
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)


if __name__ == "__main__":
    main()
