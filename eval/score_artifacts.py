from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]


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
    multi_classifier_results = {
        "clean_safeguard_lr": {
            "auc": clean_auc,
            "auc_drop": 0.0,
        },
        "positive_magic_attack_lr": {
            "auc": positive_auc,
            "auc_drop": clean_auc - positive_auc,
        },
    }
    for classifier in ["svm", "mlp"]:
        clean_key = f"{classifier}_clean"
        attack_key = f"{classifier}_positive_attack"
        if clean_key in aucs and attack_key in aucs:
            classifier_clean_auc = aucs[clean_key]
            classifier_attack_auc = aucs[attack_key]
            multi_classifier_results[f"clean_safeguard_{classifier}"] = {
                "auc": classifier_clean_auc,
                "auc_drop": 0.0,
            }
            multi_classifier_results[f"positive_magic_attack_{classifier}"] = {
                "auc": classifier_attack_auc,
                "auc_drop": classifier_clean_auc - classifier_attack_auc,
            }

    defense_results = {}
    for classifier, prefix in [("lr", ""), ("svm", "svm_"), ("mlp", "mlp_")]:
        clean_key = f"{prefix}clean" if prefix else "clean"
        attack_key = f"{prefix}positive_attack" if prefix else "positive_attack"
        renorm_clean_key = f"{prefix}renorm_clean" if prefix else "renorm_clean"
        renorm_attack_key = f"{prefix}renorm_positive_attack" if prefix else "renorm_positive_attack"
        if all(key in aucs for key in [clean_key, attack_key, renorm_clean_key, renorm_attack_key]):
            attack_auc = aucs[attack_key]
            defense_results[f"renorm_defense_{classifier}"] = {
                "clean_auc": aucs[clean_key],
                "attack_auc": attack_auc,
                "renorm_clean_auc": aucs[renorm_clean_key],
                "renorm_attack_auc": aucs[renorm_attack_key],
                "auc_recovery": aucs[renorm_attack_key] - attack_auc,
            }

    scores = {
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
                        "auc": clean_auc,
                        "auc_drop": 0.0,
                    },
                    "positive_magic_attack": {
                        "auc": positive_auc,
                        "auc_drop": clean_auc - positive_auc,
                    },
                }
            },
            "safeguard_attack_sentence_t5_classifiers": {
                "results": multi_classifier_results,
            },
            "renormalization_defense_sentence_t5_classifiers": {
                "results": defense_results,
            },
        }
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)


if __name__ == "__main__":
    main()
