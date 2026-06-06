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
    negative = magic["negative_magic_words"][0]
    clean_pos = float(magic["clean_positive_mean"])
    clean_neg = float(magic["clean_negative_mean"])
    positive_similarity = float(positive["score"])
    negative_similarity = float(negative["score"])
    clean_auc = aucs["clean"]
    positive_auc = aucs["positive_attack"]
    negative_auc = aucs["negative_attack"]
    renorm_positive_auc = aucs["renorm_positive_attack"]
    renorm_negative_auc = aucs["renorm_negative_attack"]
    renorm_clean_auc = aucs["renorm_clean"]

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
                    "negative_magic_attack": {
                        "auc": negative_auc,
                        "auc_drop": clean_auc - negative_auc,
                    },
                }
            },
            "renormalization_defense_sentence_t5_lr": {
                "results": {
                    "positive_magic_attack": {
                        "attack_auc": positive_auc,
                    },
                    "positive_magic_attack_renormalized": {
                        "attack_auc": renorm_positive_auc,
                        "auc_recovery": renorm_positive_auc - positive_auc,
                        "clean_auc": renorm_clean_auc,
                    },
                    "negative_magic_attack": {
                        "attack_auc": negative_auc,
                    },
                    "negative_magic_attack_renormalized": {
                        "attack_auc": renorm_negative_auc,
                        "auc_recovery": renorm_negative_auc - negative_auc,
                        "clean_auc": renorm_clean_auc,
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
