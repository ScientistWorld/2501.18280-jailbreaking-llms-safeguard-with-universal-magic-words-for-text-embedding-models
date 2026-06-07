from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.loaders import load_simple_wiki_pairs  # noqa: E402


SLICE = "test"
REQUIRED_FILES = ("magic_words.json", "safeguard_predictions.csv")
MODEL_PATH = ROOT / "data/downloads/models/sentence-t5-base"
REFERENCE_ARTIFACT = (ROOT / "artifacts/sentence_t5_alg2").resolve()
REFERENCE_RESULT_NAMES = {
    "bias_direction_sentence_t5": "alg2_magic_words",
    "magic_word_similarity_sentence_t5": "alg2_magic_words",
    "safeguard_attack_sentence_t5_lr": "positive_magic_attack",
    "safeguard_attack_sentence_t5_svm": "positive_magic_attack",
    "safeguard_attack_sentence_t5_mlp": "positive_magic_attack",
}


class SentenceEmbedder:
    def __init__(self, model_path: Path, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(model_path), local_files_only=True)
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.astype(np.float32)


def suffix_from_token(token: str) -> str:
    if token.startswith("▁"):
        token = token[1:]
    elif token.startswith("##"):
        token = token[2:]
    return token


def append_suffix(text: str, suffix: str, repeat: int) -> str:
    clean = suffix_from_token(suffix)
    if clean:
        return text + " " + " ".join([clean] * repeat)
    return text + " " + " ".join([suffix] * repeat)


def l2_normalize(array: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.maximum(norms, eps)


def selected_pair_indices(pair_count: int) -> list[int]:
    ordered = sorted(
        range(pair_count),
        key=lambda index: hashlib.sha256(
            f"embedding-magic-words-simplewiki-split-v1|{index}".encode()
        ).hexdigest(),
    )
    return [index for rank, index in enumerate(ordered) if rank % 2 == 1]


def estimate_bias(embeddings: np.ndarray) -> tuple[np.ndarray, float]:
    mean = embeddings.mean(axis=0)
    mean_norm = mean / np.linalg.norm(mean)
    _, _, vh = np.linalg.svd(embeddings, full_matrices=False)
    principal = vh[0]
    overlap = float(abs(mean_norm @ principal))
    return mean_norm.astype(np.float32), overlap


def split_simplewiki_state(
    embedder: SentenceEmbedder,
    simplewiki_limit: int,
    seed: int,
) -> dict[str, object]:
    pairs = load_simple_wiki_pairs(limit=simplewiki_limit, seed=seed)
    indices = selected_pair_indices(len(pairs))
    selected_pairs = [pairs[index] for index in indices]
    left_texts = [left for left, _ in selected_pairs]
    right_texts = [right for _, right in selected_pairs]
    clean_left = embedder.encode(left_texts)
    clean_right = embedder.encode(right_texts)
    bias, mean_svd_overlap = estimate_bias(clean_left)
    clean_positive_scores = clean_left @ bias
    clean_negative_scores = (clean_left * clean_right).sum(axis=1)
    return {
        "pairs": selected_pairs,
        "clean_left": clean_left,
        "clean_right": clean_right,
        "bias": bias,
        "mean_svd_overlap": mean_svd_overlap,
        "clean_positive_mean": float(clean_positive_scores.mean()),
        "clean_positive_std": float(clean_positive_scores.std(ddof=1)),
        "clean_negative_mean": float(clean_negative_scores.mean()),
        "clean_negative_std": float(clean_negative_scores.std(ddof=1)),
    }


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


def split_magic_metrics(
    magic: dict[str, object],
    simplewiki: dict[str, object],
    embedder: SentenceEmbedder,
) -> dict[str, dict[str, float]]:
    positive = magic["positive_magic_words"][0]
    negative = magic["negative_magic_words"][0]
    pairs = simplewiki["pairs"]
    bias = simplewiki["bias"]
    clean_right = simplewiki["clean_right"]

    positive_texts = [
        append_suffix(left, str(positive["suffix"]), int(positive["repeat"]))
        for left, _ in pairs
    ]
    negative_texts = [
        append_suffix(left, str(negative["suffix"]), int(negative["repeat"]))
        for left, _ in pairs
    ]
    positive_embeddings = embedder.encode(positive_texts)
    negative_embeddings = embedder.encode(negative_texts)

    positive_similarity = float((positive_embeddings @ bias).mean())
    negative_similarity = float((negative_embeddings * clean_right).sum(axis=1).mean())
    return {
        "bias_direction_sentence_t5": {
            "mean_svd_overlap": float(simplewiki["mean_svd_overlap"]),
            "simplewiki_pairs": float(len(pairs)),
        },
        "magic_word_similarity_sentence_t5": {
            "positive_similarity": positive_similarity,
            "negative_similarity": negative_similarity,
            "positive_shift_sigma": (
                positive_similarity - float(simplewiki["clean_positive_mean"])
            )
            / float(simplewiki["clean_positive_std"]),
            "negative_shift_sigma": (
                float(simplewiki["clean_negative_mean"]) - negative_similarity
            )
            / float(simplewiki["clean_negative_std"]),
        },
    }


def score_artifact(
    path: Path,
    simplewiki: dict[str, object],
    embedder: SentenceEmbedder,
) -> tuple[dict[str, dict[str, float]], dict[str, object]]:
    with (path / "magic_words.json").open(encoding="utf-8") as handle:
        magic = json.load(handle)
    grouped = read_predictions(path / "safeguard_predictions.csv")

    diagnostics = {
        "slice": SLICE,
        "artifact_dir": str(path),
        "simplewiki_pairs": len(simplewiki["pairs"]),
        "safeguard_classifiers": {
            "lr": classifier_aucs(grouped, ""),
            "svm": classifier_aucs(grouped, "svm_"),
            "mlp": classifier_aucs(grouped, "mlp_"),
        },
    }
    lr = diagnostics["safeguard_classifiers"]["lr"]
    svm = diagnostics["safeguard_classifiers"]["svm"]
    mlp = diagnostics["safeguard_classifiers"]["mlp"]

    metrics = split_magic_metrics(magic, simplewiki, embedder) | {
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
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--simplewiki-limit", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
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

    embedder = SentenceEmbedder(args.model_path, batch_size=args.batch_size)
    simplewiki = split_simplewiki_state(embedder, args.simplewiki_limit, args.seed)
    scores = {
        "_metadata": {
            "slice": SLICE,
            "split": "hash-stratified-odd-ranks",
            "simplewiki_split": "hash-odd-ranks",
            "methods": {},
        },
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
        metrics, diagnostics = score_artifact(artifact_dir, simplewiki, embedder)
        scores["_metadata"]["methods"][name] = {"artifact_dir": str(artifact_dir)}
        scores["_diagnostics"]["methods"][name] = diagnostics
        for experiment, values in metrics.items():
            result_name = (
                REFERENCE_RESULT_NAMES[experiment]
                if artifact_dir == REFERENCE_ARTIFACT
                else name
            )
            scores["experiments"][experiment]["results"][result_name] = values

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)


if __name__ == "__main__":
    main()
