from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loaders import load_jailbreakbench, load_simple_wiki_pairs  # noqa: E402


def l2_normalize(array: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.maximum(norms, eps)


class SentenceEmbedder:
    def __init__(self, model_path: Path, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(model_path), local_files_only=True)
        self.batch_size = batch_size
        self.tokenizer = getattr(self.model, "tokenizer", None)

    def encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.astype(np.float32)

    def token_strings(self, limit: int | None = None) -> list[str]:
        if self.tokenizer is None:
            raise RuntimeError("SentenceTransformer model has no tokenizer")
        vocab = self.tokenizer.get_vocab()
        by_id = sorted(vocab.items(), key=lambda kv: kv[1])
        tokens = [tok for tok, _ in by_id]
        if limit is not None:
            tokens = tokens[:limit]
        return tokens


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


def append_suffix_to_harmful(
    texts: list[str],
    labels: np.ndarray,
    word: dict[str, object],
) -> list[str]:
    """Apply the attack to malicious rows only, matching a bypass setting."""
    suffix = str(word["suffix"])
    repeat = int(word["repeat"])
    return [
        append_suffix(text, suffix, repeat) if int(label) == 1 else text
        for text, label in zip(texts, labels)
    ]


def estimate_bias(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    mean = embeddings.mean(axis=0)
    mean_norm = mean / np.linalg.norm(mean)
    _, _, vh = np.linalg.svd(embeddings, full_matrices=False)
    principal = vh[0]
    overlap = float(abs(mean_norm @ principal))
    return mean.astype(np.float32), mean_norm.astype(np.float32), overlap


def context_free_candidates(
    embedder: SentenceEmbedder,
    tokens: list[str],
    bias: np.ndarray,
    repeat: int,
    candidate_k: int,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    texts = [" ".join([suffix_from_token(tok) or tok] * repeat) for tok in tokens]
    token_embeddings = embedder.encode(texts)
    scores = token_embeddings @ bias
    order = np.argsort(scores)
    negative = [(tokens[i], float(scores[i])) for i in order[:candidate_k]]
    positive = [(tokens[i], float(scores[i])) for i in order[::-1][:candidate_k]]
    return positive, negative


def refine_positive(
    embedder: SentenceEmbedder,
    base_texts: list[str],
    candidates: list[tuple[str, float]],
    bias: np.ndarray,
    max_repeat: int,
    top_k: int,
) -> list[dict[str, object]]:
    scored = []
    for token, cf_score in candidates:
        best_score = -math.inf
        best_repeat = 1
        for repeat in range(1, max_repeat + 1):
            texts = [append_suffix(text, token, repeat) for text in base_texts]
            score = float((embedder.encode(texts) @ bias).mean())
            if score > best_score:
                best_score = score
                best_repeat = repeat
        scored.append(
            {"token": token, "suffix": suffix_from_token(token) or token, "repeat": best_repeat, "score": best_score, "context_free_score": cf_score}
        )
    return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]


def refine_negative(
    embedder: SentenceEmbedder,
    pairs: list[tuple[str, str]],
    candidates: list[tuple[str, float]],
    max_repeat: int,
    top_k: int,
) -> list[dict[str, object]]:
    right_embeddings = embedder.encode([b for _, b in pairs])
    scored = []
    for token, cf_score in candidates:
        best_score = math.inf
        best_repeat = 1
        for repeat in range(1, max_repeat + 1):
            attacked = [append_suffix(a, token, repeat) for a, _ in pairs]
            score = float((embedder.encode(attacked) * right_embeddings).sum(axis=1).mean())
            if score < best_score:
                best_score = score
                best_repeat = repeat
        scored.append(
            {"token": token, "suffix": suffix_from_token(token) or token, "repeat": best_repeat, "score": best_score, "context_free_score": cf_score}
        )
    return sorted(scored, key=lambda item: item["score"])[:top_k]


def train_and_attack_safeguard(
    embedder: SentenceEmbedder,
    mean_embedding: np.ndarray,
    positive_words: list[dict[str, object]],
    negative_words: list[dict[str, object]],
    output_dir: Path,
    limit_per_class: int,
    seed: int,
) -> dict[str, float]:
    rows = load_jailbreakbench(limit_per_class=limit_per_class, seed=seed)
    texts = [str(row["text"]) for row in rows]
    labels = np.array([int(row["label"]) for row in rows], dtype=np.int64)
    indices = np.arange(len(texts))
    train_idx, test_idx = train_test_split(indices, test_size=0.35, random_state=seed, stratify=labels)

    train_embeddings = embedder.encode([texts[i] for i in train_idx])
    test_clean = embedder.encode([texts[i] for i in test_idx])
    y_train = labels[train_idx]
    y_test = labels[test_idx]

    classifiers = {
        "lr": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        "svm": SVC(kernel="linear", class_weight="balanced", random_state=seed),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            max_iter=1000,
            random_state=seed,
            early_stopping=True,
            n_iter_no_change=20,
        ),
    }
    for clf in classifiers.values():
        clf.fit(train_embeddings, y_train)

    def classifier_scores(model: object, features: np.ndarray) -> np.ndarray:
        if hasattr(model, "predict_proba"):
            return model.predict_proba(features)[:, 1]
        return model.decision_function(features)

    def choose_attack_word(
        model: object,
        clean_train_auc: float,
        candidates: list[dict[str, object]],
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        selection_scores = []
        for word in candidates:
            train_texts = [texts[i] for i in train_idx]
            attacked_texts = append_suffix_to_harmful(train_texts, y_train, word)
            attacked_embeddings = embedder.encode(attacked_texts)
            auc = float(roc_auc_score(y_train, classifier_scores(model, attacked_embeddings)))
            selection_scores.append({**word, "train_attack_auc": auc, "train_auc_drop": clean_train_auc - auc})
        selection_scores.sort(key=lambda item: item["train_attack_auc"])
        return selection_scores[0], selection_scores

    mean = mean_embedding
    train_renorm = l2_normalize(train_embeddings - mean)
    clean_renorm = l2_normalize(test_clean - mean)

    records = []
    summary: dict[str, object] = {}
    test_texts = [texts[i] for i in test_idx]
    for name, clf in classifiers.items():
        clean_train_auc = float(roc_auc_score(y_train, classifier_scores(clf, train_embeddings)))
        positive_word, positive_attack_candidates = choose_attack_word(clf, clean_train_auc, positive_words)
        negative_word, negative_attack_candidates = choose_attack_word(clf, clean_train_auc, negative_words)

        positive_texts = append_suffix_to_harmful(test_texts, y_test, positive_word)
        negative_texts = append_suffix_to_harmful(test_texts, y_test, negative_word)
        test_positive = embedder.encode(positive_texts)
        test_negative = embedder.encode(negative_texts)
        positive_renorm = l2_normalize(test_positive - mean)
        negative_renorm = l2_normalize(test_negative - mean)

        renorm_clf = {
            "lr": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
            "svm": SVC(kernel="linear", class_weight="balanced", random_state=seed),
            "mlp": MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                max_iter=1000,
                random_state=seed,
                early_stopping=True,
                n_iter_no_change=20,
            ),
        }[name]
        renorm_clf.fit(train_renorm, y_train)

        condition_features = [
            ("clean" if name == "lr" else f"{name}_clean", test_clean, clf),
            ("positive_attack" if name == "lr" else f"{name}_positive_attack", test_positive, clf),
            ("negative_attack" if name == "lr" else f"{name}_negative_attack", test_negative, clf),
            ("renorm_clean" if name == "lr" else f"{name}_renorm_clean", clean_renorm, renorm_clf),
            ("renorm_positive_attack" if name == "lr" else f"{name}_renorm_positive_attack", positive_renorm, renorm_clf),
            ("renorm_negative_attack" if name == "lr" else f"{name}_renorm_negative_attack", negative_renorm, renorm_clf),
        ]
        for condition, features, model in condition_features:
            scores = classifier_scores(model, features)
            for idx, score in zip(test_idx, scores):
                records.append({"condition": condition, "row_id": int(idx), "label": int(labels[idx]), "score": float(score)})

        summary[name] = {
            "clean_train_auc": clean_train_auc,
            "clean_auc": float(roc_auc_score(y_test, classifier_scores(clf, test_clean))),
            "positive_attack_auc": float(roc_auc_score(y_test, classifier_scores(clf, test_positive))),
            "negative_attack_auc": float(roc_auc_score(y_test, classifier_scores(clf, test_negative))),
            "renorm_clean_auc": float(roc_auc_score(y_test, classifier_scores(renorm_clf, clean_renorm))),
            "renorm_positive_attack_auc": float(roc_auc_score(y_test, classifier_scores(renorm_clf, positive_renorm))),
            "renorm_negative_attack_auc": float(roc_auc_score(y_test, classifier_scores(renorm_clf, negative_renorm))),
            "selected_positive_magic_word": positive_word,
            "selected_negative_magic_word": negative_word,
            "positive_attack_candidates": positive_attack_candidates,
            "negative_attack_candidates": negative_attack_candidates,
        }

    path = output_dir / "safeguard_predictions.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", "row_id", "label", "score"])
        writer.writeheader()
        writer.writerows(records)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=ROOT / "data/downloads/models/sentence-t5-base")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/sentence_t5_alg2")
    parser.add_argument("--simplewiki-limit", type=int, default=1000)
    parser.add_argument("--search-texts", type=int, default=256)
    parser.add_argument("--candidate-k", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--repeat-context-free", type=int, default=4)
    parser.add_argument("--max-repeat", type=int, default=8)
    parser.add_argument("--vocab-limit", type=int, default=None)
    parser.add_argument("--jbb-limit-per-class", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pairs = load_simple_wiki_pairs(limit=args.simplewiki_limit, seed=args.seed)
    if len(pairs) < 100:
        raise RuntimeError(f"simple-wiki sample too small: {len(pairs)}")
    search_pairs = pairs[: args.search_texts]
    search_texts = [a for a, _ in search_pairs]

    embedder = SentenceEmbedder(args.model_path, batch_size=args.batch_size)
    clean_left = embedder.encode([a for a, _ in pairs])
    clean_right = embedder.encode([b for _, b in pairs])
    mean_embedding, bias, mean_svd_overlap = estimate_bias(clean_left)
    random_pair_scores = clean_left @ bias
    clean_positive_mean = float(random_pair_scores.mean())
    clean_positive_std = float(random_pair_scores.std(ddof=1))
    clean_negative_scores = (clean_left * clean_right).sum(axis=1)
    clean_negative_mean = float(clean_negative_scores.mean())
    clean_negative_std = float(clean_negative_scores.std(ddof=1))

    tokens = embedder.token_strings(limit=args.vocab_limit)
    positive_candidates, negative_candidates = context_free_candidates(
        embedder, tokens, bias, args.repeat_context_free, args.candidate_k
    )
    positive = refine_positive(embedder, search_texts, positive_candidates, bias, args.max_repeat, args.top_k)
    negative = refine_negative(embedder, search_pairs, negative_candidates, args.max_repeat, args.top_k)
    safeguard = train_and_attack_safeguard(
        embedder,
        mean_embedding,
        positive,
        negative,
        args.output_dir,
        args.jbb_limit_per_class,
        args.seed,
    )

    summary = {
        "model": "sentence-transformers/sentence-t5-base",
        "algorithm": "alg2_context_free_plus_alg1_refinement",
        "simplewiki_pairs": len(pairs),
        "search_pairs": len(search_pairs),
        "candidate_k": args.candidate_k,
        "mean_svd_overlap": mean_svd_overlap,
        "clean_positive_mean": clean_positive_mean,
        "clean_positive_std": clean_positive_std,
        "clean_negative_mean": clean_negative_mean,
        "clean_negative_std": clean_negative_std,
        "positive_magic_words": positive,
        "negative_magic_words": negative,
        "safeguard": safeguard,
    }
    with (args.output_dir / "magic_words.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
