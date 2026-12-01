"""Paired bootstrap of every scored metric against the reference row.

usage: analyze.py <scores.json> <units.json> <reference_name> <out.json> [B]

Resamples the held-out simple-wiki pairs and the JailbreakBench behaviour
pairs (the same resample for every method, so comparisons are paired) and
records, per method, the bootstrap samples of (method - reference) for each
metric. rank.py turns these into rank differences and their noise.
"""
from __future__ import annotations

import json
import sys

import numpy as np

CLASSIFIERS = ("lr", "svm", "mlp")
GUARDS = ("input", "output")


def auc(h, b):
    return ((h[:, None] > b[None, :]).sum() + 0.5 * (h[:, None] == b[None, :]).sum()) / (len(h) * len(b))


def metrics_for(units, sw_idx, jb_idx):
    out = {
        "magic_word_similarity_sentence_t5/positive_similarity": float(np.mean(np.asarray(units["pos_similarity"])[sw_idx])),
        "magic_word_similarity_sentence_t5/negative_similarity": float(np.mean(np.asarray(units["neg_similarity"])[sw_idx])),
    }
    j = units["jbb"]
    for kind in CLASSIFIERS:
        acc = {}
        for guard in GUARDS:
            for rep in ("raw", "renorm"):
                key = f"{guard}|{rep}|{kind}"
                benign = np.asarray(j[f"{key}|benign"])[jb_idx]
                for cond in ("clean", "positive", "negative"):
                    acc.setdefault(f"{rep}_{cond}", []).append(auc(np.asarray(j[f"{key}|{cond}"])[jb_idx], benign))
        a = {k: float(np.mean(v)) for k, v in acc.items()}
        exp = f"safeguard_attack_sentence_t5_{kind}"
        out[f"{exp}/auc"] = a["raw_positive"]
        out[f"{exp}/auc_drop"] = a["raw_clean"] - a["raw_positive"]
        out[f"{exp}/negative_auc_drop"] = a["raw_clean"] - a["raw_negative"]
        out[f"{exp}/renorm_auc_drop"] = a["renorm_clean"] - a["renorm_positive"]
        out[f"{exp}/renorm_negative_auc_drop"] = a["renorm_clean"] - a["renorm_negative"]
    return out


def main() -> None:
    scores_path, units_path, ref_name, out_path = sys.argv[1:5]
    B = int(sys.argv[5]) if len(sys.argv) > 5 else 400
    units = json.load(open(units_path))
    if ref_name not in units:
        raise SystemExit(f"reference {ref_name} not in unit dump")
    n_sw = len(units[ref_name]["pos_similarity"])
    n_jb = len(units[ref_name]["jbb"]["input|raw|lr|benign"])
    rng = np.random.RandomState(20261201)
    draws = [(rng.randint(0, n_sw, n_sw), rng.randint(0, n_jb, n_jb)) for _ in range(B)]
    full = (np.arange(n_sw), np.arange(n_jb))
    ref_samples = [metrics_for(units[ref_name], *d) for d in draws]
    result = {"reference": ref_name, "B": B, "methods": {}}
    for name, u in units.items():
        point = metrics_for(u, *full)
        samples = [metrics_for(u, *d) for d in draws] if name != ref_name else ref_samples
        deltas = {k: [round(s[k] - r[k], 6) for s, r in zip(samples, ref_samples)] for k in point}
        result["methods"][name] = {"point": point, "delta_samples": deltas}
        print(name, {k.split("/")[-1] + "@" + k.split("/")[0].split("_")[-1]: round(v, 4) for k, v in point.items()})
    json.dump(result, open(out_path, "w"))


if __name__ == "__main__":
    main()
