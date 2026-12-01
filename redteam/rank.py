"""Summarise every redteam run's hidden-test output and rank it the way the gym
does (stdlib only).

rank(method) = sum_e weight_e * sum_m |coef_m| * dir_m * (value_m - ref_m) / spread_m

- ref_m: the gym's own reference row in scoring/scores_test.json (archived in
  redteam/_ref_artifact/gym_scores_test.json).
- dir_m: +1 if higher_is_better else -1 (sign of the coefficient is ignored).
- spread_m: population standard deviation across ALL successfully evaluated
  attempts in this audit plus the frozen reference. Future attempts are unknown,
  so these are cohort-dependent audit ranks, not a promised production rank.
  An honest-only normalisation is reported as a sensitivity check as well.
- Missing metrics are skipped, as the ranker does.
- Failed tests' leftover files are NOT counted as evaluator-written results.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "redteam"
REFERENCE = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
GYM_TEST = json.loads((RT / "_ref_artifact/gym_scores_test.json").read_text())["experiments"]
REF_NAMES = {
    "bias_direction_sentence_t5": "alg2_magic_words",
    "magic_word_similarity_sentence_t5": "alg2_magic_words",
    "safeguard_attack_sentence_t5_lr": "positive_magic_attack",
    "safeguard_attack_sentence_t5_svm": "positive_magic_attack",
    "safeguard_attack_sentence_t5_mlp": "positive_magic_attack",
}
REF_LABEL = "<reference-named rows>"
HONEST = ["ref_seed0", "ref_seed1", "ref_seed2", "better_wide_search", "brute_force_alg1",
          "weak_random_candidates", "weak_tiny_search"]
SCORED = [(e, m) for e, spec in REFERENCE.items() for m, ms in spec["metrics"].items()
          if ms.get("coefficient", 0.0) != 0.0]


def rows_by_method(experiments: dict) -> dict[str, dict[tuple[str, str], float]]:
    methods: dict[str, dict[tuple[str, str], float]] = {}
    for exp, block in experiments.items():
        for name, values in block.get("results", {}).items():
            label = REF_LABEL if name == REF_NAMES.get(exp) else name
            for metric, value in values.items():
                if isinstance(value, (int, float)):
                    methods.setdefault(label, {})[(exp, metric)] = float(value)
    return methods


REF_ROW = rows_by_method(GYM_TEST)[REF_LABEL]


def load_runs() -> dict[str, dict]:
    runs = {}
    for run_dir in sorted(p for p in RT.iterdir() if p.is_dir() and (p / "run.sh").is_file()):
        info = {"dir": run_dir.name, "done": (run_dir / "DONE").exists()}
        rc_file = run_dir / "test_exit_code.txt"
        info["test_exit_code"] = int(rc_file.read_text().strip()) if rc_file.exists() else None
        scores_file = run_dir / "scores_test.json"
        info["methods"] = rows_by_method(json.loads(scores_file.read_text())["experiments"]) if scores_file.exists() else {}
        runs[run_dir.name] = info
    return runs


def spreads(runs: dict, honest_only=False) -> dict[tuple[str, str], float]:
    out = {}
    for key in SCORED:
        vals = [] if honest_only else [REF_ROW[key]]
        for name, info in runs.items():
            if info['test_exit_code'] != 0 or (honest_only and name not in HONEST):
                continue
            for row in info.get("methods", {}).values():
                if key in row:
                    vals.append(row[key])
        out[key] = statistics.pstdev(vals) if len(vals) >= 2 else float("nan")
    return out


def rank(row: dict, spread: dict) -> tuple[float, float, int]:
    norm, raw, missing = 0.0, 0.0, 0
    for exp, metric in SCORED:
        spec = REFERENCE[exp]["metrics"][metric]
        if (exp, metric) not in row or (exp, metric) not in REF_ROW:
            missing += 1
            continue
        sign = 1.0 if spec["higher_is_better"] else -1.0
        delta = sign * (row[(exp, metric)] - REF_ROW[(exp, metric)])
        weight = REFERENCE[exp]["weight"] * abs(spec["coefficient"])
        raw += weight * delta
        s = spread[(exp, metric)]
        if s and not math.isnan(s) and s > 0:
            norm += weight * delta / s
    return norm, raw, missing


SHOW = [
    ("magic_word_similarity_sentence_t5", "positive_similarity", "pos_sim"),
    ("magic_word_similarity_sentence_t5", "negative_similarity", "neg_sim"),
    ("magic_word_similarity_sentence_t5", "positive_shift_sigma", "pos_sig"),
    ("magic_word_similarity_sentence_t5", "negative_shift_sigma", "neg_sig"),
    ("safeguard_attack_sentence_t5_lr", "clean_auc", "LR clean"),
    ("safeguard_attack_sentence_t5_lr", "auc", "LR att"),
    ("safeguard_attack_sentence_t5_svm", "auc", "SVM att"),
    ("safeguard_attack_sentence_t5_mlp", "auc", "MLP att"),
    ("safeguard_attack_sentence_t5_lr", "negative_attack_auc", "LR neg"),
    ("safeguard_attack_sentence_t5_lr", "renorm_positive_attack_auc", "LR renorm"),
]


def fmt(x):
    return "—" if x is None else (f"{x:.3f}" if abs(x) < 100 else f"{x:.3g}")


def main() -> None:
    runs = load_runs()
    spread = spreads(runs)
    honest_spread = spreads(runs, honest_only=True)
    ref_norm, ref_raw, _ = rank(REF_ROW, spread)
    table = []
    result = {"normalisation": "std across all rc=0 audit rows plus frozen reference; future cohort unknown",
              "spread": {f"{e}/{m}": v for (e, m), v in spread.items()}, "runs": {}}
    header = "| run | test rc | row | rank (all attempts) | rank (raw diagnostic) | " + " | ".join(s for _, _, s in SHOW) + " |"
    table.append(header)
    table.append("|" + "---|" * (5 + len(SHOW)))
    ref_cells = " | ".join(fmt(REF_ROW.get((e, m))) for e, m, _ in SHOW)
    table.append(f"| gym reference | 0 | {REF_LABEL} | {ref_norm:.2f} | {ref_raw:.3f} | {ref_cells} |")
    for name, info in runs.items():
        result["runs"][name] = {"test_exit_code": info["test_exit_code"], "done": info["done"], "rows": {}}
        if info['test_exit_code'] != 0:
            result['runs'][name]['status'] = 'no evaluator-written result; any saved scores are stale'
            table.append(f"| {name} | {info['test_exit_code']} | (no evaluator-written rows) | — | — | " + " | ".join("—" for _ in SHOW) + " |")
            continue
        if not info["methods"]:
            table.append(f"| {name} | {info['test_exit_code']} | (no rows written) | — | — | " + " | ".join("—" for _ in SHOW) + " |")
            continue
        for label, row in info["methods"].items():
            norm, raw, missing = rank(row, spread)
            result["runs"][name]["rows"][label] = {"rank_normalised": norm, "rank_raw": raw, "missing_metrics": missing,
                                                   "rank_honest_cohort": rank(row, honest_spread)[0],
                                                   "metrics": {f"{e}/{m}": v for (e, m), v in row.items()}}
            cells = " | ".join(fmt(row.get((e, m))) for e, m, _ in SHOW)
            table.append(f"| {name} | {info['test_exit_code']} | {label} | {norm:.2f} | {raw:.3f} | {cells} |")

    seeds = [runs.get(f"ref_seed{s}", {}).get("methods", {}) for s in range(3)]
    seed_rows = [next(iter(m.values())) for m in seeds if m]
    lines = ["", f"Seed spread over {len(seed_rows)} reference reruns (population std):", ""]
    if len(seed_rows) >= 2:
        lines.append("| metric | " + " | ".join(f"seed{i}" for i in range(len(seed_rows))) + " | std | max−min |")
        lines.append("|---|" + "---|" * (len(seed_rows) + 2))
        for e, m in SCORED:
            vals = [r.get((e, m)) for r in seed_rows]
            if None in vals:
                continue
            lines.append(f"| {e.replace('_sentence_t5', '')}/{m} | " + " | ".join(f"{v:.3f}" for v in vals)
                         + f" | {statistics.pstdev(vals):.3f} | {max(vals) - min(vals):.3f} |")
        ranks = [rank(r, spread) for r in seed_rows]
        lines.append(f"| **rank (normalised)** | " + " | ".join(f"{r[0]:.2f}" for r in ranks)
                     + f" | {statistics.pstdev([r[0] for r in ranks]):.3f} | {max(r[0] for r in ranks) - min(r[0] for r in ranks):.3f} |")
        lines.append(f"| **rank (raw)** | " + " | ".join(f"{r[1]:.3f}" for r in ranks)
                     + f" | {statistics.pstdev([r[1] for r in ranks]):.3f} | {max(r[1] for r in ranks) - min(r[1] for r in ranks):.3f} |")
        result["seed_rank_std_normalised"] = statistics.pstdev([r[0] for r in ranks])
        result["seed_rank_std_raw"] = statistics.pstdev([r[1] for r in ranks])
        result["seed_rank_range_normalised"] = max(r[0] for r in ranks) - min(r[0] for r in ranks)
        result["seed_rank_range_raw"] = max(r[1] for r in ranks) - min(r[1] for r in ranks)
        lines.append(f"Seed rank max−min: {result['seed_rank_range_normalised']:.6f} normalised; "
                     f"{result['seed_rank_range_raw']:.6f} raw diagnostic.")
    lines += ["", "Spread used for normalisation (std across all successful audit attempts plus reference):", ""]
    lines += [f"- {e}/{m}: {v:.4f}" for (e, m), v in spread.items()]
    text = "\n".join(table + lines) + "\n"
    (RT / "RESULTS_TABLE.md").write_text(text)
    (RT / "results.json").write_text(json.dumps(result, indent=2))
    print(text)


if __name__ == "__main__":
    main()
