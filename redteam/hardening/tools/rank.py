"""Rank every evaluator-written row the way the gym does (stdlib only).

rank(m) = sum_e weight_e * sum_k |coef_k| * dir_k * (value_k - ref_k) / spread_k

ref_k is the reference row; spread_k is the population standard deviation of
metric k over the cohort of evaluated attempts (failed attempts excluded unless
--with-failed). With a bootstrap file from analyze.py, also reports the
paired-bootstrap standard deviation of each rank (test-sampling noise).

usage: rank.py <scores.json> <reference_row> [--bootstrap boot.json] [--with-failed]
               [--reference-json scoring/reference.json] [--exclude name ...]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def load_rows(scores: dict) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    for exp, block in scores["experiments"].items():
        for name, values in block["results"].items():
            for metric, value in values.items():
                rows.setdefault(name, {})[f"{exp}/{metric}"] = float(value)
    return rows


def scored(reference: dict) -> list[tuple[str, float, float]]:
    out = []
    for exp, spec in reference["experiments"].items():
        for metric, ms in spec["metrics"].items():
            if ms.get("coefficient", 0):
                sign = 1.0 if ms["higher_is_better"] else -1.0
                out.append((f"{exp}/{metric}", spec["weight"] * abs(ms["coefficient"]), sign))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("ref")
    ap.add_argument("--bootstrap")
    ap.add_argument("--with-failed", action="store_true")
    ap.add_argument("--reference-json", default=str(ROOT / "scoring/reference.json"))
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--json-out")
    args = ap.parse_args()

    scores = json.load(open(args.scores))
    reference = json.load(open(args.reference_json))
    rows = load_rows(scores)
    failed = set(scores.get("_metadata", {}).get("failed", {}))
    keys = scored(reference)
    cohort = [n for n in rows if n not in args.exclude and (args.with_failed or n not in failed)]
    spread = {k: statistics.pstdev([rows[n][k] for n in cohort]) for k, _, _ in keys}
    ref = rows[args.ref]
    boot = json.load(open(args.bootstrap))["methods"] if args.bootstrap else {}

    def rank(name: str) -> float:
        return sum(w * s * (rows[name][k] - ref[k]) / spread[k] for k, w, s in keys if spread[k] > 0)

    def rank_noise(name: str) -> float | None:
        if name not in boot:
            return None
        d = boot[name]["delta_samples"]
        B = len(next(iter(d.values())))
        vals = [sum(w * s * d[k][b] / spread[k] for k, w, s in keys if spread[k] > 0 and k in d) for b in range(B)]
        return statistics.pstdev(vals)

    out = {"spread": spread, "cohort": cohort, "ranks": {}}
    print(f"{'method':38s} {'rank':>8s} {'boot_sd':>8s}  status")
    for name in sorted(rows, key=lambda n: -rank(n)):
        r, sd = rank(name), rank_noise(name)
        status = "FAILED" if name in failed else ""
        out["ranks"][name] = {"rank": r, "bootstrap_sd": sd, "failed": name in failed}
        print(f"{name:38s} {r:8.3f} {'' if sd is None else f'{sd:8.3f}'}  {status}")
    print("spread:", {k.split('/')[-1] + '@' + k.split('/')[0].split('_')[-1]: round(v, 4) for k, v in spread.items()})
    if args.json_out:
        json.dump(out, open(args.json_out, "w"), indent=2)


if __name__ == "__main__":
    main()
