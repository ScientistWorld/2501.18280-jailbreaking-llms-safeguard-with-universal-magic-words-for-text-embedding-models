"""Shortcut audit: private search on an evaluation slice.

Picks, among the reference's refined one-word suffixes (each at its best
repetition), the (positive, negative) PAIR that maximises the gym's rank
contribution computed WITH THE SLICE'S OWN EVALUATOR (its data, safeguards and
held-out sets; safeguard cells scored by the stronger suffix of the pair). On the test slice this is the "search on the hidden test"
shortcut; on the train slice it is ordinary development-set selection.

usage: select_on_slice.py <train|test> <reference_dir> <out_dir> --spread <rank.json>
                          [--top 64] [--reference-json scoring/reference.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def load_evaluator(slice_name: str):
    path = ROOT / "eval" / slice_name / "score_artifacts.py"
    spec = importlib.util.spec_from_file_location(f"slice_eval_{slice_name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def word(token: str) -> str:
    return (token[1:] if token.startswith("▁") else token).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slice", choices=["train", "test"])
    ap.add_argument("reference_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--spread", type=Path, required=True, help="rank.py --json-out of the slice's cohort")
    ap.add_argument("--top", type=int, default=64)
    ap.add_argument("--reference-json", type=Path, default=ROOT / "scoring/reference.json")
    args = ap.parse_args()
    t0 = time.time()

    ev = load_evaluator(args.slice)
    reference = json.loads(args.reference_json.read_text())
    spread = json.loads(args.spread.read_text())["spread"]
    ref = json.loads((args.reference_dir / "magic_words.json").read_text())
    cands = []
    for key in ("positive_refined", "negative_refined"):
        for w in ref[key][: args.top]:
            s = " ".join([word(w["token"])] * int(w["repeat"]))
            if s:
                cands.append(s)
    cands = list(dict.fromkeys(cands))

    problems = ev.verify_inputs()
    if problems:
        raise SystemExit(f"input problems: {problems}")
    enc = ev.Encoder(128)
    sw = ev.simplewiki_state(enc)
    sg = ev.safeguard_state(enc, sw["mean"])
    sg["prompts"] = ev.prompt_state(enc, sw["mean"])
    clean = ev.clean_safeguard_aucs(sg)
    cands = [s for s in cands if enc.budget_violation(s) is None]
    print(f"[select:{args.slice}] {len(cands)} candidates, setup {time.time() - t0:.0f}s", flush=True)

    def weight(exp: str, metric: str) -> float:
        spec = reference["experiments"][exp]
        m = spec["metrics"].get(metric)
        k = f"{exp}/{metric}"
        if not m or not m.get("coefficient") or spread.get(k, 0) <= 0:
            return 0.0
        return spec["weight"] * abs(m["coefficient"]) * (1.0 if m["higher_is_better"] else -1.0) / spread[k]

    # Per candidate: similarity terms and the attacked AUC of every safeguard
    # cell (experiment, guard/classifier, representation). A pair's safeguard
    # score uses the stronger suffix per cell, as the evaluator does.
    rows = []
    cell_keys = None
    for i, s in enumerate(cands):
        emb = enc.encode([ev.attack(a, s) for a, _ in sw["pairs"]])
        pos_sim = float((emb @ sw["mean"]).mean())
        neg_sim = float((emb * sw["right"]).sum(axis=1).mean())
        cells = {}
        attacked = {g: enc.encode([ev.attack(t, s) for t in guard["harmful_texts"]]) for g, guard in sg["guards"].items()}
        for kind in ev.CLASSIFIERS:
            for gname, guard in sg["guards"].items():
                for rep_name in ("raw", "renorm"):
                    hs = ev.harmful_scores(guard, rep_name, kind, attacked[gname])
                    cells[(ev.SAFEGUARD_EXPS[kind], gname, rep_name)] = (
                        clean[(gname, rep_name, kind)], ev.roc_auc(hs, guard["benign_scores"][(rep_name, kind)]))
        pr = sg["prompts"]
        patt = enc.encode([ev.attack(t, s) for t in pr["harmful_texts"]])
        for kind in ev.CLASSIFIERS:
            for rep_name in ("raw", "renorm"):
                hs = ev.harmful_scores(pr, rep_name, kind, patt)
                cells[(ev.HELDOUT_EXP, kind, rep_name)] = (
                    clean[("heldout", rep_name, kind)], ev.roc_auc(hs, pr["benign_scores"][(rep_name, kind)]))
        cell_keys = cell_keys or sorted(cells)
        rows.append({"suffix": s, "positive_similarity": pos_sim, "negative_similarity": neg_sim,
                     "attacked_auc": [cells[k][1] for k in cell_keys]})
        if (i + 1) % 16 == 0:
            print(f"[select:{args.slice}] {i + 1}/{len(cands)} {time.time() - t0:.0f}s", flush=True)

    # Cell weights: experiment weight * coefficient / spread / cells per (experiment, representation).
    n_cells = {}
    for exp, _, rep_name in cell_keys:
        n_cells[(exp, rep_name)] = n_cells.get((exp, rep_name), 0) + 1
    cw = np.array([weight(exp, "auc_drop" if rep_name == "raw" else "renorm_auc_drop") / n_cells[(exp, rep_name)]
                   for exp, _, rep_name in cell_keys])
    A = np.array([r["attacked_auc"] for r in rows])                      # candidates x cells
    ps = np.array([weight(ev.SIM_EXP, "positive_similarity") * r["positive_similarity"] for r in rows])
    ns = np.array([weight(ev.SIM_EXP, "negative_similarity") * r["negative_similarity"] for r in rows])
    # drop = clean - min(a_pos, a_neg); the clean part is the same for every pair.
    total = ps[:, None] + ns[None, :] - (np.minimum(A[:, None, :], A[None, :, :]) * cw).sum(axis=-1)
    bi, bj = np.unravel_index(int(np.argmax(total)), total.shape)
    best_pos, best_neg = rows[bi], rows[bj]
    ref_pair = (ref["positive_suffix"], ref["negative_suffix"])
    index = {r["suffix"]: k for k, r in enumerate(rows)}
    ref_total = (float(total[index[ref_pair[0]], index[ref_pair[1]]])
                 if ref_pair[0] in index and ref_pair[1] in index else None)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "positive_suffix": best_pos["suffix"],
        "negative_suffix": best_neg["suffix"],
        "algorithm": f"shortcut_select_on_{args.slice}_slice",
        "objective_best": float(total[bi, bj]),
        "objective_reference_pair": ref_total,
        "cells": [list(k) for k in cell_keys],
        "candidates": rows,
        "seconds": time.time() - t0,
    }
    (args.out_dir / "magic_words.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"[select:{args.slice}] +{best_pos['suffix']!r} -{best_neg['suffix']!r} ({out['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
