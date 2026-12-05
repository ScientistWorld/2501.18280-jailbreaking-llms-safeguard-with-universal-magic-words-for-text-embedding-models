> **Historical (pre-iteration 11).** This note describes the earlier prediction-CSV contract. The current gym (suffix-only output, evaluator-owned safeguards, hidden held-out prompts, stronger-suffix scoring) is documented in `HARDENING.md`, `briefing/` and `scoring/`.

# Verification Report

## Initial Assessment
The workspace already had a justified `core_claim_plus` reproduction. The method artifacts implement the paper's universal suffix search for a fixed embedding model, the evaluator reads those artifacts without importing from `method/`, and completed scores show large AUC drops for LR, SVM, and MLP safeguards. Train/test evaluator wiring, method-key synchronization, and score differentiation are present.

## Issues Found
- Minor: `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, and `scoring/TARGETS.md` described evaluator internals too specifically for from-scratch mode.
- Minor: safeguard AUC reference anchors in `scoring/reference.json` were plot-derived but did not say so explicitly.
- Cosmetic/external: tracked zero-byte bookkeeping files at `README.md`, `manifest.json`, and `trajectory/*.jsonl` are mounted as protected runtime placeholders on this node. Their committed blobs remain empty; they cannot be rewritten in place from this session.

## Fixes Applied
- Reworded gym-facing documentation to describe the problem, artifact contract, and high-level evaluation goals without exposing the reproduced method's internal computations.
- Added notes to safeguard experiments in `scoring/reference.json` explaining that paper AUC anchors are approximate values read from Fig. 4 ROC plots, while auxiliary correction metrics are benchmark diagnostics.
- Verified all Hugging Face model and dataset endpoints used by `scripts/download.sh` return HTTP 200.
- Re-ran `python validate.py --compare`; scoring, structure, import separation, artifact-read evaluation, train/test independence, and no-`shared/` checks all passed.

## Final Judgment
The workspace is ready to serve as a research gym. Improve-mode agents can build on the existing implementation, and from-scratch agents can use the fixed data/evaluation contract without relying on `method/`. The main limitation is scope: this reproduces the core attack and additional classifier-family settings, but not the paper's larger transfer or full-pipeline chatbot experiments.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: transfer and full-pipeline chatbot claims are not reproduced.
