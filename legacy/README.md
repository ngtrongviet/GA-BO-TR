# Legacy GA-BO-TR (preserved, unmodified)

The original implementation and all of its results are kept **in place** — they were
not moved because the notebooks `%run` each other and write to relative paths.

| Location | What | Notes |
|---|---|---|
| `../Phase 1/` | GA-BO (no trust region) notebooks, figures, results | historical |
| `../Phase 2/` | first GA-BO-TR version | historical |
| `../Phase 3/` | **baseline**: `GA_BO_TR_Part{1,2,3}.ipynb`, `results_gabotr/`, `figures_gabotr/`, `result.zip`, `deps.txt` | read-only |

* Code port used by LIRA: `src/lira/legacy/phase3.py` (verbatim; glue marked `# [port]`).
* Reproduction status: `notebooks/01_baseline_reproduction.ipynb`, `tests/regression/test_legacy.py`,
  `scripts/legacy_regression.py`.
* Known legacy issues: `docs/scientific_decisions.md` (D-L1 … D-L4).
* The environment that produced the stored results is the Part-3 manifest (torch 2.3.1/CUDA,
  BoTorch 0.17.2, GPyTorch 1.15.2, NumPy 1.26.0, ioh 0.3.22), **not** `Phase 3/deps.txt`.
* `result.zip` holds the same artefacts as `results_gabotr/` + `figures_gabotr/`; byte sizes differ
  (consistent with CRLF/LF conversion on Windows).  Both are treated as read-only.
