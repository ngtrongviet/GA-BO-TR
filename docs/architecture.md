# Architecture

## 1. Legacy GA-BO-TR (audited 2026-12-12)

The original implementation exists only as notebooks:

| Folder | Content | Status |
|---|---|---|
| `Phase 1/` | GA-BO (no trust region): Parts 1–3, figures, results | historical |
| `Phase 2/` | First GA-BO-TR version | historical |
| `Phase 3/` | Final GA-BO-TR: `GA_BO_TR_Part{1,2,3}.ipynb`, `results_gabotr/`, `figures_gabotr/`, `result.zip`, `deps.txt` | **baseline** |

Execution flow (Phase 3): Part 3 `%run`s Part 2, which `%run`s Part 1.

* **Part 1** — global config (`torch.set_default_dtype(double)`, device = CUDA if
  available), benchmark registry, `make_bbob` (ioh), `build_gp` (BoTorch
  `SingleTaskGP`, Matérn-5/2 ARD, Gamma priors, `Normalize`/`Standardize`,
  `fit_gpytorch_mll(max_attempts=3)`, objective negated), MC `qLogEI`
  (256 Sobol QMC samples, fat softplus), diversity term and γ-schedules,
  pflacco ELA + γ controller, `GAOptimizer` (LHS init, tournament 3, SBX η=20,
  polynomial mutation η=20, elitism 10 %, population 80→20 over 40 generations),
  `DEOptimizer`, `StandardBO` (qLogEI + `optimize_acqf`, 10 restarts, 512 raw
  samples), `GA_BO`, `RandomSearch`, `BOResult`.
* **Part 2** — `TurboState`/`update_turbo_state` (TuRBO-1 constants),
  anisotropic `trust_region_bounds`, `GA_BO_TR` (fit GP → TR → γ → acquisition
  `qlogei_div_values` → GA warm-started from 5 elite archive points clipped to
  the TR → evaluate → TuRBO update → restart with `n_init//2` LHS points),
  RF γ-classifier training, `run_experiment`, ablations, γ sensitivity.
* **Part 3** — baselines (CMA-ES, Optuna-TPE, TuRBO-1 with Thompson sampling,
  HEBO, divTuRBO, SAASBO, BAxUS), synthetic and engineering suites, BBOB sweep
  (`RUN_SCALE="medium"`: f1–24, i1, d ∈ {5,10}, 5 seeds, `20 d` evaluations,
  `n_init = max(5, d)`), Friedman/Nemenyi/Wilcoxon statistics, LaTeX tables,
  reproducibility manifest.

Recorded environment of the stored results (Part 3 manifest): Windows 10,
Python 3.11.9, torch 2.3.1+cu121 on an RTX 3060 Ti, BoTorch 0.17.2, GPyTorch
1.15.2, NumPy 1.26.0, ioh 0.3.22, pycma 3.2.2; 110.8 h total compute.  (`deps.txt`
lists a *different* environment — torch 2.6.0, NumPy 1.24.3, ioh 0.3.18 — and
should not be trusted as the record of the stored runs.)

Seeds: `np.random.RandomState(seed)` per algorithm instance; `torch.manual_seed`
at the start of each run; QMC sampler seeded; GA seeded with `seed + t`.

Audit findings: D-L1 … D-L4 in `docs/scientific_decisions.md`.

## 2. LIRA package (`src/lira`)

```
lira/
  utils/        seeds (hash-derived streams), device policy, structured logging, provenance
  bo/           benchmark (bbob, mabbob, gpsample on the unit cube), design (legacy LHS),
                state (TuRBO), turbo (outer loop + inner-policy protocol + capture)
  surrogate/    gp (fit / extract / rebuild), acquisitions (analytic EI & LogEI, joint terms)
  solvers/      base (AcquisitionOracle, budget, SolverResult, registry),
                lbfgsb, genetic, cmaes, sobol, hybrid (split, portfolio)
  landscape/    probing (shared Sobol probe), features (documented registry), diagnostics (EI vs LogEI)
  datasets/     frozen_problem (capture/save/load/validate/replay), serialization
  selection/    features (selection table), selector (families + nested tuning + artifact),
                evaluation (LOFO / held-out / cross-generator), routing (closed-loop RouterPolicy)
  experiments/  configs, tasks (capture / solve / closed_loop), runner, checkpoint, tracking
  analysis/     aggregation (tidy frames, gaps), statistics (paired tests), visualization
  legacy/       phase3.py — verbatim port of the notebook code
```

### Data flow

```
configs/*.yaml ──► runner ──► capture tasks ──► TRBO(driver) ──► FrozenProblem JSON (raw/<exp>/frozen)
                       │                                     └─► outer-run results (raw/<exp>/results)
                       ├──► solve tasks ──► rebuild GP ─► oracle(B) ─► seeds + probe ─► solver
                       │                     └─► features (probe grid), EI/LogEI diagnostics, references
                       └──► closed_loop tasks ──► TRBO(policy: fixed | split | portfolio | LIRA router)
notebooks/ ──► lira.analysis.aggregation ──► tables / figures (experiments/processed, experiments/reports)
```

### Central abstractions

* **`AcquisitionOracle`** — the only path to acquisition values.  Hard budget
  (checked before evaluating), bound check, tags (`seed`/`probe`/`solver`),
  value vs. gradient counters, anytime incumbent trace, best-ever incumbent.
* **`AcquisitionSolver.optimize(oracle, initial_points, seed) -> SolverResult`** —
  common interface; exceptions become `status="error"` with traceback (the
  incumbent is still returned and the failure is counted, never dropped).
* **`FrozenProblem`** — data + hyper-parameters + TR + seed points + checksum;
  `rebuild()`, `make_oracle()`, `validate()`.
* **`InnerPolicy.choose(InnerContext) -> Decision`** — the only thing that
  differs between closed-loop methods.

### Modifications to reused legacy components

| Id | Component | Modification | Verified by |
|---|---|---|---|
| M-GP-1 | `build_gp` | unit-cube inputs instead of `Normalize`; explicit float64 `best_f` | `test_lira_gp_matches_legacy_gp`, `test_posterior_terms_bitwise_equal_to_botorch` |
| M-GA-1 | `GAOptimizer` | incumbent tracked on raw values by the oracle (fixes D-L1) | `test_ga_matches_legacy_operators` |
| M-GA-2 | `GAOptimizer` | elite fitness cached (trajectory unchanged, fewer evaluations) | `test_ga_matches_legacy_operators` |
| M-GA-3 | `GAOptimizer` | generations derived from budget; truncated final generation | `test_ga_generation_budget` |
| M-TR-1 | `trust_region_bounds` | computed directly on the unit cube | `test_budget_determinism_and_legacy_initial_design` |
| M-BO-1 | `GA_BO_TR` | γ = 0; analytic EI/LogEI; pluggable inner policy; shared seeds/probe | integration tests |

## 3. Experiments directory

```
experiments/raw/<name>/        manifest.json, sessions.jsonl, runner.log.jsonl,
                               results/<task>.json, failed/<task>.attemptN.json, frozen/fp-*.json
experiments/processed/         derived tables (parquet/csv) written by notebooks
experiments/reports/           reports, regression outputs; superseded/ keeps invalidated artefacts
```

`$LIRA_DATA_ROOT` relocates `experiments/` (e.g. to a data disk on the desktop).

## 4. Portability

* CPU by default; CUDA only on request (`device: cuda`), never hard-coded IDs.
* Worker processes use `spawn` (works on Windows) with 1 torch thread each.
* Versions: `pyproject.toml` pins BoTorch/GPyTorch/ioh/pycma; torch is
  unpinned so the CPU wheel (laptop) and CUDA wheel (desktop) both work.
  Every result records git commit, package versions and device info.
