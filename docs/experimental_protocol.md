# Experimental protocol — LIRA

This protocol is written so that each research question can be answered *no*.
Decision references (D-xx) point to `docs/scientific_decisions.md`.

## 1. Objects of study

| Level | Object | Identifier |
|---|---|---|
| L5 | Problem generator | `bbob`, `mabbob`, `gpsample` |
| L4 | Function (statistical unit, D-16) | `function_group`, e.g. `bbob-f15` |
| L3 | Function instance × dimension | problem spec `bbob:f=15,i=1,d=5` |
| L2 | Outer TR-BO run | (spec, outer seed, driver) |
| L1 | Frozen inner problem | `problem_id` (content hash) |
| L0 | Solver execution | (problem, acquisition, solver, budget, probe size, replicate) |

Observations at L0–L2 are nested and correlated; they are averaged within the
unit before testing.

## 2. Inner problem and fairness rules

For one inner problem (a frozen problem or a live outer iteration):

1. GP: legacy model (Matérn-5/2 ARD, Gamma priors, Standardize), fit once.
2. Trust region: legacy TuRBO box; all solvers receive the identical box.
3. Acquisition: analytic EI or analytic LogEI (D-03), float64.
4. Budget `B` acquisition evaluations (D-04), enforced by the oracle as a hard cap:
   * seed points (≤ 5: incumbent + best archive points in the TR) — shared;
   * Sobol probe of `P` points (seeded per problem and replicate) — shared;
   * solver-specific evaluations — the remainder.
5. Result of every solver = best point it ever caused to be evaluated
   (including shared points); measured on the LogEI yardstick (D-14).
6. Replicates `r = 0..R−1` use probe seed `derive_seed(base, problem, "probe", r)`
   — identical for all solvers and both acquisitions within a replicate —
   and solver seeds `derive_seed(base, problem, solver, r)`.
7. Recorded per run: value, LogEI/EI at the returned point, evaluations by tag,
   gradient evaluations, runtime, status, termination reasons, anytime trace
   at 10/25/50/75/100 % of `B`.

Conditions: `B ∈ {2000}` (pilot; full study adds 500, 1000, 4000), `P ∈ {256}`
(pilot; full study adds 0 = cold start), `grad_cost ∈ {0}` (full study adds 1).

## 3. Experiments

### G0 — Repository and baseline audit
* Legacy initial designs bit-exact vs. stored results; first BO point to 1e-10;
  full trajectories reported (`scripts/legacy_regression.py`).
* Legacy GA defect (D-L1) reproduced and quantified.
* **Pass criterion:** legacy GA-BO-TR reproduces within float noise; otherwise
  every legacy-vs-LIRA comparison is flagged.

### G1 — Inner suboptimality
* Data: frozen problems from TR-BO trajectories on BBOB (driver-rotated, D-10).
* Reference `M̂` = max over all runs incl. high-budget references (L-BFGS-B and
  CMA-ES on LogEI with 5× `B`).
* Report the distribution of `rel_ei_loss` and `log_gap` per solver × acquisition,
  per function and dimension; the fraction of problems with loss > 1 %, 10 %.
* Reference sensitivity: shortfall of each reference variant.
* **Falsification:** if all four solvers reach `rel_ei_loss < 1 %` on ≥ 95 % of
  problems, inner suboptimality is practically irrelevant → no-go for LIRA.

### G2 — Does the best solver depend on the problem?
* Per instance (problem, acquisition, replicate): per-solver loss; VBS; single
  best solver (SBS).  Distribution of winners; SBS–VBS gap.
* Winner stability across replicates (is the "best solver" a property of the
  problem or noise?): agreement of the per-replicate winner across replicates.
* **Falsification:** if SBS–VBS gap is negligible (< 1 % mean `rel_ei_loss`)
  or winners are not stable across replicates, there is nothing to route → no-go.

### G3 — EI versus LogEI identification
* Probe level: pairwise order statistics of computed EI vs. LogEI (strict
  inversions, EI ties resolved by LogEI), argmax agreement, `ei_frac_zero`.
* Solver level: paired runs with identical seeds on EI and LogEI; first
  divergence of the query sequence; identical final point?; termination
  reasons (CMA-ES `tolfun`/`tolflatfitness`, L-BFGS-B messages).
* **Hypothesis (to be tested, not assumed):** Sobol, GA and CMA-ES behave
  identically unless the computed EI ordering differs from the LogEI ordering
  (ties/underflow) or a non-rank criterion fires; L-BFGS-B differs often.
* Report every violation with its mechanism.

### G4 — Landscape features
* Feature definitions: `docs/landscape_features.md` (generated from code).
* Numerical stability: fraction of NaN per feature; probe-seed reproducibility
  (intraclass correlation across 3 probe seeds at `P = 256`); probe-size
  sensitivity (Spearman correlation of each feature at `P ∈ {64, 128, 256, 512}`
  with the `P = 1024` value across problems).

### G5 — Selector (offline)
* Instances: (frozen problem, acquisition, replicate) at `B = 2000`, `P = 256`.
* Loss: `rel_ei_loss` (D-14).  Selectors: SBS, a-priori rule, depth-2 tree,
  logistic regression, random forest, gradient boosting, RF loss regression.
* Feature sets: context-only, landscape-only, context + landscape.
* Validation (all grouped by function, nested hyper-parameter tuning):
  leave-one-function-out; repeated held-out splits with one function per BBOB
  class held out; cross-generator (train BBOB, test MA-BBOB).
* Metrics: mean loss of the selected solver vs. SBS (re-fitted per fold) vs.
  VBS (oracle bound — never an implementable method); fraction of SBS–VBS gap
  closed; per-function paired Wilcoxon + sign test vs. SBS, Holm-corrected.
* **Falsification:** landscape-aware ≤ context-only, or ≤ SBS, on held-out functions.

### G6 — Closed loop
* Methods: fixed L-BFGS-B, GA, CMA-ES, Sobol; best fixed solver selected on
  training data; budget-split hybrids (Sobol→L-BFGS-B 50/50, equal 4-way
  portfolio); LIRA (selector trained without the test function: one selector per
  held-out function, leakage guard enforced by the runner).  Optional legacy
  GA-BO-TR / TuRBO-1 baselines via the port.
* Same outer protocol for all (D-10, D-11); `20 d` objective evaluations.
* Metrics: final simple regret, mean log-regret over the run (AUC), per function;
  paired tests per function vs. the strongest non-LIRA method (chosen on
  training functions, not on test results), Holm-corrected.
* Time-matched view: inner wall-clock per iteration.

## 4. Pre-registered analysis choices
* Units, tie handling and corrections as in D-16/D-17.
* Effect sizes: matched-pairs rank-biserial correlation; bootstrap 95 % CI of the
  mean paired difference over units.
* All tables/figures are produced by notebooks from `experiments/raw/*` only.
* Failed tasks are listed in reports, never dropped silently.

## 5. Scale
| Stage | Pilot (laptop, this repository) | Full study (desktop) |
|---|---|---|
| BBOB capture | f1–24, i1, d ∈ {5, 10}, 2 seeds | f1–24, i1–5, d ∈ {2, 5, 10, 20}, 3 seeds |
| MA-BBOB capture | 24 instances, d = 5, 1 seed | 100 instances, d ∈ {5, 10} |
| Solve | subsample, R = 3, B = 2000, P = 256 | all problems, R = 5, B ∈ {500,1000,2000,4000}, P ∈ {0,256}, grad_cost ∈ {0,1} |
| Closed loop | d = 5, 24 functions, 2 seeds | d ∈ {5, 10, 20}, 24 functions × 3 instances, 10 seeds |

Pilot results are labelled *pilot* everywhere and are used for the go/no-go
decision only.
