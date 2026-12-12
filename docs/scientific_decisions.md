# Scientific decisions

Each entry: the ambiguity, the options, the consequences, the choice, and its
status.  **Status "provisional – needs PI approval"** marks decisions that
materially shape the research protocol; they are implemented as configuration
switches so they can be changed without code changes.

---

## Legacy findings (L-series)

### D-L1 — Legacy GA returns its initial-population best when γ = 0 (defect)
* **Finding.** In `GA_BO_TR(acq_type="da_ei")` the GA fitness is
  `qlogei_div_values`, which min–max rescales qLogEI *per evaluated batch*.
  `GAOptimizer.optimise` keeps `x_best` with `if fit[bi] > f_best`, comparing
  values from different normalisations.  With γ = 0 every batch maximum is
  exactly 1.0, so the comparison is never true and the returned point is the
  best of the **initial population** (LHS + warm starts); the 40 generations
  never influence the result.  With γ > 0 the comparison is between
  incomparable scales.
* **Evidence.** 10/10 seeds (scratch check, 2026-12-12) and the regression test
  `tests/regression/test_legacy.py::test_legacy_ga_defect_is_reproduced`.
  Median loss vs. the best point the GA actually evaluated: 0.12 log-acquisition
  units (max 0.39) on BBOB f1 d=5.
* **Affected legacy arms.** "GA-BO-TR (no diversity)" (BBOB sweep, γ ≡ 0),
  and all `da_ei` arms to a lesser, unquantified degree.  The Part-2 ablation
  arm "no diversity" used `acq_type="ei"` (raw qLogEI) and is **not** affected.
* **Decision.** The legacy port keeps the defect (it is the baseline that was
  published/run).  LIRA's GA tracks the incumbent on raw values in the oracle
  (modification M-GA-1).  Any comparison to legacy GA numbers must state this.

### D-L2 — Legacy TuRBO-1 is not reproducible across devices
Thompson sampling draws from torch's global RNG, whose CPU and CUDA streams
differ.  Re-running on CPU diverges at the first BO step (8/8 runs).  Only
distributional reproduction is possible; no bitwise claim is made.

### D-L3 — Legacy restart rule deviates from TuRBO-1
On restart the legacy loop keeps the whole archive, adds `n_init // 2` LHS
points and re-centres at the *global* incumbent with length 0.8, whereas
TuRBO-1 discards the data of the failed trust region.  LIRA keeps the legacy
rule (D-11) for continuity; it is documented, not silently "fixed".

### D-L4 — float32 rounding of `best_f`
BoTorch stores a Python-float `best_f` via `torch.as_tensor`, i.e. in float32
unless the global default dtype is float64.  The legacy notebooks set the
default dtype globally, so legacy runs are unaffected.  LIRA passes `best_f` as
an explicit float64 tensor and never changes global torch state; the legacy
port applies float64 scoped to each legacy entry point.  Found by the unit test
that requires LIRA's EI/LogEI to be bitwise equal to BoTorch's modules.

---

## Implementation and protocol decisions (D-series)

### D-01 — Preservation of the legacy implementation
`Phase 1/2/3` notebooks, figures and results stay **in place, unmodified**
(moving them would break their relative `%run` chains and result paths).
`legacy/README.md` indexes them.  Reusable legacy code is ported verbatim to
`src/lira/legacy/phase3.py` (glue marked `# [port]`).

### D-02 — Unit-cube representation
All LIRA computations use the unit cube; the affine map to the native box is
applied only when the objective is evaluated.  Equivalent to the legacy
`Normalize(bounds)` input transform (regression test
`test_lira_gp_matches_legacy_gp`).

### D-03 — Analytic EI and LogEI instead of MC qLogEI — *provisional – needs PI approval*
* **Ambiguity.** The legacy method optimises MC `qLogExpectedImprovement`
  (256 QMC samples, fat-softplus smoothing τ_relu = 1e-6, τ_max = 1e-2).  The
  research questions concern EI vs. LogEI.
* **Options.** (a) analytic `ExpectedImprovement` / `LogExpectedImprovement`
  (q = 1); (b) MC qEI / qLogEI; (c) both.
* **Consequences.** MC qLogEI is a smoothed estimator, not log(EI), so the
  rank-identity question is ill-posed for (b).  (a) isolates exactly the
  floating-point question.  (a) also differs from the legacy acquisition, so
  LIRA closed-loop numbers are not directly comparable to the legacy table.
* **Choice.** (a).  The legacy `qLogEI` remains available through the port for
  baseline comparisons.

### D-04 — Inner budget unit and gradient accounting — *provisional – needs PI approval*
* **Ambiguity.** "Equal budget" for gradient-based and gradient-free solvers.
* **Options.** count (i) posterior evaluations, (ii) posterior evaluations +
  c × gradient evaluations, (iii) wall-clock time.
* **Choice.** Primary unit = **acquisition evaluation** (one posterior
  evaluation at one point).  A value-and-gradient evaluation costs
  `1 + grad_cost`; **primary `grad_cost = 0`** (matches posterior evaluations,
  the dominant cost for GP posteriors at these sizes), **sensitivity
  `grad_cost = 1`**.  Gradient evaluations are always counted separately;
  wall-clock time is recorded and reported as a separate, time-matched view,
  never mixed into the budget.  Objective evaluations are a separate (outer)
  budget.
* **Consequence.** `grad_cost = 0` is favourable to L-BFGS-B; the sensitivity
  run quantifies by how much.

### D-05 — Multi-start L-BFGS-B protocol
Raw Sobol candidates (default 25 % of the budget, or the shared probe if it is
at least that large), top-k de-duplicated starts (BoTorch-style Boltzmann
selection available), **independent** SciPy L-BFGS-B per start with SciPy /
BoTorch default tolerances (maxiter 200), restarts until the budget is spent.
Differs from BoTorch's joint batched optimisation (documented in the module).
Optimisation in TR-normalised coordinates so that tolerances do not depend on
the trust-region width.

### D-06 — CMA-ES protocol
pycma, TR-normalised box, σ0 = 0.2, default population, IPOP restarts,
`BoundTransform`, initial mean = best shared evaluation.  **pycma's default
termination criteria are kept on purpose**, although some use raw f-values
(`tolfun`, `tolfunhist`, `tolflatfitness`) and therefore break exact rank
invariance; this is one of the mechanisms the EI/LogEI experiment measures.
Termination reasons are logged per restart.

### D-07 — Precision and devices
float64 everywhere.  CPU by default (`device: auto` never selects CUDA unless
asked): GP sizes here (n ≤ ~400) gain little from a GPU and CPU float64 is
reproducible.  CPU and CUDA results are not expected to be bitwise equal;
frozen-problem replays record and use one device per experiment.

### D-08 — Frozen problems store data + fitted hyper-parameters
GP objects are never pickled and never re-fitted on replay.  A frozen problem
stores training data, GP configuration and constrained hyper-parameters; the GP
is rebuilt deterministically.  64 + 1 checksum points (posterior mean, σ, EI,
LogEI) are stored; `validate()` requires agreement to rtol 1e-9 (observed:
≤ 1e-12 absolute; the residual comes from the softplus round trip of raw
parameters) and an identical EI zero pattern.  Two rebuilds are bitwise
identical (unit-tested).

### D-09 — Shared seed points and shared probe; budget split
Inner budget `B` = seed points (incumbent + ≤ 4 best archive points inside the
TR) + Sobol probe of `P` points + solver-specific evaluations.  Seed and probe
evaluations are charged once and are visible to every solver, which may reuse
them (L-BFGS-B starts, GA warm start, CMA-ES mean, Sobol incumbent).  The
probe therefore plays the role of BoTorch's `raw_samples`; routing adds **no**
acquisition evaluations relative to a fixed solver run under the same protocol.
Defaults: `B = 2000` (≈ the 2,080 evaluations of the legacy GA), `P = 256`,
5 seed points.  Cold-start (`P = 0`) runs are a sensitivity condition.

### D-10 — Identical inner protocol across closed-loop methods; driver rotation
All closed-loop methods share steps 1–5 of the outer iteration (GP, TR, seeds,
probe) and the same `B`; they differ only in the solver decision.  Frozen
problems are generated with a driver solver rotated over (problem index + seed)
so that the dataset is not conditioned on trajectories of a single solver.

### D-11 — Legacy outer-loop semantics retained
Legacy LHS initial design (`RandomState(seed)`, bit-identical to the legacy
BBOB runs), `n_init = max(5, d)`, `20 d` evaluations, TuRBO constants, legacy
restart rule (D-L3).  GA-BO-TR's diversity term is **not** used (γ = 0).

### D-12 — Second problem generator — *provisional – needs PI approval*
* **Options.** (a) MA-BBOB (`ioh.problem.ManyAffine`: random affine
  combinations of the 24 BBOB functions with random optima); (b) samples from a
  Matérn-5/2 GP prior (random Fourier features); (c) both.
* **Consequences.** (a) is the community standard for "generalisation beyond
  BBOB" in the ELA / algorithm-selection literature that *Swarm and
  Evolutionary Computation* reviewers know, but it is built from BBOB
  components (partial overlap).  (b) is structurally independent but less
  standard and has no known optimum.
* **Choice.** (a) as the primary cross-generator test; (b) implemented as a
  secondary robustness check.

### D-13 — pycma 4.6.0 instead of 3.2.2
pycma 3.2.2 fails under NumPy 2 (`copy=False` semantics), and the ioh 0.3.22
wheels used to pin the BBOB generator require NumPy ≥ 2.  pycma was only a
baseline in the legacy runs (not part of any reproduced arm).

### D-14 — Gap definitions and primary loss — *provisional – needs PI approval*
`M̂(p)` = maximum LogEI found on frozen problem `p` by any recorded run
(main grid + high-budget reference runs).  It is an **empirical reference
maximum, not the global optimum**; gaps are *reference-normalised empirical
gaps* and are not bounds on the true gap.  All runs are measured on the LogEI
yardstick (LogEI at the returned point), including EI runs.
* `log_gap = M̂ − LogEI(x)` (nats); `rel_ei_loss = 1 − exp(−log_gap)`, the
  fraction of the best-known EI that is lost.
* **Primary loss: `rel_ei_loss`** — bounded and interpretable; log gaps of
  degenerate (flat-EI) problems would otherwise dominate means.  `log_gap` is
  reported as secondary.  Reference sensitivity: shortfall of each reference
  variant (main grid only, each reference solver at 10/25/50/100 % budget).

### D-15 — A-priori rule selector
`AprioriRuleSelector` was written (2026-12-12) **before any frozen-problem
experiment was run** and is not tuned afterwards; thresholds: EI zero-plateau
> 50 % → Sobol; ≥ 3 top clusters → GA; one cluster and NN-autocorrelation
> 0.9 → L-BFGS-B; else CMA-ES.  Learned selectors are tuned only by nested,
function-grouped CV on training functions.

### D-16 — Statistical unit
Claims about selectors and closed-loop performance are tested with the **BBOB
function** (or MA-BBOB instance) as the unit: replicates → frozen problems →
outer runs are averaged within a function first.  n = 24 BBOB functions per
dimension at most; this is low power and is reported as such.  Frozen-problem
level results are descriptive only.

### D-17 — Ties
Selector labels: losses within `1e-6` of the per-instance minimum are ties,
broken towards the training single-best solver.  Paired tests: exact ties at
the unit level are reported separately and excluded from the sign test; the
Wilcoxon test drops zero differences (`zero_method="wilcox"`).
