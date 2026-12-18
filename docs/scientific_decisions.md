# Scientific decisions

Where the proposal is silent or a choice could change a conclusion. **[confirm]** marks choices that need the
researcher's decision before full-scale runs.

## Findings in the legacy prototype (removed from the working tree, kept in git at commit 218b3f8)

| ID | Finding | Consequence in LIRA |
|---|---|---|
| L-1 | The GA's fitness is min-max scaled per batch (`da_ei`). At gamma = 0 the best of every batch scores 1, so later, better points cannot replace the first winner: 10 of 10 seeds returned the best point of the initial population. | Solvers return the best point ever evaluated and use raw acquisition ranks. |
| L-2 | Legacy TuRBO is not reproducible across devices. | CPU only, float64, one thread per process. |
| L-3 | A legacy restart keeps the archive and adds `n_init // 2` points; TuRBO discards the region's data. | TuRBO's restart (S-03). |
| L-4 | BoTorch stores a Python-float `best_f` as float32. | Own float64 acquisition; tests pass a double tensor. |
| L-5 | The qLogEI arm (277.67 s per run) used **coupled** L-BFGS-B although BoTorch was 0.17.2. Decoupled updates need SciPy 1.13 to 1.17; the run had 1.10.1 and BoTorch falls back with a debug message only. Check: `docs/reference/par.py`. | SciPy is pinned to 1.13.1. Block `g0` reruns the arm with each implementation forced. |
| L-6 | CMA-ES on Rosenbrock-4D went from 8.85 to 19.0 because the start changed from the box centre (sigma = span/4) to the best of 5 LHS points (sigma = 0.2). Both medians reproduce (8.84, 18.998). Check: `docs/reference/cma_shift.py`. | A configuration change, not a CMA defect. |
| L-7 | HEBO's Phase 2 medians equal random search exactly: a silent fallback. | The HEBO adapter raises instead. |
| L-8 | The LassoBench flag is off although `lassobench.json` exists. | LassoBench runs; pinned commit `cb9702e`. |
| L-9 | The legacy Wilcoxon tests are one-sided. | Two-sided, as the protocol states. |

## Harness

- **S-01 GP.** Matern-5/2 ARD, signal variance fixed at 1, noise prior Gamma(1.1, 0.05), noise floor 1e-6 (both as in
  the legacy prototype). Arms differ in the lengthscale prior only. **[confirm]** the noise prior: the proposal names only the
  lengthscale prior.
- **S-02 Success threshold [confirm].** TuRBO counts a success when f drops by more than 1e-3·|best|. On BBOB this
  depends on the arbitrary offset f_opt (0 to 1000), so it is not shift-invariant. Kept literal (`rel_tol=1e-3`)
  because the proposal says the state machine stays as in TuRBO. `rel_tol=0` gives strict improvement. On 11
  functions (d = 5, 3 seeds) the two differed only slightly, on f1 and f2.
- **S-03 Trust region.** L = 0.8, range 2^-7 to 1.6, success tolerance 3, failure tolerance ceil(max(4, d)). The legacy
  prototype used 10 successes; the TuRBO paper and the AdaScale paper say 3. A restart drops the region's data and spends a new
  design of max(5, d) points from the same outer budget.
- **S-04 Budget.** One posterior value costs 1, and so does one value-and-gradient. The probe costs N_p; LIRA pays 10
  more for its gradient calls. Archive points inside the box cost nothing: their posterior follows from the stored
  factorisation. The cap is hard, so every arm spends exactly C. VBS@C spends N_p + 4(C - N_p).
- **S-05 Shared randomness.** Design, probe and solver seeds derive from (problem, seed, iteration), never from the
  arm, so arms in the same state face the same probe.

## Solvers

- **S-06** L-BFGS-B uses SciPy's defaults (also BoTorch's), in unit-cube coordinates, from 10 Boltzmann starts, then
  the next probe points in the same order until the budget ends. Both 2x2 arms start from the points with the best
  *LogEI* ranks. "Rank selection" in the GA is a size-3 tournament, which reads ranks only. CMA-ES gets
  ranks instead of values. The population solvers' settings are the legacy prototype's where it has them.
- **S-25 CMA-ES at the box boundary.** pycma's `BoundTransform` keeps offspring inside the box by a map of x, never of f,
  so Proposition 1 still holds. Clipping offspring and telling the clipped points back as if sampled made the step
  size grow when the maximum sat on the boundary, as it often does in small late-run boxes: on f23 d = 5 the step
  reached 5 to 54 box sides and 85 to 90 % of queries lay on the boundary. With a linear stand-in the clipped step
  reaches about 30 sides; with the transform it stays below one and shrinks to 1e-9 (`test_cmaes_converges_...`).
- **S-26 CMA-ES restarts.** pycma's value-based stops stay off, because the ranks it receives are not comparable
  across generations; with them off, 11 of 12 runs never ended within C = 2000, so IPOP never restarted. A run now
  restarts (doubled population, uniform mean) when every coordinate's step is below 1e-4 of the box side, or when its
  best point has not improved for 10 + ceil(30 d / lambda) generations. Both use comparisons only. In practice at
  C = 2000 nearly every restart comes from the step rule (the stall rule fired 9 times in 240 restarts, all at d = 5),
  because the best point keeps creeping up and resets the count. Restarts per run: about 1 at d = 5, 1 at d = 10 with
  the 1e-4 tolerance (0.2 with 1e-6), none at d = 20. Five other comparison-based restart rules changed no failure
  count for the better (57 to 61 failures against 61 of 576), so none was adopted. The atlas records `restarts` and
  `max_step`. Over 96 boxes x 6 seeds, failures (gap >= 1e-2) fell from 143 to 61 of 576 against the clipped
  version, and the median gap from 1.4e-4 to 8e-11. Frozen studies made before study version 2 must be recomputed.

## Features

- **S-07 Cutting nearest-better chains [confirm].** The proposal defines the basin share through chain ends but not where a
  chain ends. Uncut, every chain reaches the best point and the share is always 1. LIRA drops edges longer than
  phi = 1.5 times the mean edge (Preuss' nearest-better clustering, which uses phi = 2).
  *Evidence* (`studies/cut_rule_pilot.py`: 480 boxes from real runs, 10 functions, d = 5, 10, 20, up to 150
  evaluations; truth is a census of 1,000 uniform L-BFGS-B starts). Spearman correlation with the census:

  | rule | d = 5 | d = 10 | d = 20 | bias | share is exactly 1 |
  |---|---|---|---|---|---|
  | phi = 1.5 (used) | 0.59 | 0.57 | 0.55 | -0.05 | 20% |
  | phi = 2 (Preuss) | 0.68 | 0.54 | 0.09 | +0.18 | 65% |
  | 40 nearest neighbours | 0.68 | 0.55 | 0.41 | -0.01 | 24% |
  | phi = 2 with the 2012 indegree rule | 0.66 | 0.53 | 0.26 | +0.12 | 37% |

  phi = 1.5 ranks first when any one of the ten functions is left out. It was chosen on BBOB functions that are also
  test folds, so this one constant is not strictly held out. No outer regret was used.
  *Limits.* After isotonic calibration on the other functions the mean error is 0.25, against 0.29 for a constant:
  the probe knows little about v*. In low dimension (d = 2) the rule invents modes.
  *Headroom for stage A.* With the true census share, uniform multi-start at C = 2,000 misses the best basin with
  probability above 5% in 1%, 11% and 13% of the boxes at d = 5, 10, 20. Boltzmann starts miss less.
- **S-08** Distances use box coordinates. Scale features and the quadratic fit use the Sobol points; rank features use
  the Sobol and archive points (P in Algorithm 1). The quadratic fit has no interactions, so it exists at d = 20.
- **S-09** The five nbc features equal pflacco's, computed on ranks (tested). Information content walks nearest
  neighbours and uses ranks.
- **S-10** Derived stage A uses the basin share only, so in practice LIRA's default route is fully rank-invariant.
  The scale features feed the learned stage A.

## Selectors

- **S-27 Calibrating stage A to the miss probability (deviation from the proposal).** The proposal calibrates v-hat*
  to the census and plugs it into (1 - v)^k. Because (1 - v)^k is convex, (1 - E[v* | phi])^k understates
  E[(1 - v*)^k | phi] (Jensen). At k = 72 to 119 the plug-in rule needs E[v*] below 0.025 to 0.041 to leave L-BFGS-B,
  and an isotonic mean over a weak feature never got there: 80 of 80 boxes kept L-BFGS-B. Stage A now fits, per k,
  an isotonic regression of (1 - v_census)^k on the basin share and uses L-BFGS-B iff that is at most delta.
  Proposition 3, stated with eps = SUCCESS_GAP (v* counts starts ending with a gap below eps) and k independent
  uniform starts: P(gap >= eps | phi) <= E[(1 - v*)^k | phi] and E[gap | phi] <= eps + (1 - eps) E[(1 - v*)^k | phi].
  So delta bounds the chance of a gap of 1 % or more, not the expected gap. L-BFGS-B's starts are the probe's points
  in Boltzmann order (uniform points only once the 256 probe points are used up, which needs more climbs than C
  allows), and up to about 5 fewer climbs than k may end within C; the bound is an approximation there, and the
  census reports its error at k <= 10 (`miss_boltz_k` against `miss_uniform_k`; 13 of 84 boxes differ by more than
  0.05 at k = 1).
  **Status: the bias is gone, but routing is not usable yet.** Leave-one-function-out on 80 boxes with a 1,000-start
  census: the rule leaves L-BFGS-B on 17 of 80 boxes, 16 of them wrongly; it catches 1 of the 8 boxes whose true miss
  exceeds delta (7 of the 8 are f21 and f23 at d = 10, so a held-out fold cannot learn them); AUC of the predicted
  miss 0.52. Basin share is too weak (Spearman 0.49 with the census). A stronger feature is a research question.
  `analyse` reports the confusion table and the delta sweep on first-round frozen problems (`stage_a_confusion.csv`);
  read it before any closed-loop LIRA run.
- **S-11** k = floor((C - N_p - 10) / median cost of one climb), per dimension on training functions, linear in log d
  between them and constant outside (d = 60 uses the d = 20 cost, which probably overstates k there).
- **S-12** SBS: smallest mean inner gap on training functions, each function weighing the same, among the four
  solvers, memetic and split. Chosen per held-out function.
- **S-13 EXP3 reward [confirm].** The proposal gives none. Used: 1 - EI(best probe point)/EI(returned point), in [0, 1].
- **S-15** Non-BBOB problems use the selector trained on all 24 functions. The runner refuses a selector trained on
  the problem it is asked to solve.

## Problems, arms, statistics

- **S-14** Robot pushing and rover run without simulator noise, because the study is noiseless. Lunar Lander averages
  50 fixed terrains, also deterministic.
- **S-16 Real-problem arms [confirm].** The proposal says eight without naming them: the seven solver-level arms and
  Vanilla BO.
- **S-17 Added control [confirm].** `vanilla_lbfgsb` (360 runs) is not in the proposal. LIRA in Vanilla BO otherwise
  has no comparator that shares its GP, probe and budget.
- **S-18** The `gabotr` baseline runs the legacy prototype's notebooks, read from git at commit 218b3f8 (`git show 218b3f8:GA-BO-TR/GA_BO_TR_Part1.ipynb`). BO-Arena agents are vendored unmodified but run under BoTorch
  0.17.2, not their pinned 0.18.1 (Python 3.14, which HEBO 0.3.6 does not support). **[confirm]**
- **S-19** Regrets are floored at 1e-8 (COCO's last target), so solved runs tie. A function ties when
  |A12 - 0.5| <= 1e-12. **[confirm]** this tolerance. A12 counts any difference as a win, and BO trajectories are
  chaotic: in the smoke run LIRA chose L-BFGS-B at every iteration, yet scored 3 wins, 0 losses, 3 ties against it,
  because its 10 gradient calls leave L-BFGS-B a slightly smaller budget. Such noise is symmetric, so the tests stay
  valid, but win counts alone mislead. `primary.csv` therefore reports how often LIRA left L-BFGS-B.
- **S-28 G1 is decided from the stake block alone (deviation from the proposal).** The stake test passes when
  p < 0.05/3. Then 3p bounds its Holm-adjusted p in the primary family whatever the two LIRA tests give, so G1 cannot
  depend on runs made weeks later by the method it gates. This is stricter than the proposal's Holm p < 0.05: about
  4 % of p triples pass Holm but fail G1, e.g. p = (0.02, 0.001, 0.9). `primary.csv` may then show a Holm p below
  0.05 for the stake while `G1.json` fails; G1.json decides. The atlas condition uses first-round frozen problems
  only. Every gate is frozen in `gates/<G>.json` once decided (not `null`).
- **S-29 Pilot: go / no-go before the stake (replaces a power estimate).** Stage `pilot` takes, per function, A12 of
  VBS@C against L-BFGS-B over the (problem, seed) cells of first-round frozen problems at the stake's dimension. A cell
  counts as a VBS win only when the room is at least MIN_ROOM = 1e-4, the threshold of `room.csv`: raw gaps let
  rounding errors (room up to 1.7e-9 where L-BFGS-B already solves every box) produce a pass probability of 0.99.
  VBS@C never loses a cell, so every A12 is at least 0.5, the exact Wilcoxon p is 2 / 2^n over the n functions with
  room, and the resampled pass probability is P(Bin(24, q) >= 7), q the share of functions with room. It measures how
  common room is, not an effect size, so it is a go / no-go indicator (`go` when at least 0.8), not a power. The pilot
  refuses to run until every frozen problem has a study of the current version (`frozen.STUDY_VERSION`), and is
  written once. It records the stake runs present (the stake's own arms `vbs` and `lbfgsb_4c`; its L-BFGS-B runs are
  shared with the snapshots). A pilot written after stake runs existed leaves G1 `null`, never failed.
- **S-20 "4C does not close the gap"** is read as: VBS@C still beats L-BFGS-B at 4C, two-sided p < 0.05.
  **[confirm]** A weaker reading would only ask that L-BFGS-B at 4C does not significantly beat VBS@C.
- **S-21 "Not worse than Vanilla BO" (G2)** is read as: not significantly worse. This is absence of evidence, not an
  equivalence test. **[confirm]**
- **S-22 "Skill within strata" (G3)**: mean Spearman correlation inside dimension-by-box-size strata, rank model above
  context model.
- **S-23** "No probe reuse": the solver pays N_p for the probe, ignores it, and starts from uniform points inside the
  remaining budget.
- **S-24 Time matching.** Each solver's budget is C times the ratio of L-BFGS-B's to its own median seconds per
  evaluation. That is approximate: Sobol evaluates in one batch, gets much faster per point at larger budgets, and so
  still uses less time than L-BFGS-B. `runtime.csv` shows the seconds really used (`*_tm` rows). Measure them on an
  otherwise idle machine.
