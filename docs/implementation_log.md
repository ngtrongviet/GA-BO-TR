# Implementation log

## 2026-12-18: fixes from the second review (section 8)

- B3b: the pilot counted rounding errors as room (pass probability 0.99 where L-BFGS-B solves every box). A cell now
  counts as a VBS win only with room >= 1e-4. The number is a go / no-go indicator, not a power (S-29); the file is
  `gates/pilot.json`. The pilot refuses to run until every frozen problem has a study of `STUDY_VERSION` 2.
- G1 stays `null` (not failed, not frozen) when the pilot was written after stake runs; S-28 recorded as a deviation.
- Proposition 3 restated with eps = SUCCESS_GAP and the Boltzmann-ordered starts (S-27). Note: after the first 10
  starts L-BFGS-B climbs from the remaining probe points in Boltzmann order, not from uniform points, so the
  review's m = N - 10 uniform climbs does not describe the code; the bound is stated for uniform starts and its
  error is what the census measures.
- New table `stage_a_confusion.csv` (leave, false leave, caught, missed, AUC per delta, first-round problems).
- CMA-ES: CMA_TOL_SIDE 1e-6 -> 1e-4; docs say restarts come almost only from the step rule. Proposition 1 test:
  arctan replaced by v + tanh(v), which does not merge distinct LogEI values near -3e6; max_step bound 10.
- B13: thread variables are set, not defaulted; `lira.pin_threads()` (threadpoolctl and torch) runs in every run
  and study task; every run's meta stores `threads`.
- To do before G1: rerun `study` on all frozen problems (study version 2), then `pilot`.

## 2026-12-17: fixes from the external review, sections 3.1 and 3.2

- B1: G1 is decided from the stake block alone (p < 0.05/3, S-28); gates are frozen in `results/<scale>/gates/`.
- B3: new stage `pilot` (after `study`, before the stake block) fixes G1's power from first-round frozen problems
  and writes `tables/room.csv` (S-29).
- CMA-ES: pycma's BoundTransform replaces clip-and-tell (S-25); comparison-based restarts make IPOP real (S-26).
  Frozen studies made before this change hold the old CMA-ES and must be recomputed.
- A1: derived stage A calibrates E[(1 - v*)^k | basin share] per k instead of plugging in E[v*] (S-27).
- Tests: 135 passed. Stored smoke results predate these changes; rerun the smoke pipeline from scratch.

## Status, 2026-12-15 (end of day)

No full-scale experiment was started.

**2026-12-15, at the researcher's request:** the legacy prototype's folder was deleted (all 30 files remain in git at
commit `218b3f8`), and LIRA's contents moved from `LIRA/` to the repository root. The `gabotr` baseline reads its two
notebooks from that commit (`lira/baselines.py`, `LEGACY_COMMIT`).

| Part | State |
|---|---|
| Code (`lira/`), docs, README, notebook | complete |
| Tests | **133 passed**, one run of the whole suite (`pytest`, 100 s) |
| Smoke pipeline | every stage and block from scratch, no failures; snapshot round 2 also run; notebook executes |
| Pricing (G0) | `run --scale pricing` done, no failures; `price` output in `results/price_full.txt` |

### Smoke findings (software checks, not results: d = 5, 6 functions, C = 600, 2 seeds)
- Budget accounting holds everywhere (`evals_per_it`: 600, 2,400 for 4C, 2,016 for VBS).
- Rubber Ruler: LIRA's predictions changed by exactly 0 under every increasing map. The all-ELA selector's predicted
  gaps moved by 0.04 to 0.12 on average.
- 2x2 design: the GA made identical choices under EI and LogEI on all 48 tie-free problems (the negative control
  holds). L-BFGS-B's mean gap was 0.04 under EI and about 2e-10 under LogEI.
- L-BFGS-B was the best solver on every frozen problem, so the SBS-to-VBS room was 4e-13. LIRA then always routes to
  L-BFGS-B and G1 and G4 fail, as they should. Whether this holds at d = 10 and 20 is exactly what G1 tests.
- LIRA's "3 wins, 0 losses" against L-BFGS-B came from chaotic trajectories, not from routing (S-19).
  `primary.csv` now shows how often LIRA left L-BFGS-B.
- Estimated miss rate (1-v)^k matched observed uniform misses at k = 1, 2, 5, 10 (Figure 4b).

### Price of the full plan (G0)
One run per arm and dimension at full settings on f15, measured under 8-worker load on this laptop:

| block | core-hours |
|---|---|
| g0 | 23 |
| g2 (about 45% duplicates runs of main and d10) | 145 |
| main | 246 |
| d10 | 369 |
| controls | 15 |
| reference | under 1 |
| long (scaled by evaluations squared) | 187 |
| mabbob | 86 |
| real (2 h per run, assumed) | 640 |

Snapshots (26 h) and stake (89 h) are contained in other blocks. The frozen studies at full settings took 14 to 16 s
per problem (d = 5, 10, 20), so about 10 to 30 core-hours for 2,400. **Total about 1,700 core-hours, against 5,200 in
the proposal.** That is about 9 days with 8 workers here, and 38% of it is the assumed real-problem block. The G1
slice (snapshots, studies, stake) is about 130 core-hours, about 16 h with 8 workers.
Seconds per run at d = 10: Sobol 42, GA 48, L-BFGS-B 150, LIRA 150, VBS 212, qLogEI decoupled 149, qLogEI coupled
274, TuRBO-1 493, Vanilla BO 506, L-BFGS-B at 4C 531, HEBO 591.

### Next
1. The researcher confirms the **[confirm]** items in `scientific_decisions.md`.
2. With approval: G0 (`run --scale full --block g0 --confirm-full`), then the G1 slice (`docs/protocol.md`).

## Fixed on 2026-12-15
- **Runner hang.** Running out of memory killed workers (TuRBO-1 holds about 1.5 GB for its 5,000 joint
  candidates), and `multiprocessing.Pool` then waited forever. The runner now detects killed workers, retries their
  tasks with half the workers, records a task as failed after its second kill with one worker, and runs TuRBO-1 with
  as many workers as free memory allows (tested by killing workers on purpose).
- **Time matching** now includes memetic and split.
- **Basin share.** The chain-cutting constant went from 2 to 1.5 after a pilot on 480 boxes (S-07). The old value
  carried almost no information at d = 20.
- **nbc features.** The best point got the largest nearest-better distance; pflacco uses its nearest-neighbour
  distance. All five features now equal pflacco's on ranks.
- **Closed gap.** It was computed from differences near 1e-13, so G4's "closes 30%" passed on rounding error. Below
  a mean room of 1e-4 it is now undefined, and G4 fails.
- **Tests that were wrong, not the code:** the power test drew a pilot with a non-zero mean; the ELA negative control
  watched a feature that hardly moves; two thresholds (distance correlation, function balance) were guesses.

## Fixed on 2026-12-14
- `split` lost up to 3 evaluations to integer division.
- `log_h` lost digits in its gradient terms near u = -1e6; it uses the asymptotic series below -1e3.

## Speed
On this laptop (Core Ultra 5 225H) each process runs several times slower with 8 to 10 workers than alone. Price the
plan from runs made under the load you will use.

## Environment
Conda environment `lira` (Python 3.11) from `environment.yml`; it replaced the earlier uv `.venv` on 2026-12-16.
hebo, GPy, pflacco, sparse-ho and LassoBench are installed with `--no-deps` from `requirements-nodeps.txt`. Versions: `python -m lira.experiments env`.
