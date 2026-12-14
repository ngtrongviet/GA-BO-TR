# Implementation log

## Status, 2026-12-15

Nothing is committed. Legacy `GA-BO-TR/` is untouched. No full-scale experiment was started.

| Part | State |
|---|---|
| Code (`lira/`) | complete |
| Tests | gp/acquisition, solvers, features/selectors, stats, bo, frozen/pipeline pass in separate runs; one run of the whole suite is still due |
| Smoke pipeline | rerun from scratch with the current code, in progress (`results/smoke.log`) |
| Docs, README, notebook | written; the notebook has not been executed |

### Next
1. Check the smoke results: `gates.json`, every table, every figure. Execute the notebook.
2. `run --scale pricing`, then `price` (G0: cost of the full plan).
3. Exercise snapshot round 2 (`freeze --round 2`).
4. One run of the whole test suite.

## Fixed on 2026-12-15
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
`.venv` (Python 3.11, built with uv). uv was installed with `pip install --user --break-system-packages`.
sparse-ho and LassoBench were installed with `--no-deps`. Versions: `python -m lira.experiments env`.
