# Protocol

Design, thresholds and statistics are the proposal's (`docs/reference/proposal_and_prompt.txt`); open choices are in
`scientific_decisions.md`. This page gives the order of work. Every stage resumes where it stopped.

```bash
conda activate lira;  RUN="python -m lira.experiments"
$RUN plan --scale full                    # blocks and run counts
$RUN run  --scale pricing && $RUN price   # G0: measured price of the full plan
```

Full scale needs `--confirm-full` on every `run` and `study`:

| Step | Command (`--scale full`) | Gate |
|---|---|---|
| 1 | `run --block g0` | G0 |
| 2 | `run --block snapshots`, `freeze`, `study`, `pilot`, `train` | |
| 2b | read `room.csv`; if L-BFGS-B leaves no room anywhere, decide before spending on stake (R1) | |
| 3 | `run --block stake`, `analyse` | **G1: stop here if it fails** |
| 4 | `run --block g2`, `analyse` | **G2** |
| 5 | read `signal.csv` and G3 in `gates.json` | **G3: stop here if it fails** |
| 6 | `run --block main` (first LIRA runs) | |
| 7 | `freeze --round 2`, `study`, `train`, then rerun the LIRA arms | |
| 8 | blocks `main`, `d10`, `controls`, `reference`, `long`, `mabbob`, `real` | |
| 9 | `timing`, `run --block main --time-matched`, `analyse` | **G4** |

Step 7: after retraining, stored LIRA runs come from the old selector. Move `results/full/runs/lira*`,
`per_run*` and `vanilla_lira*` aside before step 8, or the runner will keep them.

`analyse` can run at any time. Parts whose runs are missing are printed as NOT AVAILABLE and the gate reads `null`.

`pilot` writes `gates/pilot.json` once, and only when every frozen problem has a current study: a go / no-go for the
stake block (`go`, from the share of functions where VBS@C beats L-BFGS-B by at least 1e-4 on first-round frozen
problems at the stake's dimension; see S-29), and the number of stake runs present at that moment (must be 0, or G1
stays `null`). It also writes `tables/room.csv`, the room L-BFGS-B leaves by dimension and box-size stratum. Run the
stake block only if `go` is true and `room.csv` shows room.

Before any closed-loop LIRA run, read `stage_a_confusion.csv` (written by `analyse` once selectors exist): how often
stage A leaves L-BFGS-B, how often wrongly, and how many boxes that need it are missed, for each delta.

G1 is decided from the stake block alone: VBS@C beats L-BFGS-B at C with p < 0.05/3. Then 3p bounds the stake test's
Holm-adjusted p in the primary family whatever the LIRA tests give, so LIRA cannot decide its own gate. This is
stricter than the proposal's Holm p < 0.05 (S-28).

Each gate is written to `gates/<G>.json` the first time it is decided (not `null`) and is never recomputed: later
`analyse` calls report the frozen decision with its date and commit. Delete the file to decide again.

Every run file stores its design, all evaluations, and for each iteration the box, hyperparameters, chosen solver,
inner evaluations and timings. `results/<scale>/logs` holds versions, commit and failures. Frozen problems store the
posterior itself, so nothing is refitted.
