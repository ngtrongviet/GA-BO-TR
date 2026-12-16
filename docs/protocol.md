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
| 2 | `run --block snapshots`, `freeze`, `study`, `train` | |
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

Every run file stores its design, all evaluations, and for each iteration the box, hyperparameters, chosen solver,
inner evaluations and timings. `results/<scale>/logs` holds versions, commit and failures. Frozen problems store the
posterior itself, so nothing is refitted.
