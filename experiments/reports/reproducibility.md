# Reproducibility

## What every result records
Each task JSON (`experiments/raw/<exp>/results/*.json`) and each frozen problem carries
`provenance`: git commit and dirty flag, package versions (torch, botorch, gpytorch, numpy,
scipy, sklearn, cma, ioh), Python, platform, device, thread count, timestamps; plus the task's
seeds, wall/CPU time, peak RSS and acquisition value/gradient evaluation counts.
`manifest.json` stores the config and its hash; `tasks.json` freezes the task list;
`sessions.jsonl` logs every launch/resume.

## Determinism
* All randomness derives from `derive_seed(base, *keys)` (SHA-256 → 31 bit) — independent of
  process scheduling, worker count and task order.
* Same machine + same versions → bitwise identical solver runs (tested).
* Frozen problems are rebuilt from stored hyper-parameters (no refit) and validated against
  65 stored checksum points (|ΔLogEI| < 1e-9); results whose validation fails are flagged.
* Across machines/BLAS/devices, GP posteriors differ at ~1e-15 relative; solvers that branch on
  comparisons (all of them) can then diverge after many iterations.  Compare distributions, not
  trajectories, across machines (this is also why legacy CUDA runs are not reproduced bitwise, D-L2).

## Known environment differences from the legacy results
Legacy: Windows, Python 3.11.9, torch 2.3.1+cu121 (GPU), NumPy 1.26, pycma 3.2.2.
LIRA development: Linux/WSL2, Python 3.12, torch 2.15 CPU, NumPy 2, pycma 4.6.0 (D-13).

## Commands
See `docs/implementation_log.md` → "How to reproduce the pilot".  Set `LIRA_DATA_ROOT` to place
raw data elsewhere; worker count does not affect results.
