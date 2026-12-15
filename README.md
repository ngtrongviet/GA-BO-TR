# LIRA

Landscape-aware choice of the inner solver in trust-region Bayesian optimization. At each iteration LIRA probes the
acquisition inside the trust region, reads its landscape, and gives the inner problem to L-BFGS-B, a GA, CMA-ES or
Sobol search.

## Setup (Python 3.11, CPU)

```bash
cd GA-BO-TR          # the repository root
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps https://github.com/QB3/sparse-ho/archive/master.zip
uv pip install --python .venv/bin/python --no-deps "git+https://github.com/ksehic/LassoBench@cb9702e87c07b83e4c175ab88155ad8272edea0c"
.venv/bin/python -m pytest
```

## Run

```bash
for s in "run --block snapshots" freeze study train timing run analyse; do
  .venv/bin/python -m lira.experiments $s --scale smoke --workers 8 || break
done
```

Tables, gates and figures land in `results/smoke/`. The smoke scale checks the software; its numbers are not results.
Full-scale order and gates: `docs/protocol.md`.

## Read the code in this order

| File | Content |
|---|---|
| `lira/gp.py`, `acquisition.py` | posterior, EI, LogEI, budgeted oracle |
| `lira/solvers.py` | probe and inner solvers |
| `lira/features.py`, `selectors.py` | landscape features, two-stage router, EXP3 |
| `lira/bo.py` | trust region, Algorithm 1, all harness arms |
| `lira/baselines.py`, `problems.py` | outer baselines, benchmark problems |
| `lira/frozen.py` | study of one frozen inner problem |
| `lira/stats.py`, `experiments.py`, `analysis.py`, `figures.py` | statistics, runner, tables and gates, figures |

Docs: `docs/research_mapping.md` (proposal to code), `docs/scientific_decisions.md` (open choices),
`docs/implementation_log.md` (status).
