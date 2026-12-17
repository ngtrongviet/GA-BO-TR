# LIRA

**L**andscape-aware **I**nner-solver choice for trust-**R**egion Bayesian optimization (BO).

Each BO iteration has an inner problem: maximize the acquisition inside the trust region. Most software fixes one
solver for it. LIRA probes the acquisition with a few cheap evaluations, reads the shape of its landscape, and hands
the inner problem to the solver that suits it: L-BFGS-B, a genetic algorithm, CMA-ES or Sobol search.

## Setup

The code runs on CPU with Python 3.11. The environment is managed with conda.

```bash
conda env create -f environment.yml          # Python 3.11 + the pins in requirements.txt
conda activate lira
pip install --no-deps -r requirements-nodeps.txt
python -m pytest                             # check the install
```

`requirements-nodeps.txt` holds hebo, GPy, pflacco, sparse-ho and LassoBench (d = 60). They are installed without their
declared dependencies, which clash with the pins: pflacco asks for SciPy 1.10, while LIRA needs SciPy 1.13 for BoTorch's
decoupled L-BFGS-B (`docs/scientific_decisions.md`, L-5), and the one GPy that fits the pins declares a `paramz`
version that does not exist. What they actually need is listed in `requirements.txt`.

After changing `requirements.txt`, update the environment with `conda env update -f environment.yml`.
To start over: `conda env remove -n lira`.

## Run

All stages go through one entry point, `python -m lira.experiments <stage> --scale <smoke|pricing|full>`.
The smoke scale runs the whole pipeline in minutes:

```bash
# bash
for s in "run --block snapshots" freeze study pilot train timing run analyse; do
  python -m lira.experiments $s --scale smoke --workers 8 || break
done
```

```powershell
# PowerShell
foreach ($s in "run --block snapshots", "freeze", "study", "pilot", "train", "timing", "run", "analyse") {
  python -m lira.experiments $s.Split(" ") --scale smoke --workers 8; if (-not $?) { break }
}
```

Tables, gates and figures land in `results/smoke/`; decided gates are frozen in `results/smoke/gates/`. The smoke scale tests the software only; its numbers are not
results. The full-scale order of work and its gates (G0 to G4) are in `docs/protocol.md`.

Other stages: `plan` (blocks and run counts), `price` (measured cost of the full plan), `env` (versions and commit).
Every stage resumes where it stopped.

## Repository layout

| Path             | Content                                                           |
| ---------------- | ----------------------------------------------------------------- |
| `lira/`        | the method, the baselines and the experiment runner               |
| `tests/`       | unit tests (`python -m pytest`)                                 |
| `studies/`     | one-off pilot studies                                             |
| `notebooks/`   | exploration of stored results                                     |
| `docs/`        | protocol, design decisions, implementation log, proposal          |
| `third_party/` | vendored BO-Arena agents and the EBO robot problem, with licences |
| `results/`     | output of every run (not in git)                                  |

## Reading the code

Read `lira/` in this order:

| File                                                              | Content                                       |
| ----------------------------------------------------------------- | --------------------------------------------- |
| `gp.py`, `acquisition.py`                                     | GP posterior, EI, LogEI, budgeted oracle      |
| `solvers.py`                                                    | landscape probe and inner solvers             |
| `features.py`, `selectors.py`                                 | landscape features, two-stage router, EXP3    |
| `bo.py`                                                         | trust region, Algorithm 1, all harness arms   |
| `baselines.py`, `problems.py`                                 | outer baselines, benchmark problems           |
| `frozen.py`                                                     | study of one frozen inner problem             |
| `stats.py`, `experiments.py`, `analysis.py`, `figures.py` | statistics, runner, tables and gates, figures |

## Documentation

- `docs/protocol.md`: order of work at full scale, and the gates.
- `docs/research_mapping.md`: where each part of the proposal lives in the code.
- `docs/scientific_decisions.md`: open choices and how they were settled.
- `docs/implementation_log.md`: status and history.
- `docs/reference/proposal_and_prompt.txt`: the research proposal.

Some baselines read code from git commit `218b3f8`, so clone with the full git history.
