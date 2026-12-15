# Third-party code

| Folder | Source | Version | Licence | Changes |
|---|---|---|---|---|
| `bo_arena/` | https://github.com/bo-arena/bo-arena | 1.0.0, commit `1728abf18697cccd7b2fca616c94c62cd95f87c6` | Apache-2.0 | `turbo.py`, `vanilla_bo.py`, `ask_tell_agent.py`, `dataset.py`, `miscellaneous.py` are unmodified copies. The `agents/` and `utils/` package `__init__.py` files are empty, so JAX and the other agents are not imported. Runs under BoTorch 0.17.2, not the 0.18.1 that BO-Arena pins (it needs Python 3.14, which HEBO 0.3.6 does not support). |
| `ebo/` | https://github.com/zi-w/Ensemble-Bayesian-Optimization | commit `4e6f9ed04833cc2e21b5906b1181bc067298f914` | MIT | `robot.py` is a Python 3 port of the rover and robot-pushing functions. GUI code removed and the simulator noise switched off (see `docs/scientific_decisions.md`, S-14). |
