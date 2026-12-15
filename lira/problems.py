"""Benchmark problems behind one container: minimise f over [0,1]^d."""
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

THIRD_PARTY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party")

# Standard BBOB function groups.
BBOB_GROUPS = {"separable": range(1, 6), "moderate": range(6, 10), "ill-conditioned": range(10, 15),
               "multimodal": range(15, 20), "weak-structure": range(20, 25)}
REAL_PROBLEMS = ("lunar", "push", "rover", "lasso")


@dataclass
class Problem:
    """A minimisation problem.  `key` rebuilds it: make_problem(key)."""
    key: str
    dim: int
    lo: np.ndarray
    hi: np.ndarray
    func: Callable[[np.ndarray], float]      # native coordinates, minimised
    unit: str                                # statistical unit, e.g. "f15"
    f_opt: Optional[float] = None            # None when the optimum is unknown
    meta: dict = field(default_factory=dict)

    def __call__(self, z: np.ndarray) -> float:
        z = np.clip(np.asarray(z, float), 0.0, 1.0)
        return float(self.func(self.lo + z * (self.hi - self.lo)))


def bbob_group(fid: int) -> str:
    return next(g for g, r in BBOB_GROUPS.items() if fid in r)


def make_problem(key: str) -> Problem:
    """'bbob:f=15,i=1,d=10', 'mabbob:i=3,d=10', 'lunar', 'push', 'rover', 'lasso', 'sphere:d=5'."""
    name, _, arg = key.partition(":")
    kw = {k: int(v) for k, v in (p.split("=") for p in arg.split(",") if p)}
    return {"bbob": _bbob, "mabbob": _mabbob, "lunar": _lunar, "push": _push, "rover": _rover,
            "lasso": _lasso, "sphere": _sphere}[name](key, **kw)


# ── Synthetic suites ────────────────────────────────────────────────────
def _from_ioh(key, p, d, unit, meta):
    lo, hi = np.asarray(p.bounds.lb, float), np.asarray(p.bounds.ub, float)
    return Problem(key, d, lo, hi, lambda x, _p=p: float(_p(x.tolist())), unit, float(p.optimum.y), meta)


def _bbob(key, f, i, d):
    import ioh
    p = ioh.get_problem(f, instance=i, dimension=d, problem_class=ioh.ProblemClass.BBOB)
    return _from_ioh(key, p, d, f"f{f:02d}", {"suite": "bbob", "fid": f, "instance": i, "group": bbob_group(f)})


def _mabbob(key, i, d):
    import ioh
    p = ioh.problem.ManyAffine(i, d)
    # Each MA-BBOB instance is its own statistical unit.
    return _from_ioh(key, p, d, f"ma{i:02d}-d{d}", {"suite": "mabbob", "instance": i, "group": "mabbob"})


def _sphere(key, d):
    c = np.linspace(0.3, 0.7, d)
    return Problem(key, d, np.zeros(d), np.ones(d), lambda x: float(np.sum((x - c) ** 2)), "sphere", 0.0,
                   {"suite": "toy", "group": "toy"})


# ── Real problems (zero-shot: never used for training) ──────────────────
def _lunar_policy(w: np.ndarray, s: np.ndarray) -> int:
    """The 12-parameter heuristic controller of Eriksson et al. (2019)."""
    angle_targ = s[0] * w[0] + s[2] * w[1]
    angle_targ = min(max(angle_targ, -w[2]), w[2])
    hover_targ = w[3] * np.abs(s[0])
    angle_todo = (angle_targ - s[4]) * w[4] - s[5] * w[5]
    hover_todo = (hover_targ - s[1]) * w[6] - s[3] * w[7]
    if s[6] or s[7]:
        angle_todo = w[8]
        hover_todo = -s[3] * w[9]
    if hover_todo > np.abs(angle_todo) and hover_todo > w[10]:
        return 2
    if angle_todo < -w[11]:
        return 3
    if angle_todo > w[11]:
        return 1
    return 0


def _lunar(key, terrains=50):
    import gymnasium as gym
    import gymnasium.envs.box2d.lunar_lander as ll
    ll.INITIAL_RANDOM = 1500.0                 # as in the TuRBO paper's code (default 1000)
    env = gym.make("LunarLander-v3")

    def f(w):
        total = 0.0
        for seed in range(terrains):           # the same terrains for every call
            s, _ = env.reset(seed=seed)
            done = False
            while not done:                    # TimeLimit truncates at 1000 steps
                s, r, term, trunc, _ = env.step(_lunar_policy(w, s))
                total += r
                done = term or trunc
        return -total / terrains

    return Problem(key, 12, np.zeros(12), np.full(12, 2.0), f, "lunar", None, {"suite": "real", "group": "real"})


def _robot():
    path = os.path.join(THIRD_PARTY, "ebo")
    if path not in sys.path:
        sys.path.insert(0, path)
    import robot
    return robot


def _push(key):
    r = _robot()
    return Problem(key, 14, r.PUSH_LO, r.PUSH_HI, lambda x: -r.push_reward(x), "push", None,
                   {"suite": "real", "group": "real"})


def _rover(key):
    r = _robot()
    return Problem(key, 60, np.zeros(60), np.ones(60), lambda x: -r.rover_reward(x), "rover", None,
                   {"suite": "real", "group": "real"})


def _lasso(key):
    from LassoBench.LassoBench import SyntheticBenchmark
    b = SyntheticBenchmark(pick_bench="synt_simple")
    d = int(b.n_features)
    return Problem(key, d, -np.ones(d), np.ones(d), lambda x: float(b.evaluate(np.asarray(x, float))), "lasso",
                   None, {"suite": "real", "group": "real"})
