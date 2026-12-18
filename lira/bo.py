"""Trust-region BO with a pluggable inner solver (Algorithm 1) and all harness arms.

Everything except the inner-solver decision is shared by the arms: initial
design, GP, acquisition (LogEI), box, probe and inner budget.
"""
import math
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import numpy as np

from . import thread_state
from .acquisition import Acquisition
from .features import N_GRAD, context_features, lira_features
from .gp import fit_gp
from .problems import Problem
from .selectors import Exp3
from .solvers import PORTFOLIO, SOLVERS, make_probe, run_solver, virtual_best
from .utils import derive_seed, in_box, lhs_unit


# ── Trust region (TuRBO-1 state machine, Eriksson et al., 2019) ─────────
@dataclass
class TurboState:
    dim: int
    length: float = 0.8
    length_min: float = 0.5 ** 7
    length_max: float = 1.6
    success_tolerance: int = 3                # TuRBO paper; the legacy prototype used 10
    rel_tol: float = 1e-3                     # success threshold, relative to |best|
    successes: int = 0
    failures: int = 0

    @property
    def failure_tolerance(self) -> int:
        return int(math.ceil(max(4.0, float(self.dim))))

    def update(self, y_next: float, y_best: float):
        """Minimisation: success means y_next < y_best - rel_tol * |y_best|."""
        if y_next < y_best - self.rel_tol * abs(y_best):
            self.successes, self.failures = self.successes + 1, 0
        else:
            self.successes, self.failures = 0, self.failures + 1
        if self.successes == self.success_tolerance:
            self.length, self.successes = min(2.0 * self.length, self.length_max), 0
        elif self.failures == self.failure_tolerance:
            self.length, self.failures = self.length / 2.0, 0

    @property
    def restart(self) -> bool:
        return self.length < self.length_min


def trust_region(center: np.ndarray, length: float, ls: np.ndarray):
    """Box with sides L * ls_i / geomean(ls), centred at the incumbent, clipped to [0,1]^d."""
    w = ls / np.exp(np.mean(np.log(ls)))
    return np.clip(center - 0.5 * length * w, 0, 1), np.clip(center + 0.5 * length * w, 0, 1)


# ── Arms ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Arm:
    """One configuration of the harness.

    policy   a solver name, or 'lira', 'per_run', 'hedge', 'vbs'
    selector key of the trained selector for 'lira' and 'per_run': 'forest' or 'tree'
    """
    name: str
    policy: str
    prior: str = "dsp"
    use_tr: bool = True
    budget_factor: int = 1
    selector: Optional[str] = None
    budget_scale: Dict[str, float] = field(default_factory=dict)     # time-matched reruns only


HARNESS_ARMS = {a.name: a for a in [
    # seven solver-level arms
    Arm("lira", "lira", selector="forest"),
    Arm("lbfgsb", "lbfgsb"), Arm("ga", "ga"), Arm("cmaes", "cmaes"), Arm("sobol", "sobol"),
    Arm("memetic", "memetic"), Arm("split", "split"),
    # routing stake
    Arm("vbs", "vbs"), Arm("lbfgsb_4c", "lbfgsb", budget_factor=4),
    # online, per-run, implementation, prior and distillation arms
    Arm("hedge", "hedge"), Arm("lbfgsb_coupled", "lbfgsb_coupled"),
    Arm("per_run", "per_run", selector="forest"),
    Arm("lira_gamma", "lira", prior="gamma", selector="forest"), Arm("lbfgsb_gamma", "lbfgsb", prior="gamma"),
    Arm("lira_tree", "lira", selector="tree"),
    # full-domain arms (no trust region); vanilla_lbfgsb is the matched control of vanilla_lira
    Arm("vanilla_lira", "lira", use_tr=False, selector="forest"), Arm("vanilla_lbfgsb", "lbfgsb", use_tr=False),
    # gate G2: the stake arms under the AdaScale prior; adascale_lbfgsb is also the AdaScale-TuRBO baseline
    Arm("adascale_lbfgsb", "lbfgsb", prior="adascale"), Arm("adascale_vbs", "vbs", prior="adascale"),
    Arm("adascale_lbfgsb_4c", "lbfgsb", prior="adascale", budget_factor=4),
]}


def time_matched(arm: Arm, sec_per_eval: Dict[str, float]) -> Arm:
    """Scale each solver's budget so it costs the seconds L-BFGS-B needs for C evaluations."""
    ref = sec_per_eval["lbfgsb"]
    return replace(arm, name=arm.name + "_tm", budget_scale={s: ref / t for s, t in sec_per_eval.items()})


# ── The loop ────────────────────────────────────────────────────────────
def n_init(d: int) -> int:
    return max(5, d)                                          # the legacy prototype's rule


def initial_design(problem: Problem, seed: int) -> np.ndarray:
    """Shared by every method on the same problem and seed."""
    return lhs_unit(n_init(problem.dim), problem.dim, np.random.RandomState(derive_seed(problem.key, seed, "design")))


def run_bo(problem: Problem, arm: Arm, seed: int, budget: int, inner_budget: int = 2000, n_probe: int = 256,
           selector=None, rel_tol: float = 1e-3, verbose: bool = False) -> Dict:
    """Minimise `problem` with `budget` evaluations.  Returns arrays and metadata."""
    if arm.policy in ("lira", "per_run"):
        if selector is None:
            raise ValueError(f"arm {arm.name!r} needs a trained selector")
        if problem.unit in selector.units:
            raise ValueError(f"selector was trained on {problem.unit}: leakage")
    d, C = problem.dim, inner_budget * arm.budget_factor
    key = (problem.key, seed)
    Z = initial_design(problem, seed)[:budget]
    y = np.array([problem(z) for z in Z])
    start, state = 0, TurboState(d, rel_tol=rel_tol)          # the current trust region owns Z[start:]
    hedge = Exp3(budget - len(y), derive_seed(*key, arm.name, "hedge")) if arm.policy == "hedge" else None
    fixed_choice = None                                       # per-run selector
    log: Dict[str, List] = {k: [] for k in (
        "start", "n", "length", "lo", "hi", "ls", "noise", "mean", "choice", "logei_probe", "logei", "evals",
        "t_fit", "t_probe", "t_features", "t_solve", "restart")}
    feats: List[Dict] = []
    t0 = time.time()

    while len(y) < budget:
        t, X, Y = len(y), Z[start:], y[start:]
        # line 1: surrogate
        tic = time.perf_counter()
        gp = fit_gp(X, Y, arm.prior, state.length if arm.use_tr else 1.0, derive_seed(*key, "fit", t))
        acq = Acquisition(gp, "logei")
        t_fit = time.perf_counter() - tic
        # line 2: box
        lo, hi = (trust_region(X[int(np.argmin(Y))], state.length, gp.ls) if arm.use_tr
                  else (np.zeros(d), np.ones(d)))
        # lines 3-4: probe, shared by every arm in the same state
        tic = time.perf_counter()
        probe = make_probe(acq, lo, hi, n_probe, derive_seed(*key, "probe", t))
        t_probe = time.perf_counter() - tic
        # lines 5-8: choose the solver
        tic = time.perf_counter()
        extra, f = 0, {}
        if arm.policy == "lira" or (arm.policy == "per_run" and fixed_choice is None):
            f = lira_features(acq, probe, lo, hi, seed=0)
            extra = N_GRAD
            choice = selector.route(f, d, C - n_probe - N_GRAD)
            if arm.policy == "per_run":
                fixed_choice = choice
        elif arm.policy == "per_run":
            choice = fixed_choice
        elif hedge is not None:
            choice = hedge.choose()
        else:
            choice = arm.policy
        t_feat = time.perf_counter() - tic
        # line 9: maximise
        tic = time.perf_counter()
        s = derive_seed(*key, "solver", t)
        if choice == "vbs":
            runs = virtual_best(acq, lo, hi, probe, C, s)
            choice = max(runs, key=lambda m: runs[m].best()[1])
            (x, v), evals = runs[choice].best(), n_probe + sum(o.used - n_probe for o in runs.values())
        else:
            b = C if not arm.budget_scale else max(n_probe + N_GRAD + 1, int(C * arm.budget_scale.get(choice, 1.0)))
            o = run_solver(choice, acq, lo, hi, probe, b, s, extra)
            (x, v), evals = o.best(), o.used
        t_solve = time.perf_counter() - tic
        v_probe = float(probe.logei[:n_probe].max())
        if hedge is not None:
            hedge.update(v_probe, v)
        # lines 10-11: evaluate f, update the trust region
        y_next = problem(x)
        y_best = float(Y.min())
        for k, val in zip(log, (start, t, state.length if arm.use_tr else 1.0, lo, hi, gp.ls, gp.noise, gp.mean,
                                choice, v_probe, v, evals, t_fit, t_probe, t_feat, t_solve, False)):
            log[k].append(val)
        feats.append({**f, **context_features(lo, hi, gp.ls, state.length if arm.use_tr else 1.0,
                                              int(in_box(X, lo, hi).sum()), d, t / budget)} if f else {})
        Z, y = np.vstack([Z, x]), np.append(y, y_next)
        if arm.use_tr:
            state.update(y_next, y_best)
            if state.restart and len(y) < budget:             # TuRBO: forget the region's data, new design
                log["restart"][-1] = True
                rng = np.random.RandomState(derive_seed(*key, "restart", len(y)))
                new = lhs_unit(n_init(d), d, rng)[:budget - len(y)]
                start, state = len(y), TurboState(d, rel_tol=rel_tol)
                Z, y = np.vstack([Z, new]), np.append(y, [problem(z) for z in new])
        if verbose and len(y) % 10 == 0:
            print(f"  [{len(y):4d}/{budget}] best={y.min():.6g} L={state.length:.4f} solver={choice}")

    run = {"Z": Z, "y": y, **{f"it_{k}": np.array(v) for k, v in log.items()}}
    run["meta"] = run_meta(problem, arm.name, seed, budget, time.time() - t0,
                           inner_budget=inner_budget, n_probe=n_probe, prior=arm.prior, rel_tol=rel_tol,
                           features=feats if any(feats) else [])
    return run


def run_meta(problem: Problem, arm: str, seed: int, budget: int, seconds: float, **extra) -> Dict:
    return {"run_id": run_id(arm, problem.key, seed, budget), "arm": arm, "problem": problem.key, "unit": problem.unit,
            "group": problem.meta.get("group"), "suite": problem.meta.get("suite"), "dim": problem.dim,
            "instance": problem.meta.get("instance", 0), "seed": seed, "budget": budget, "f_opt": problem.f_opt,
            "seconds": seconds, "threads": thread_state(), **extra}


def run_id(arm: str, problem_key: str, seed: int, budget: int) -> str:
    safe = problem_key.replace(":", "-").replace("=", "").replace(",", "-")
    return f"{arm}__{safe}__s{seed}__b{budget}"
