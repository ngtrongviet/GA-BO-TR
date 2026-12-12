"""Trust-region BO outer loop with a pluggable inner acquisition solver.

Outer loop = legacy GA_BO_TR with gamma = 0 (pure acquisition, no diversity
term) and the inner optimiser replaced by an *inner policy*:

    1  fit GP on all data (legacy model; seeded)
    2  TR box around the incumbent (anisotropic, legacy TuRBO state machine)
    3  acquisition (analytic EI or LogEI) + budgeted oracle on the TR
    4  shared seed points (incumbent + best archive points inside the TR) -> oracle
    5  shared Sobol probe of size P -> oracle (+ landscape features if needed)
    6  policy chooses an inner solver (fixed / LIRA router / hybrid ...)
    7  solver spends the remaining budget; x_next = best point ever evaluated
    8  evaluate objective, update TuRBO state, legacy restart rule
    9  log everything; optionally freeze the inner problem of step 3-5

Every method compared in closed loop uses the same steps 1-5 and the same total
inner budget B; they differ only in step 6 (docs D-10).

Legacy semantics kept on purpose (docs D-11): restarts keep the archive, add
n_init // 2 LHS points and re-centre at the global incumbent; the initial design
uses ``RandomState(seed)`` LHS, so it is identical to the legacy BBOB runs.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np

from lira.bo.benchmark import Problem
from lira.bo.design import lhs_unit
from lira.bo.state import TurboState, trust_region_unit, update_turbo_state
from lira.landscape.features import compute_features
from lira.landscape.probing import Probe, run_probe
from lira.solvers.base import AcquisitionOracle, SolverResult, make_solver
from lira.surrogate.acquisitions import make_acquisition
from lira.surrogate.gp import FittedGP, GPConfig, fit_gp
from lira.utils.seeds import derive_seed


@dataclass
class TRBOConfig:
    acquisition: str = "logei"
    budget_multiplier: int = 20            # total objective evaluations = budget_multiplier * d (legacy BBOB protocol)
    n_init: int | None = None              # default max(5, d) (legacy)
    tr_length_init: float = 0.8
    tr_length_min: float = 0.5**7
    tr_length_max: float = 1.6
    tr_success_tolerance: int = 10
    tr_anisotropic: bool = True
    inner_budget: int = 2000               # acquisition evaluations per inner problem (legacy GA used ~2080)
    grad_cost: float = 0.0
    n_seed_points: int = 5
    probe_size: int = 256
    device: str = "cpu"
    gp: dict[str, Any] = field(default_factory=dict)
    capture_every: int = 0                 # 0 = no capture
    capture_first: int = 1                 # first outer iteration eligible for capture

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InnerContext:
    t: int
    fitted: FittedGP
    oracle: AcquisitionOracle
    probe: Probe | None
    landscape: dict[str, float] | None
    context: dict[str, float]


@dataclass
class Decision:
    solver: str
    params: dict[str, Any] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)


class InnerPolicy(Protocol):
    name: str
    needs_features: bool

    def choose(self, ctx: InnerContext) -> Decision: ...


@dataclass
class FixedPolicy:
    solver: str
    params: dict[str, Any] = field(default_factory=dict)
    name: str = ""
    needs_features: bool = False

    def __post_init__(self) -> None:
        self.name = self.name or f"fixed:{self.solver}"

    def choose(self, ctx: InnerContext) -> Decision:
        return Decision(self.solver, dict(self.params))


def context_features(*, dim: int, tr_length: float, tr_lower: np.ndarray, tr_upper: np.ndarray, iter_frac: float,
                     n_train: int, hyperparameters: dict[str, Any], n_restarts: int, failure_counter: int,
                     success_counter: int, gp_fit_ok: bool) -> dict[str, float]:
    """Ordinary TR-BO context available without any extra acquisition evaluation.

    Shared by the closed loop and by frozen-problem capture so that offline
    selectors and the online router see identically defined context features.
    The acquisition type is appended separately (``is_logei``) at use time.
    """
    ell = np.asarray(hyperparameters["lengthscale"], dtype=float)
    widths = np.maximum(np.asarray(tr_upper) - np.asarray(tr_lower), 1e-300)
    return {
        "dim": float(dim),
        "log2_tr_length": float(math.log2(tr_length)),
        "log_tr_volume_per_dim": float(np.mean(np.log(widths))),
        "iter_frac": float(iter_frac),
        "n_train": float(n_train),
        "log_mean_lengthscale": float(np.log(np.mean(ell))),
        "lengthscale_anisotropy": float(np.log(np.max(ell) / np.min(ell))),
        "log_outputscale": float(np.log(hyperparameters["outputscale"])),
        "log_noise": float(np.log(hyperparameters["noise"])),
        "n_restarts": float(n_restarts),
        "failure_counter": float(failure_counter),
        "success_counter": float(success_counter),
        "gp_fit_ok": float(gp_fit_ok),
    }


CONTEXT_FEATURE_NAMES: tuple[str, ...] = (
    "dim", "log2_tr_length", "log_tr_volume_per_dim", "iter_frac", "n_train", "log_mean_lengthscale",
    "lengthscale_anisotropy", "log_outputscale", "log_noise", "n_restarts", "failure_counter", "success_counter",
    "gp_fit_ok", "is_logei",
)


def seed_points_in_tr(X: np.ndarray, y: np.ndarray, lo: np.ndarray, hi: np.ndarray, k: int) -> np.ndarray:
    """Incumbent first, then the best other archive points that lie inside the TR."""
    inside = np.all((X >= lo - 1e-12) & (X <= hi + 1e-12), axis=1)
    idx = [i for i in np.argsort(y, kind="stable") if inside[i]][:k]
    return np.clip(X[idx], lo, hi) if idx else np.zeros((0, X.shape[1]))


class TRBO:
    def __init__(self, problem: Problem, policy: InnerPolicy, config: TRBOConfig, seed: int,
                 capture_sink: Any | None = None, provenance: dict[str, Any] | None = None,
                 logger: Any | None = None):
        self.problem = problem
        self.policy = policy
        self.cfg = config
        self.seed = int(seed)
        self.capture_sink = capture_sink
        self.provenance = provenance or {}
        self.logger = logger
        self.gp_cfg = GPConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in config.gp.items()})

    def _new_state(self) -> TurboState:
        c = self.cfg
        return TurboState(dim=self.problem.dim, length=c.tr_length_init, length_min=c.tr_length_min,
                          length_max=c.tr_length_max, success_tolerance=c.tr_success_tolerance)

    def run(self) -> dict[str, Any]:
        from lira.datasets.frozen_problem import capture

        p, c = self.problem, self.cfg
        d = p.dim
        n_init = c.n_init or max(5, d)
        n_total = c.budget_multiplier * d
        n_iter = max(5, n_total - n_init)
        rng = np.random.RandomState(self.seed)   # legacy-compatible design stream
        t_start = time.perf_counter()

        X = lhs_unit(n_init, d, rng)
        y = p.batch(X)
        best = [float(y.min())]
        state = self._new_state()
        state.best_value = float(y.min())
        n_restarts = 0
        iters: list[dict[str, Any]] = []
        n_fit_fail = 0
        t = 0
        while len(best) - 1 < n_iter:
            it_t0 = time.perf_counter()
            fitted = fit_gp(X, y, self.gp_cfg, device=c.device, seed=derive_seed(self.seed, "gp", t))
            n_fit_fail += fitted.fit_status != "ok"
            y_best_prev = float(y.min())
            center = X[int(np.argmin(y))]
            lo, hi = trust_region_unit(center, state.length, fitted.lengthscales() if c.tr_anisotropic else None)
            acq = make_acquisition(fitted, c.acquisition)
            oracle = AcquisitionOracle(acq, lo, hi, c.inner_budget, grad_cost=c.grad_cost)
            seeds = seed_points_in_tr(X, y, lo, hi, c.n_seed_points)
            ctx_feats = context_features(dim=d, tr_length=state.length, tr_lower=lo, tr_upper=hi,
                                         iter_frac=(len(best) - 1) / n_iter, n_train=len(y),
                                         hyperparameters=fitted.hyperparameters, n_restarts=n_restarts,
                                         failure_counter=state.failure_counter,
                                         success_counter=state.success_counter, gp_fit_ok=fitted.fit_status == "ok")

            if c.capture_every and self.capture_sink is not None and t >= c.capture_first and \
                    (t - c.capture_first) % c.capture_every == 0:
                fp = capture(fitted=fitted, problem_spec=p.spec, generator=p.generator,
                             function_group=p.meta["function_group"], outer_seed=self.seed, outer_iteration=t,
                             driver=self.policy.name, tr_lower=lo, tr_upper=hi, tr_length=state.length,
                             center=center, turbo_state=state.to_dict(), seed_points=seeds,
                             n_restarts_so_far=n_restarts, provenance=self.provenance, context=ctx_feats,
                             checksum_seed=derive_seed(self.seed, "checksum", t))
                self.capture_sink(fp)

            if len(seeds):
                oracle.evaluate(seeds, tag="seed")
            probe = None
            if c.probe_size > 0:
                probe = run_probe(oracle, c.probe_size, derive_seed(self.seed, "probe", t), center=center)
            ctx_feats = {**ctx_feats, "is_logei": float(c.acquisition == "logei")}
            land = None
            if probe is not None and getattr(self.policy, "needs_features", False):
                land = compute_features(probe, y_train_std=float(np.std(y)))
            decision = self.policy.choose(InnerContext(t, fitted, oracle, probe, land, ctx_feats))
            res: SolverResult = make_solver(decision.solver, **decision.params).optimize(
                oracle, initial_points=None, seed=derive_seed(self.seed, "solver", t))
            x_next = res.x_best if res.x_best is not None else center
            duplicate = bool(np.any(np.all(np.abs(X - x_next) < 1e-12, axis=1)))
            y_next = float(p(x_next))
            X = np.vstack([X, x_next])
            y = np.append(y, y_next)
            best.append(float(y.min()))
            state = update_turbo_state(state, y_next, y_best_prev)
            rec = {
                "t": t, "n_evals": int(len(y)), "y_next": y_next, "best": best[-1], "tr_length": float(state.length),
                "solver": decision.solver, "decision": decision.info, "acq_value": res.value_best,
                "solver_status": res.status, "solver_error": res.error, "n_acq_evals": oracle.counter.n_value,
                "n_grad_evals": oracle.counter.n_grad, "evals_by_tag": dict(oracle.counter.by_tag),
                "solver_runtime_s": res.runtime_s, "gp_fit_status": fitted.fit_status, "gp_fit_s": fitted.fit_time_s,
                "duplicate_x": duplicate, "context": ctx_feats, "landscape": land,
                "iter_runtime_s": time.perf_counter() - it_t0,
            }
            iters.append(rec)
            if state.restart_triggered:
                remaining = n_iter - (len(best) - 1)
                n_r = min(n_init // 2, remaining)
                if n_r > 0:
                    Xr = lhs_unit(n_r, d, rng)
                    yr = p.batch(Xr)
                    X = np.vstack([X, Xr])
                    y = np.append(y, yr)
                    for yy in yr:
                        best.append(float(min(best[-1], yy)))
                n_restarts += 1
                state = self._new_state()
                state.best_value = float(y.min())
                rec["restart"] = True
            if self.logger is not None and t % 10 == 0:
                self.logger.info(f"{p.name} s{self.seed} {self.policy.name} t={t} best={best[-1]:.6g} "
                                 f"L={state.length:.4f} solver={decision.solver}")
            t += 1

        return {
            "problem": p.spec, "problem_name": p.name, "generator": p.generator,
            "function_group": p.meta["function_group"], "dim": d, "f_opt": p.f_opt, "seed": self.seed,
            "policy": self.policy.name, "config": c.to_dict(), "n_init": n_init, "n_iter": n_iter,
            "best_values": best, "x_history": X, "y_history": y, "n_restarts": n_restarts,
            "n_gp_fit_failures": n_fit_fail, "iterations": iters, "wall_time_s": time.perf_counter() - t_start,
        }
