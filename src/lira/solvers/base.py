"""Budgeted acquisition oracle and the common solver interface.

Evaluation accounting (docs D-04)
---------------------------------
The unit of the inner budget is the **acquisition evaluation**: computing the GP
posterior and the acquisition value at one point.  A value-and-gradient
evaluation at one point counts as one acquisition evaluation *and* one gradient
evaluation.  Its budget cost is ``1 + grad_cost`` units, where ``grad_cost`` is
an explicit, configurable price for the backward pass (default 0: the primary
protocol matches *posterior evaluations*; ``grad_cost = 1`` is the sensitivity
setting).  Wall-clock time is recorded separately and never mixed into the
budget.  Objective (black-box) evaluations are a different budget handled by
the TR-BO outer loop.

All evaluations go through :class:`AcquisitionOracle`, which

* enforces the budget as a hard cap (raises :class:`BudgetExhausted` *before*
  evaluating anything that would exceed it),
* rejects points outside the trust region (bound-handling bugs surface loudly),
* records every evaluated point, a tag saying who requested it (``seed``,
  ``probe``, ``solver``), and an anytime trace of the incumbent,
* defines the solver's result as the best point **ever evaluated** (identical
  rule for all solvers).

Non-finite acquisition values are counted, never silently dropped; they are
treated as ``-inf`` when ranking incumbents.
"""
from __future__ import annotations

import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lira.surrogate.acquisitions import Acquisition

BOUND_TOL = 1e-9


class BudgetExhausted(RuntimeError):
    """Raised when an evaluation would exceed the acquisition budget."""


@dataclass
class EvaluationCounter:
    n_value: int = 0          # points evaluated (with or without gradient)
    n_grad: int = 0           # points at which a gradient was computed
    n_calls: int = 0          # batched oracle calls
    n_nonfinite: int = 0
    cost: float = 0.0         # budget units consumed
    by_tag: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"n_value": self.n_value, "n_grad": self.n_grad, "n_calls": self.n_calls,
                "n_nonfinite": self.n_nonfinite, "cost": self.cost, "by_tag": dict(self.by_tag)}


class AcquisitionOracle:
    """Budget-enforcing, counting, recording evaluator of one acquisition on one box."""

    def __init__(self, acquisition: Acquisition, lower: np.ndarray, upper: np.ndarray, budget: float, *,
                 grad_cost: float = 0.0, record_points: bool = True):
        self.acq = acquisition
        self.lower = np.asarray(lower, dtype=float).copy()
        self.upper = np.asarray(upper, dtype=float).copy()
        if self.lower.shape != self.upper.shape or np.any(self.upper < self.lower):
            raise ValueError("invalid bounds")
        self.dim = self.lower.shape[0]
        self.budget = float(budget)
        self.grad_cost = float(grad_cost)
        self.counter = EvaluationCounter()
        self.record_points = record_points
        self._X: list[np.ndarray] = []
        self._v: list[np.ndarray] = []
        self._tags: list[str] = []
        self.best_x: np.ndarray | None = None
        self.best_value: float = -np.inf
        self.best_eval_index: int = -1
        self.trace: list[tuple[int, float]] = []   # (n_value after call, incumbent value)
        self._cap: float | None = None             # temporary sub-budget cap (absolute cost)

    # ------------------------------------------------------------------ budget
    @property
    def kind(self) -> str:
        return self.acq.kind

    @property
    def effective_budget(self) -> float:
        return self.budget if self._cap is None else min(self.budget, self._cap)

    @property
    def remaining(self) -> float:
        return max(0.0, self.effective_budget - self.counter.cost)

    def affordable(self, with_grad: bool = False) -> int:
        """Number of points that can still be evaluated."""
        unit = 1.0 + (self.grad_cost if with_grad else 0.0)
        return int(np.floor(self.remaining / unit + 1e-9))

    @contextmanager
    def sub_budget(self, amount: float) -> Iterator[None]:
        """Temporarily cap further spending at ``amount`` units (used by hybrid solvers)."""
        old = self._cap
        self._cap = self.counter.cost + max(0.0, float(amount))
        try:
            yield
        finally:
            self._cap = old

    def _charge(self, n: int, with_grad: bool, tag: str) -> None:
        unit = 1.0 + (self.grad_cost if with_grad else 0.0)
        if self.counter.cost + n * unit > self.effective_budget + 1e-9:
            raise BudgetExhausted(f"{n} evaluation(s) would exceed budget "
                                  f"({self.counter.cost:.1f}/{self.effective_budget:.1f} used)")
        self.counter.cost += n * unit
        self.counter.n_value += n
        self.counter.n_grad += n if with_grad else 0
        self.counter.n_calls += 1
        self.counter.by_tag[tag] = self.counter.by_tag.get(tag, 0) + n

    # ------------------------------------------------------------- evaluation
    def _check_bounds(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.dim:
            raise ValueError(f"expected (n, {self.dim}) points, got {X.shape}")
        lo_viol = self.lower - X
        hi_viol = X - self.upper
        worst = float(max(lo_viol.max(initial=-np.inf), hi_viol.max(initial=-np.inf)))
        if worst > BOUND_TOL * max(1.0, float(np.max(self.upper - self.lower))):
            raise ValueError(f"point(s) outside the trust region by {worst:.3e}")
        return np.clip(X, self.lower, self.upper)

    def _record(self, X: np.ndarray, v: np.ndarray, tag: str) -> None:
        finite = np.isfinite(v)
        self.counter.n_nonfinite += int((~finite).sum())
        vr = np.where(finite, v, -np.inf)
        start = self.counter.n_value - len(v)
        if len(vr):
            i = int(np.argmax(vr))
            if vr[i] > self.best_value or self.best_x is None:
                self.best_value = float(vr[i])
                self.best_x = X[i].copy()
                self.best_eval_index = start + i
        self.trace.append((self.counter.n_value, self.best_value))
        if self.record_points:
            self._X.append(X.copy())
            self._v.append(v.copy())
            self._tags.extend([tag] * len(v))

    def evaluate(self, X: np.ndarray, tag: str = "solver") -> np.ndarray:
        X = self._check_bounds(X)
        if X.shape[0] == 0:
            return np.zeros(0)
        self._charge(X.shape[0], False, tag)
        v = self.acq.values(X)
        self._record(X, v, tag)
        return v

    def evaluate_with_grad(self, X: np.ndarray, tag: str = "solver") -> tuple[np.ndarray, np.ndarray]:
        X = self._check_bounds(X)
        self._charge(X.shape[0], True, tag)
        v, g = self.acq.values_and_grads(X)
        self._record(X, v, tag)
        return v, g

    def evaluate_terms(self, X: np.ndarray, tag: str = "probe"):
        """One posterior evaluation per point returning EI, LogEI, mean, sigma and u.

        Charged exactly like :meth:`evaluate` (one acquisition evaluation per
        point); the oracle's own acquisition value (EI or LogEI) is recorded.
        The values are bitwise identical to :meth:`evaluate` (unit-tested).
        """
        from lira.surrogate.acquisitions import posterior_terms

        X = self._check_bounds(X)
        self._charge(X.shape[0], False, tag)
        terms = posterior_terms(self.acq.fitted, X)
        self._record(X, terms.ei if self.kind == "ei" else terms.logei, tag)
        return terms

    # ---------------------------------------------------------------- history
    def history(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        if not self._X:
            return np.zeros((0, self.dim)), np.zeros(0), []
        return np.vstack(self._X), np.concatenate(self._v), list(self._tags)

    def top_k(self, k: int, min_dist: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Best ``k`` evaluated points (optionally greedily de-duplicated in TR-scaled distance)."""
        X, v, _ = self.history()
        if len(v) == 0 or k <= 0:
            return np.zeros((0, self.dim)), np.zeros(0)
        vr = np.where(np.isfinite(v), v, -np.inf)
        order = np.argsort(-vr, kind="stable")
        if min_dist <= 0:
            idx = order[:k]
            return X[idx], v[idx]
        span = np.maximum(self.upper - self.lower, 1e-300)
        chosen: list[int] = []
        for i in order:
            z = (X[i] - self.lower) / span
            if all(np.linalg.norm(z - (X[j] - self.lower) / span) > min_dist for j in chosen):
                chosen.append(int(i))
            if len(chosen) == k:
                break
        return X[chosen], v[chosen]


@dataclass
class SolverResult:
    """Standardised result of one inner optimisation."""

    solver: str
    acquisition: str
    x_best: np.ndarray | None
    value_best: float
    n_acq_evals: int
    n_grad_evals: int
    budget_cost: float
    budget: float
    runtime_s: float
    status: str                     # budget_exhausted | converged | stopped | error
    seed: int | None
    convergence: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    evals_by_tag: dict[str, int] = field(default_factory=dict)
    n_nonfinite: int = 0
    best_eval_index: int = -1
    trace: list[tuple[int, float]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self, include_trace: bool = True) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "trace" or include_trace}
        d["x_best"] = None if self.x_best is None else np.asarray(self.x_best).tolist()
        return d


class AcquisitionSolver(ABC):
    """Common interface: maximise the oracle's acquisition inside its box within its budget.

    Subclasses implement :meth:`_run`, which may raise :class:`BudgetExhausted`
    at any time; the base class converts that into a normal termination.
    ``initial_points`` are *candidate* starting points that the solver may use
    (e.g. the TR centre); if it evaluates them, the cost is charged normally.
    Points already in the oracle history (shared seed/probe evaluations) can be
    reused at no extra cost via :meth:`AcquisitionOracle.top_k`.
    """

    name: str = "base"

    def __init__(self, **params: Any):
        self.params = dict(params)

    def optimize(self, oracle: AcquisitionOracle, initial_points: np.ndarray | None = None,
                 seed: int | None = None) -> SolverResult:
        t0 = time.perf_counter()
        n0, g0, c0 = oracle.counter.n_value, oracle.counter.n_grad, oracle.counter.cost
        tags0 = dict(oracle.counter.by_tag)
        conv: dict[str, Any] = {}
        diag: dict[str, Any] = {}
        status, err = "converged", None
        rng = np.random.default_rng(seed)
        try:
            status = self._run(oracle, initial_points, rng, seed, conv, diag) or "converged"
        except BudgetExhausted:
            status = "budget_exhausted"
        except Exception as e:  # never discard silently: keep incumbent + traceback
            status, err = "error", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"
        by_tag = {k: oracle.counter.by_tag.get(k, 0) - tags0.get(k, 0) for k in oracle.counter.by_tag}
        return SolverResult(
            solver=self.name, acquisition=oracle.kind,
            x_best=None if oracle.best_x is None else oracle.best_x.copy(), value_best=float(oracle.best_value),
            n_acq_evals=oracle.counter.n_value - n0, n_grad_evals=oracle.counter.n_grad - g0,
            budget_cost=oracle.counter.cost - c0, budget=oracle.effective_budget - c0,
            runtime_s=time.perf_counter() - t0, status=status, seed=seed, convergence=conv,
            diagnostics=diag, evals_by_tag={k: v for k, v in by_tag.items() if v},
            n_nonfinite=oracle.counter.n_nonfinite, best_eval_index=oracle.best_eval_index,
            trace=list(oracle.trace), error=err,
        )

    @abstractmethod
    def _run(self, oracle: AcquisitionOracle, initial_points: np.ndarray | None, rng: np.random.Generator,
             seed: int | None, conv: dict[str, Any], diag: dict[str, Any]) -> str | None:
        """Run the solver; return a status string or raise BudgetExhausted."""


SOLVER_REGISTRY: dict[str, type[AcquisitionSolver]] = {}


def register(cls: type[AcquisitionSolver]) -> type[AcquisitionSolver]:
    SOLVER_REGISTRY[cls.name] = cls
    return cls


def make_solver(name: str, **params: Any) -> AcquisitionSolver:
    import lira.solvers  # noqa: F401  (populate registry)

    if name not in SOLVER_REGISTRY:
        raise KeyError(f"unknown solver {name!r}; available: {sorted(SOLVER_REGISTRY)}")
    return SOLVER_REGISTRY[name](**params)
