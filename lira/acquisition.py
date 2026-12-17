"""Analytic EI and LogEI (q = 1) and the budgeted oracle every solver talks to.

EI uses BoTorch's `ExpectedImprovement` formula, with its underflow and
cancellation, because those failures are an object of study.  LogEI follows
Ament et al. (2023).  Both are checked against BoTorch in the tests.
"""
from contextlib import contextmanager
from typing import List, Tuple

import numpy as np
from scipy.special import erfc, erfcx

from .gp import GP

LOG_2PI_HALF = 0.5 * np.log(2 * np.pi)
SQRT2 = np.sqrt(2.0)
MIN_VAR = 1e-12                       # BoTorch's variance clamp


# ── h(u) = phi(u) + u Phi(u) ────────────────────────────────────────────
def _phi(u):
    return np.exp(-0.5 * u * u - LOG_2PI_HALF)


def _Phi(u):
    return 0.5 * erfc(-u / SQRT2)


def log_h(u: np.ndarray):
    """log h(u), Phi/h and phi/h, stable for u down to about -1e100."""
    u = np.asarray(u, float)
    lh, Ph, ph = np.empty_like(u), np.empty_like(u), np.empty_like(u)
    hi = u > -1
    uh = u[hi]
    p, P = _phi(uh), _Phi(uh)
    h = p + uh * P
    lh[hi], Ph[hi], ph[hi] = np.log(h), P / h, p / h

    ul = u[~hi]
    a = -ul
    # e^w = |u| Phi(u)/phi(u); h/phi = 1 - e^w
    w = np.log(erfcx(a / SQRT2) * a) + 0.5 * np.log(np.pi / 2)
    l1m = np.where(w > -np.log(2), np.log(-np.expm1(np.minimum(w, -1e-300))), np.log1p(-np.exp(np.minimum(w, -1e-300))))
    mills = np.exp(w) / a                                     # Phi/phi
    # Beyond 1e3 the difference 1 - e^w loses digits; the asymptotic series is exact to rounding.
    far = a > 1e3
    with np.errstate(over="ignore", under="ignore"):
        q = np.where(far, a, 1e3) ** -2.0
    l1m = np.where(far, -2 * np.log(a) + np.log1p(-3 * q + 15 * q * q), l1m)
    mills = np.where(far, (1 - q + 3 * q * q) / a, mills)
    lh[~hi] = -0.5 * ul * ul - LOG_2PI_HALF + l1m
    ph[~hi] = np.exp(-l1m)
    Ph[~hi] = mills * ph[~hi]
    return lh, Ph, ph


class Acquisition:
    """EI or LogEI of one frozen posterior.  `kind` is 'logei' or 'ei'."""

    def __init__(self, gp: GP, kind: str = "logei"):
        if kind not in ("ei", "logei"):
            raise ValueError(kind)
        self.gp, self.kind, self.best = gp, kind, gp.best

    def _from_moments(self, mu, var, kind):
        s = np.sqrt(np.maximum(var, MIN_VAR))
        u = (mu - self.best) / s
        if kind == "ei":
            return s * (_phi(u) + u * _Phi(u))
        return np.log(s) + log_h(u)[0]

    def value(self, X: np.ndarray, kind: str = None) -> np.ndarray:
        mu, var = self.gp.posterior(np.atleast_2d(X))
        return self._from_moments(mu, var, kind or self.kind)

    def both(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """EI and LogEI from one posterior pass."""
        mu, var = self.gp.posterior(np.atleast_2d(X))
        return self._from_moments(mu, var, "ei"), self._from_moments(mu, var, "logei")

    def both_at_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """EI and LogEI at the training points, without a posterior evaluation."""
        mu, var = self.gp.posterior_at_data()
        return self._from_moments(mu, var, "ei"), self._from_moments(mu, var, "logei")

    def value_grad(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        mu, var, dmu, dvar = self.gp.posterior_grad(x)
        if var > MIN_VAR:
            s = np.sqrt(var); ds = dvar / (2 * s)
        else:
            s = np.sqrt(MIN_VAR); ds = np.zeros_like(dvar)
        u = (mu - self.best) / s
        if self.kind == "ei":
            p, P = _phi(u), _Phi(u)
            return float(s * (p + u * P)), P * dmu + p * ds
        lh, Ph, ph = log_h(np.array([u]))
        return float(np.log(s) + lh[0]), (Ph[0] * dmu + ph[0] * ds) / s


# ── Budget ──────────────────────────────────────────────────────────────
class BudgetSpent(Exception):
    """Raised by the oracle when a solver asks for more than its budget."""


class Oracle:
    """Counts posterior evaluations and remembers every point.

    One value costs 1.  One value-and-gradient also costs 1, because the
    posterior solve dominates both (proposal, solver portfolio).  The cap is
    hard: a batch that would exceed it is truncated, then BudgetSpent is raised.
    """

    def __init__(self, acq: Acquisition, lo: np.ndarray, hi: np.ndarray, budget: int):
        self.acq, self.lo, self.hi = acq, np.asarray(lo, float), np.asarray(hi, float)
        self.budget = int(budget)
        self.cap = self.budget
        self.used = 0
        self.n_grad = 0
        self.X: List[np.ndarray] = []
        self.v: List[np.ndarray] = []
        self.counts: List[int] = []          # cost of each stored block
        self.run_costs: List[int] = []       # evaluations of each finished L-BFGS-B run
        self.restarts = 0                    # restarts of a restarting solver (IPOP-CMA-ES)
        self.max_step = 0.0                  # largest step of a step-size-adapting solver, in box sides

    @property
    def d(self) -> int:
        return len(self.lo)

    @property
    def left(self) -> int:
        return self.cap - self.used

    @contextmanager
    def slice(self, n: int):
        """Give the enclosed solver at most n evaluations."""
        old = self.cap
        self.cap = min(old, self.used + max(int(n), 0))
        try:
            yield self
        except BudgetSpent:
            pass
        finally:
            self.cap = old

    def _store(self, X, v, cost):
        self.X.append(np.atleast_2d(X)); self.v.append(np.atleast_1d(v)); self.counts.append(cost)

    def add_free(self, X: np.ndarray, v: np.ndarray):
        """Record values known without a posterior evaluation (archive points)."""
        if len(X):
            self._store(X, v, 0)

    def add_paid(self, X: np.ndarray, v: np.ndarray):
        """Record values computed elsewhere and charge them (the shared probe)."""
        if len(X) > self.left:
            raise BudgetSpent
        self.used += len(X)
        self._store(X, v, len(X))

    def value(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        short = len(X) > self.left
        X = X[:self.left]
        v = np.empty(0)
        if len(X):
            v = self.acq.value(X)
            self.used += len(X)
            self._store(X.copy(), v, len(X))
        if short:
            raise BudgetSpent
        return v

    def value_grad(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        if self.left < 1:
            raise BudgetSpent
        v, g = self.acq.value_grad(x)
        self.used += 1; self.n_grad += 1
        self._store(x.copy(), v, 1)
        return v, g

    def history(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.vstack(self.X), np.concatenate(self.v)

    def best(self) -> Tuple[np.ndarray, float]:
        """First point that attains the maximum of everything evaluated."""
        X, v = self.history()
        i = int(np.argmax(v))
        return X[i].copy(), float(v[i])

    def anytime(self, budgets) -> List[float]:
        """Best value after each number of paid evaluations."""
        v = np.concatenate(self.v)
        paid = np.concatenate([np.full(len(b), c > 0) for b, c in zip(self.v, self.counts)])
        n = np.cumsum(paid)
        cum = np.maximum.accumulate(v)
        return [float(cum[n <= b][-1]) if np.any(n <= b) else float("-inf") for b in budgets]
