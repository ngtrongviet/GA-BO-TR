"""Shared fixtures.  Synthetic acquisitions avoid GP cost in pure solver tests."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")


class QuadraticAcq:
    """Synthetic 'acquisition': concave peak at x_star (maximisation), exact gradient."""

    def __init__(self, x_star, kind="logei", scale=1.0):
        self.x_star = np.asarray(x_star, float)
        self.kind = kind
        self.scale = scale
        self.fitted = None

    def values(self, X):
        X = np.atleast_2d(X)
        return -self.scale * np.sum((X - self.x_star) ** 2, axis=1)

    def values_and_grads(self, X):
        X = np.atleast_2d(X)
        return self.values(X), -2 * self.scale * (X - self.x_star)


class MultiPeakAcq(QuadraticAcq):
    """Two peaks; the global one is narrow."""

    def values(self, X):
        X = np.atleast_2d(X)
        a = np.exp(-np.sum((X - 0.2) ** 2, axis=1) / 0.05)
        b = 1.5 * np.exp(-np.sum((X - 0.8) ** 2, axis=1) / 0.002)
        return a + b

    def values_and_grads(self, X):
        X = np.atleast_2d(X)
        a = np.exp(-np.sum((X - 0.2) ** 2, axis=1) / 0.05)
        b = 1.5 * np.exp(-np.sum((X - 0.8) ** 2, axis=1) / 0.002)
        g = (a[:, None] * (-2 * (X - 0.2) / 0.05)) + (b[:, None] * (-2 * (X - 0.8) / 0.002))
        return a + b, g


@pytest.fixture
def quad3():
    return QuadraticAcq([0.3, 0.6, 0.45])


@pytest.fixture(scope="session")
def small_gp():
    """A real fitted GP on BBOB f15 d=3 (session-scoped: fit once)."""
    from lira.bo.benchmark import make_problem
    from lira.surrogate.gp import fit_gp

    p = make_problem("bbob:f=15,i=1,d=3")
    rng = np.random.default_rng(0)
    X = rng.random((20, 3))
    return fit_gp(X, p.batch(X), seed=0)


@pytest.fixture(scope="session")
def small_frozen(small_gp):
    from lira.bo.state import trust_region_unit
    from lira.datasets.frozen_problem import capture

    c = small_gp.X[np.argmin(small_gp.y)]
    lo, hi = trust_region_unit(c, 0.4, small_gp.lengthscales())
    return capture(fitted=small_gp, problem_spec="bbob:f=15,i=1,d=3", generator="bbob", function_group="bbob-f15",
                   outer_seed=0, outer_iteration=3, driver="fixed:ga", tr_lower=lo, tr_upper=hi, tr_length=0.4,
                   center=c, turbo_state={"length": 0.4}, seed_points=c[None, :], n_restarts_so_far=0,
                   provenance={}, checksum_seed=1, context={"dim": 3.0})
