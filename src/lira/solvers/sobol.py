"""Sobol argmax: evaluate a scrambled Sobol set inside the trust region, return the best point."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import qmc

from lira.solvers.base import AcquisitionOracle, AcquisitionSolver, register


def sobol_points(n: int, lower: np.ndarray, upper: np.ndarray, seed: int, skip: int = 0) -> np.ndarray:
    """``n`` scrambled-Sobol points in the box (deterministic in ``seed``)."""
    d = len(lower)
    eng = qmc.Sobol(d, scramble=True, seed=np.random.default_rng(seed))
    if skip:
        eng.fast_forward(skip)
    with warnings.catch_warnings():  # non-power-of-2 sizes: SciPy's balance warning is expected
        warnings.simplefilter("ignore", UserWarning)
        U = eng.random(n) if n > 0 else np.zeros((0, d))
    return lower + U * (upper - lower)


@register
class SobolSolver(AcquisitionSolver):
    """Parameters: ``batch_size`` (evaluation chunk, default 1024),
    ``use_initial_points`` (evaluate the provided initial points first, default True)."""

    name = "sobol"

    def _run(self, oracle: AcquisitionOracle, initial_points, rng, seed, conv, diag) -> str:
        bs = int(self.params.get("batch_size", 1024))
        if self.params.get("use_initial_points", True) and initial_points is not None and len(initial_points):
            k = min(len(initial_points), oracle.affordable())
            oracle.evaluate(np.asarray(initial_points)[:k], tag="solver")
        n = oracle.affordable()
        X = sobol_points(n, oracle.lower, oracle.upper, int(rng.integers(2**31 - 1)))
        for s in range(0, n, bs):
            oracle.evaluate(X[s : s + bs])
        diag["n_sobol"] = int(n)
        return "budget_exhausted"
