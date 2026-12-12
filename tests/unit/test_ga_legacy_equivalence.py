"""M-GA-2 claim: with a deterministic acquisition, the LIRA GA follows the legacy GA trajectory exactly."""
import numpy as np

from lira.legacy.phase3 import GAOptimizer
from lira.solvers import AcquisitionOracle, make_solver


def test_ga_matches_legacy_operators(quad3):
    bounds = np.array([[0.0, 1.0]] * 3)
    for seed in (0, 7):
        evals = []

        def f(X, evals=evals):
            evals.append(len(X))
            return quad3.values(X)

        x_leg, f_leg = GAOptimizer(bounds, pop_size_init=40, pop_size_final=10, n_generations=12, seed=seed).optimise(f)
        o = AcquisitionOracle(quad3, bounds[:, 0], bounds[:, 1], 10**6)
        r = make_solver("ga", pop_size_init=40, pop_size_final=10, n_generations=12).optimize(o, seed=seed)
        assert np.array_equal(r.x_best, x_leg) and r.value_best == f_leg
        # legacy re-evaluates elites each generation; LIRA caches them (fewer evaluations, same trajectory)
        assert r.n_acq_evals < sum(evals)
