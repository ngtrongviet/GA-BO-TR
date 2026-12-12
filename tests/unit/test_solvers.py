import numpy as np
import pytest

from lira.solvers import BASE_SOLVERS, AcquisitionOracle, make_solver
from lira.solvers.genetic import ga_total_evals, generations_for_budget


@pytest.mark.parametrize("name", BASE_SOLVERS + ("portfolio",))
@pytest.mark.parametrize("budget", [37, 400])
def test_budget_bounds_and_result(name, budget, quad3):
    lo, hi = np.array([0.1, 0.2, 0.3]), np.array([0.5, 0.9, 0.6])
    o = AcquisitionOracle(quad3, lo, hi, budget)
    r = make_solver(name).optimize(o, seed=1)
    assert r.error is None, r.error
    assert r.n_acq_evals <= budget and o.counter.cost <= budget
    X, v, _ = o.history()
    assert np.all(X >= lo - 1e-12) and np.all(X <= hi + 1e-12)
    assert r.value_best == v.max() and np.allclose(r.x_best, X[np.argmax(v)])
    assert r.status in ("budget_exhausted", "converged")


@pytest.mark.parametrize("name", BASE_SOLVERS)
def test_seed_determinism(name, quad3):
    def run(seed):
        o = AcquisitionOracle(quad3, np.zeros(3), np.ones(3), 300)
        make_solver(name).optimize(o, seed=seed)
        return o.history()[0]
    a, b = run(5), run(5)
    assert np.array_equal(a, b)
    if name != "lbfgsb":  # L-BFGS-B from deterministic Sobol starts may coincide across seeds
        assert not np.array_equal(a, run(6))


@pytest.mark.parametrize("name", BASE_SOLVERS)
def test_finds_quadratic_peak(name, quad3):
    o = AcquisitionOracle(quad3, np.zeros(3), np.ones(3), 2000)
    r = make_solver(name).optimize(o, seed=0)
    tol = {"sobol": 5e-3, "ga": 1e-3, "cmaes": 1e-8, "lbfgsb": 1e-8}[name]
    assert -r.value_best < tol


def test_lbfgsb_counts_gradient_evaluations(quad3):
    o = AcquisitionOracle(quad3, np.zeros(3), np.ones(3), 500)
    r = make_solver("lbfgsb", raw_samples=100).optimize(o, seed=0)
    assert r.evals_by_tag == {"solver": r.n_acq_evals}
    assert r.n_grad_evals == r.n_acq_evals - 100 and r.n_grad_evals > 0


def test_ga_generation_budget():
    for B in (100, 500, 2000):
        G = generations_for_budget(B, 80, 20, 0.1)
        assert ga_total_evals(80, 20, G, 0.1) <= B < ga_total_evals(80, 20, G + 1, 0.1)


def test_solvers_reuse_shared_history_for_free(quad3):
    o = AcquisitionOracle(quad3, np.zeros(3), np.ones(3), 300)
    o.evaluate(np.random.default_rng(0).random((100, 3)), tag="probe")
    r = make_solver("lbfgsb", raw_samples=64).optimize(o, seed=0)
    assert "probe" not in r.evals_by_tag and r.n_grad_evals == r.n_acq_evals  # no extra raw samples drawn
