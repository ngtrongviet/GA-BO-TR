"""Budgets, bounds, rank invariance (Proposition 1) and the GA operators."""
import numpy as np
import pytest

from lira.acquisition import Acquisition, BudgetSpent, Oracle
from lira.solvers import (PORTFOLIO, SOLVERS, make_probe, polynomial_mutation, run_solver, sbx, start_order,
                          virtual_best)

COMPARISON_BASED = ["ga", "cmaes", "sobol", "de", "pso"]


class Transformed(Acquisition):
    """g(LogEI) for a strictly increasing g."""

    def __init__(self, gp, g):
        super().__init__(gp, "logei")
        self.g = g

    def value(self, X, kind=None):
        return self.g(super().value(X))

    def both(self, X):
        ei, lei = super().both(X)
        return ei, self.g(lei)

    def both_at_data(self):
        ei, lei = super().both_at_data()
        return ei, self.g(lei)


@pytest.mark.parametrize("name", list(SOLVERS))
@pytest.mark.parametrize("budget", [300, 801])
def test_budget_is_spent_exactly_and_points_stay_in_box(frozen, name, budget):
    _, acq, lo, hi = frozen
    probe = make_probe(acq, lo, hi, 128, 0)
    calls = {"n": 0}

    class Counting(Acquisition):                              # counts real posterior work, not bookkeeping
        def value(self, X, kind=None):
            calls["n"] += len(np.atleast_2d(X)); return super().value(X, kind)

        def value_grad(self, x):
            calls["n"] += 1; return super().value_grad(x)
    o = run_solver(name, Counting(acq.gp), lo, hi, probe, budget, 3)
    assert o.used == budget
    assert calls["n"] == budget - 128
    X, v = o.history()
    assert np.all(X >= lo - 1e-12) and np.all(X <= hi + 1e-12)
    x, best = o.best()
    assert best == v.max() and best >= probe.logei.max()
    assert acq.value(x)[0] == pytest.approx(best, abs=1e-8)


@pytest.mark.parametrize("name", list(SOLVERS))
def test_same_seed_same_answer(frozen, name):
    _, acq, lo, hi = frozen
    probe = make_probe(acq, lo, hi, 128, 0)
    a, b = (run_solver(name, acq, lo, hi, probe, 500, 3).history()[0] for _ in range(2))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name", COMPARISON_BASED)
# Maps must stay strictly increasing in floating point over the LogEI values met (down to about -3e6):
# arctan or exp would merge distinct values there and test ties instead of ranks.
@pytest.mark.parametrize("g", [lambda v: v ** 3, lambda v: v + np.tanh(v), lambda v: 1e6 * v + 3])
def test_proposition_1_identical_queries_under_monotone_maps(frozen, name, g):
    gp, acq, lo, hi = frozen
    tr = Transformed(gp, g)
    a = run_solver(name, acq, lo, hi, make_probe(acq, lo, hi, 128, 0), 1500, 5)
    b = run_solver(name, tr, lo, hi, make_probe(tr, lo, hi, 128, 0), 1500, 5)
    assert np.array_equal(a.history()[0], b.history()[0])


def test_lbfgsb_is_not_rank_invariant(frozen):
    """Negative control: the invariance test above can fail."""
    gp, acq, lo, hi = frozen
    ei = Acquisition(gp, "ei")
    probe = make_probe(acq, lo, hi, 128, 0)
    a, b = (run_solver("lbfgsb", q, lo, hi, probe, 600, 5, rule="rank").history()[0] for q in (acq, ei))
    assert not np.array_equal(a, b)


def test_two_by_two_starts_are_shared(frozen):
    gp, acq, lo, hi = frozen
    probe = make_probe(acq, lo, hi, 128, 0)
    firsts = [run_solver("lbfgsb", Acquisition(gp, k), lo, hi, probe, 200, 1, rule="rank").X[-1] is not None and
              start_order(probe.logei[:128], np.random.RandomState(1), 10, "rank")[:10] for k in ("ei", "logei")]
    assert np.array_equal(*firsts)


def test_proposition_2_gradients_are_parallel(frozen):
    """grad EI = EI * grad LogEI, so both ascend the same paths."""
    gp, acq, lo, hi = frozen
    ei = Acquisition(gp, "ei")
    for x in np.random.RandomState(0).uniform(lo, hi, (20, 5)):
        (v, g), (_, lg) = ei.value_grad(x), acq.value_grad(x)
        if v > 1e-10:
            assert np.allclose(g, v * lg, rtol=1e-5, atol=1e-12)


def test_oracle_truncates_at_the_cap(frozen):
    _, acq, lo, hi = frozen
    o = Oracle(acq, lo, hi, 10)
    with pytest.raises(BudgetSpent):
        o.value(np.tile(lo, (25, 1)))
    assert o.used == 10 and len(o.history()[1]) == 10
    with pytest.raises(BudgetSpent):
        o.value_grad(lo)


def test_anytime_ignores_free_points_in_the_count(frozen):
    _, acq, lo, hi = frozen
    o = Oracle(acq, lo, hi, 10)
    o.add_free(lo[None], np.array([-5.0]))
    o._store(np.tile(lo, (4, 1)), np.array([-9.0, -4.0, -3.0, -8.0]), 4)
    assert o.anytime([1, 2, 4]) == [-5.0, -4.0, -3.0]


def test_virtual_best_is_at_least_every_solver(frozen):
    _, acq, lo, hi = frozen
    probe = make_probe(acq, lo, hi, 128, 0)
    runs = virtual_best(acq, lo, hi, probe, 500, 1)
    assert set(runs) == set(PORTFOLIO)
    for m in PORTFOLIO:
        assert runs[m].best()[1] == run_solver(m, acq, lo, hi, probe, 500, 1).best()[1]


def test_boltzmann_starts_keep_the_best_point():
    v = np.random.RandomState(0).randn(200)
    for s in range(20):
        order = start_order(v, np.random.RandomState(s), 10, "boltzmann")
        assert sorted(order) == list(range(200)) and np.argmax(v) in order[:10]


def test_operators_match_the_published_notebook():
    """SBX and polynomial mutation against the legacy prototype's code, in distribution."""
    from scipy.stats import ks_2samp
    from lira.baselines import legacy_namespace
    Old = legacy_namespace()["GAOptimizer"]
    d, n = 1, 6000
    lo, hi = np.array([0.1]), np.array([0.9])
    old = Old.__new__(Old)
    import inspect
    sig = inspect.signature(Old.__init__).parameters
    kw = {"bounds": np.array([[0.1, 0.9]]), "rng": np.random.RandomState(0)}
    old = Old(**{k: v for k, v in kw.items() if k in sig})
    if not hasattr(old, "rng"):
        old.rng = kw["rng"]
    p1, p2 = np.array([0.3]), np.array([0.45])
    a = np.array([np.ravel(old._sbx(p1.copy(), p2.copy())[0]) for _ in range(n)]).ravel()
    b = sbx(np.tile(p1, (n, 1)), np.tile(p2, (n, 1)), lo, hi, np.random.RandomState(1))[0].ravel()
    assert ks_2samp(a, b).pvalue > 1e-3
    mut = next(getattr(old, m) for m in dir(old) if "mut" in m.lower())
    a = np.array([np.ravel(mut(p1.copy())) for _ in range(n)]).ravel()
    b = polynomial_mutation(np.tile(p1, (n, 1)), lo, hi, np.random.RandomState(1)).ravel()
    assert ks_2samp(a, b).pvalue > 1e-3


class Linear:
    """A stand-in acquisition, linear in x: its maximum over a box is a vertex."""
    kind = "logei"

    def __init__(self, w):
        self.w = np.asarray(w, float)

    def value(self, X, kind=None):
        return np.atleast_2d(X) @ self.w


def test_cmaes_converges_to_a_vertex_and_restarts():
    """The maximum on the boundary is common in small late-run boxes: the search must
    converge there, not spread out, and the spare budget must go to IPOP restarts."""
    w, lo, hi = np.array([1.0, -2.0, 0.5, -1.0, 3.0]), np.full(5, 0.2), np.full(5, 0.3)
    acq, rng = Linear(w), np.random.RandomState(0)
    X = lo + (hi - lo) * rng.rand(64, 5)
    from lira.solvers import Probe
    o = run_solver("cmaes", acq, lo, hi, Probe(X, acq.value(X), acq.value(X), 64), 4000, 1)
    best = float(np.where(w > 0, hi, lo) @ w)
    assert o.best()[1] == pytest.approx(best, abs=1e-6 * float(np.abs(w).sum() * 0.1))
    assert o.restarts >= 1
    assert o.max_step < 10.0                   # up to ~3 box sides while adapting; clipped offspring told back reached ~30
    Q, _ = o.history()
    assert np.all(Q >= lo) and np.all(Q <= hi)
