import numpy as np
import pytest

from lira.solvers.base import AcquisitionOracle, BudgetExhausted


def test_counts_and_incumbent(quad3):
    o = AcquisitionOracle(quad3, np.zeros(3), np.ones(3), budget=10)
    v = o.evaluate(np.array([[0.3, 0.6, 0.45], [0.0, 0.0, 0.0]]), tag="probe")
    assert o.counter.n_value == 2 and o.counter.n_grad == 0 and o.counter.by_tag == {"probe": 2}
    assert o.best_value == v.max() == 0.0 and np.allclose(o.best_x, [0.3, 0.6, 0.45])
    o.evaluate_with_grad(np.array([[0.1, 0.1, 0.1]]))
    assert o.counter.n_value == 3 and o.counter.n_grad == 1 and o.remaining == 7


def test_budget_is_hard_cap_and_checked_before_evaluation(quad3):
    o = AcquisitionOracle(quad3, np.zeros(3), np.ones(3), budget=5)
    o.evaluate(np.random.default_rng(0).random((4, 3)))
    with pytest.raises(BudgetExhausted):
        o.evaluate(np.random.default_rng(1).random((2, 3)))
    assert o.counter.n_value == 4          # nothing evaluated by the rejected call
    o.evaluate(np.random.default_rng(1).random((1, 3)))
    assert o.affordable() == 0


def test_grad_cost_accounting(quad3):
    o = AcquisitionOracle(quad3, np.zeros(3), np.ones(3), budget=5, grad_cost=1.0)
    o.evaluate_with_grad(np.full((2, 3), 0.5))
    assert o.counter.cost == 4.0 and o.counter.n_value == 2 and o.counter.n_grad == 2
    assert o.affordable(with_grad=True) == 0 and o.affordable() == 1


def test_bounds_violation_raises(quad3):
    o = AcquisitionOracle(quad3, np.full(3, 0.2), np.full(3, 0.4), budget=5)
    with pytest.raises(ValueError):
        o.evaluate(np.full((1, 3), 0.5))
    o.evaluate(np.full((1, 3), 0.4 + 1e-12))  # tiny float excursions are clipped, not rejected


def test_sub_budget(quad3):
    o = AcquisitionOracle(quad3, np.zeros(3), np.ones(3), budget=10)
    with o.sub_budget(3):
        assert o.affordable() == 3
        o.evaluate(np.random.default_rng(0).random((3, 3)))
        with pytest.raises(BudgetExhausted):
            o.evaluate(np.full((1, 3), 0.5))
    assert o.affordable() == 7


def test_nonfinite_counted_not_dropped():
    class NanAcq:
        kind = "ei"

        def values(self, X):
            return np.array([np.nan, 1.0])[: len(X)]

    o = AcquisitionOracle(NanAcq(), np.zeros(1), np.ones(1), budget=5)
    o.evaluate(np.array([[0.1], [0.2]]))
    assert o.counter.n_nonfinite == 1 and o.best_value == 1.0
    X, v, tags = o.history()
    assert len(v) == 2 and np.isnan(v[0])
