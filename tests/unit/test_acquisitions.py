import numpy as np
import torch
from botorch.acquisition.analytic import ExpectedImprovement, LogExpectedImprovement

from lira.solvers.base import AcquisitionOracle
from lira.surrogate.acquisitions import Acquisition, posterior_terms


def test_posterior_terms_bitwise_equal_to_botorch(small_gp):
    X = np.random.default_rng(3).random((257, 3))
    t = posterior_terms(small_gp, X)
    Xt = torch.as_tensor(X).unsqueeze(-2)
    bf = torch.as_tensor(small_gp.best_f, dtype=torch.float64)
    ei = ExpectedImprovement(small_gp.model, best_f=bf)(Xt).detach().numpy()
    lei = LogExpectedImprovement(small_gp.model, best_f=bf)(Xt).detach().numpy()
    assert np.array_equal(t.ei, ei) and np.array_equal(t.logei, lei)
    assert np.array_equal(Acquisition(small_gp, "ei").values(X), ei)


def test_oracle_evaluate_terms_matches_evaluate(small_gp):
    X = np.random.default_rng(4).random((64, 3))
    for kind in ("ei", "logei"):
        o1 = AcquisitionOracle(Acquisition(small_gp, kind), np.zeros(3), np.ones(3), 100)
        o2 = AcquisitionOracle(Acquisition(small_gp, kind), np.zeros(3), np.ones(3), 100)
        v = o1.evaluate(X)
        o2.evaluate_terms(X)
        assert np.array_equal(v, o2.history()[1]) and o1.counter.n_value == o2.counter.n_value == 64


def test_logei_is_log_of_ei_where_representable(small_gp):
    t = posterior_terms(small_gp, np.random.default_rng(5).random((500, 3)))
    ok = t.ei > 1e-300
    assert np.allclose(np.log(t.ei[ok]), t.logei[ok], rtol=1e-9, atol=1e-9)


def test_gradients_match_finite_differences(small_gp):
    acq = Acquisition(small_gp, "logei")
    x = np.array([[0.4, 0.5, 0.6]])
    v, g = acq.values_and_grads(x)
    eps = 1e-6
    fd = [(acq.values(x + eps * e)[0] - acq.values(x - eps * e)[0]) / (2 * eps) for e in np.eye(3)]
    assert np.allclose(g[0], fd, rtol=1e-4, atol=1e-6)


def test_python_float_best_f_is_rounded_by_botorch(small_gp):
    """Documents the pitfall fixed in Acquisition: a Python-float best_f is stored as float32."""
    Xt = torch.as_tensor(np.random.default_rng(3).random((16, 3))).unsqueeze(-2)
    a = ExpectedImprovement(small_gp.model, best_f=small_gp.best_f)
    if torch.get_default_dtype() == torch.float32:
        assert float(a.best_f) != small_gp.best_f
    assert np.array_equal(Acquisition(small_gp, "ei").values(Xt.squeeze(-2).numpy()),
                          posterior_terms(small_gp, Xt.squeeze(-2).numpy()).ei)
