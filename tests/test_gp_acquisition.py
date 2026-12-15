"""Surrogate and acquisition against GPyTorch, BoTorch, autograd and mpmath-free limits."""
import math

import numpy as np
import pytest
import torch
from scipy.stats import norm

from lira.acquisition import Acquisition, log_h
from lira.gp import GP, fit_gp, lengthscale_prior, standardise


def torch_model(gp):
    """The same GP inside GPyTorch, with our hyperparameters."""
    from botorch.models import SingleTaskGP
    from gpytorch.kernels import MaternKernel
    from gpytorch.likelihoods import GaussianLikelihood
    X, t = torch.tensor(gp.X), torch.tensor(gp.t)[:, None]
    m = SingleTaskGP(X, t, covar_module=MaternKernel(nu=2.5, ard_num_dims=X.shape[1]),
                     likelihood=GaussianLikelihood(), outcome_transform=None).double()
    m.covar_module.lengthscale = torch.tensor(gp.ls)
    m.likelihood.noise = gp.noise
    m.mean_module.constant.data.fill_(gp.mean)
    return m.eval()


def test_posterior_matches_gpytorch(frozen):
    gp, *_ = frozen
    Q = np.random.RandomState(1).rand(50, 5)
    with torch.no_grad():
        post = torch_model(gp).posterior(torch.tensor(Q))
    mu, var = gp.posterior(Q)
    assert np.allclose(mu, post.mean.numpy().ravel(), atol=1e-8)
    assert np.allclose(var, post.variance.numpy().ravel(), atol=1e-8)


def test_posterior_at_data_is_the_posterior(frozen):
    gp, *_ = frozen
    a, b = gp.posterior(gp.X), gp.posterior_at_data()
    assert np.allclose(a[0], b[0], atol=1e-9) and np.allclose(a[1], b[1], atol=1e-9)


@pytest.mark.parametrize("kind", ["ei", "logei"])
def test_acquisition_matches_botorch_with_gradient(frozen, kind):
    from botorch.acquisition import ExpectedImprovement, LogExpectedImprovement
    gp, *_ = frozen
    cls = ExpectedImprovement if kind == "ei" else LogExpectedImprovement
    ref = cls(torch_model(gp), best_f=torch.tensor(gp.best, dtype=torch.double))
    acq = Acquisition(gp, kind)
    for q in np.random.RandomState(2).rand(20, 5):
        x = torch.tensor(q[None], requires_grad=True)
        v = ref(x)
        v.sum().backward()
        val, grad = acq.value_grad(q)
        assert val == pytest.approx(v.item(), rel=1e-6, abs=1e-10)
        assert np.allclose(grad, x.grad.numpy().ravel(), rtol=1e-5, atol=1e-8)
        assert acq.value(q)[0] == pytest.approx(val, rel=1e-9, abs=1e-12)


def test_log_h_limits_and_continuity():
    u = np.array([-0.5, 0.0, 2.0])
    assert np.allclose(log_h(u)[0], np.log(norm.pdf(u) + u * norm.cdf(u)), rtol=1e-12)
    # tail: h(u) -> phi(u)/u^2 (1 - 3/u^2 ...)
    for v in (-50.0, -1e4, -1e7):
        assert log_h(np.array([v]))[0][0] == pytest.approx(norm.logpdf(v) - 2 * math.log(-v), rel=1e-5)
    for cut in (-1.0, -1e3):                                  # branches join
        a, b = log_h(np.array([cut * (1 - 1e-9)])), log_h(np.array([cut * (1 + 1e-9)]))
        for p, q in zip(a, b):
            assert p[0] == pytest.approx(q[0], rel=2e-6)


def test_log_h_derivative():
    """d/du log h = Phi/h in every branch."""
    for u in (-0.3, -3.0, -40.0, 1.5):
        e = 1e-5 * max(1, abs(u))
        num = (log_h(np.array([u + e]))[0] - log_h(np.array([u - e]))[0]) / (2 * e)
        assert log_h(np.array([u]))[1][0] == pytest.approx(num[0], rel=1e-4)


def test_ei_underflows_where_logei_does_not():
    gp = GP(np.array([[0.5]]), np.array([0.0]), np.array([0.2]), 1.0, 1e-6, -60.0)
    ei, lei = Acquisition(gp).both(np.array([[0.1], [0.9]]))
    assert np.all(ei == 0) and np.all(np.isfinite(lei))


def test_priors():
    d = 10
    for L in (1.0, 0.1):
        ada = lengthscale_prior("adascale", d, L)
        assert float(ada.loc) == pytest.approx(math.sqrt(2) + math.log(L * math.sqrt(d)))
    assert float(lengthscale_prior("dsp", d).loc) == pytest.approx(float(lengthscale_prior("adascale", d, 1.0).loc))
    with pytest.raises(ValueError):
        lengthscale_prior("unknown", d)


def test_standardise_flips_sign_and_survives_constant_targets():
    t = standardise(np.array([1.0, 2.0, 6.0]))
    assert np.argmax(t) == 0 and t.std(ddof=1) == pytest.approx(1)
    assert np.all(standardise(np.ones(4)) == 0)


def test_fit_is_reproducible_and_invariant_to_affine_targets():
    rng = np.random.RandomState(0)
    X = rng.rand(20, 3); y = np.sin(5 * X).sum(1)
    a, b, c = fit_gp(X, y), fit_gp(X, y), fit_gp(X, 100 * y - 7)
    assert np.array_equal(a.ls, b.ls) and a.noise == b.noise
    assert np.allclose(a.ls, c.ls, rtol=1e-3)
