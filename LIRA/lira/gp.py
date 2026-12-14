"""GP surrogate.

BoTorch fits the hyperparameters by MAP; the posterior is then rebuilt in plain
float64 NumPy.  That makes a frozen inner problem a handful of arrays, and one
value-and-gradient call costs tens of microseconds.  `tests/test_gp.py` checks the
NumPy posterior and its gradient against GPyTorch and autograd.

Inputs live in [0,1]^d.  Objectives are minimised, so the GP models
-(y - mean) / std and acquisitions are maximised.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist

SQRT5 = math.sqrt(5.0)

PRIORS = ("dsp", "gamma", "adascale")


@dataclass
class GP:
    """Matern-5/2 ARD posterior on standardised, sign-flipped targets."""
    X: np.ndarray            # (n, d) in the unit cube
    t: np.ndarray            # (n,) standardised targets, larger is better
    ls: np.ndarray           # (d,) lengthscales
    os: float                # output scale (signal variance)
    noise: float             # noise variance
    mean: float              # constant mean

    def __post_init__(self):
        self.Xs = self.X / self.ls
        K = matern52(cdist(self.Xs, self.Xs), self.os)
        n = len(K)
        jitter = 0.0
        for _ in range(8):
            try:
                L = cholesky(K + (self.noise + jitter) * np.eye(n), lower=True)
                break
            except np.linalg.LinAlgError:
                jitter = max(1e-10, 10 * jitter)
        else:
            raise np.linalg.LinAlgError("GP covariance is not positive definite")
        self.jitter = jitter
        self.Linv = solve_triangular(L, np.eye(n), lower=True)
        self.alpha = self.Linv.T @ (self.Linv @ (self.t - self.mean))

    @property
    def best(self) -> float:
        """Best observed target (noiseless problems)."""
        return float(self.t.max())

    def posterior(self, X: np.ndarray):
        """Latent mean and variance at the rows of X."""
        K = matern52(cdist(X / self.ls, self.Xs), self.os)
        V = K @ self.Linv.T
        return self.mean + K @ self.alpha, self.os - np.einsum("ij,ij->i", V, V)

    def posterior_at_data(self):
        """Posterior at the training points, from the factorisation alone.

        K_f a = (K_f + s I - s I) a, so mean = t - s*alpha and
        var = s - s^2 diag((K_f + s I)^-1): no new posterior evaluation.
        """
        s = self.noise + self.jitter
        diag_inv = np.einsum("ij,ij->j", self.Linv, self.Linv)
        return self.t - s * self.alpha, s - s**2 * diag_inv

    def posterior_grad(self, x: np.ndarray):
        """Mean, variance and their gradients at one point x of shape (d,)."""
        diff = x / self.ls - self.Xs
        r = np.sqrt(np.einsum("ij,ij->i", diff, diff))
        e = np.exp(-SQRT5 * r)
        k = self.os * (1.0 + SQRT5 * r + (5.0 / 3.0) * r * r) * e
        dk = (-(5.0 / 3.0) * self.os * (1.0 + SQRT5 * r) * e)[:, None] * diff / self.ls
        v = self.Linv @ k
        return (self.mean + k @ self.alpha, self.os - v @ v,
                dk.T @ self.alpha, -2.0 * dk.T @ (self.Linv.T @ v))


def matern52(r: np.ndarray, os: float) -> np.ndarray:
    return os * (1.0 + SQRT5 * r + (5.0 / 3.0) * r * r) * np.exp(-SQRT5 * r)


def standardise(y: np.ndarray) -> np.ndarray:
    """Minimisation values -> standardised targets to be maximised."""
    y = np.asarray(y, float)
    s = y.std(ddof=1) if len(y) > 1 else 0.0
    return -(y - y.mean()) / (s if s > 1e-12 else 1.0)


def lengthscale_prior(prior: str, d: int, length: float = 1.0):
    """The only factor that differs between surrogate arms.

    dsp       LogNormal(sqrt2 + log(d)/2, sqrt3)               Hvarfner et al. (2024)
    adascale  LogNormal(sqrt2 + log(L sqrt(d)), sqrt3)         Tang & Paulson (2026), Eq. 7
    gamma     Gamma(3, 6), the former BoTorch default used by GA-BO-TR
    """
    from gpytorch.priors import GammaPrior, LogNormalPrior
    if prior == "dsp":
        return LogNormalPrior(math.sqrt(2) + 0.5 * math.log(d), math.sqrt(3))
    if prior == "adascale":
        return LogNormalPrior(math.sqrt(2) + math.log(length * math.sqrt(d)), math.sqrt(3))
    if prior == "gamma":
        return GammaPrior(3.0, 6.0)
    raise ValueError(f"Unknown prior {prior!r}")


def fit_gp(X: np.ndarray, y: np.ndarray, prior: str = "dsp", length: float = 1.0,
           seed: int = 0, noise_floor: float = 1e-6) -> GP:
    """MAP fit.  Signal variance fixed at 1 as in Hvarfner et al. (2024)."""
    import warnings
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from gpytorch.constraints import GreaterThan
    from gpytorch.kernels import MaternKernel
    from gpytorch.likelihoods import GaussianLikelihood
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from gpytorch.priors import GammaPrior

    d = X.shape[1]
    t = standardise(y)
    ls_prior = lengthscale_prior(prior, d, length)
    mode = ls_prior.mode if prior != "gamma" else (ls_prior.concentration - 1) / ls_prior.rate
    kernel = MaternKernel(nu=2.5, ard_num_dims=d, lengthscale_prior=ls_prior,
                          lengthscale_constraint=GreaterThan(
                              2.5e-2, transform=None, initial_value=mode.clamp_min(3e-2)))
    lik = GaussianLikelihood(noise_prior=GammaPrior(1.1, 0.05),          # as in GA-BO-TR
                             noise_constraint=GreaterThan(noise_floor))
    lik.noise = 1e-3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)                # used only if a fit is retried
            model = SingleTaskGP(torch.as_tensor(X, dtype=torch.double),
                                 torch.as_tensor(t, dtype=torch.double)[:, None],
                                 covar_module=kernel, likelihood=lik, outcome_transform=None)
            model = model.double()
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return GP(X=np.array(X, float), t=t,
              ls=model.covar_module.lengthscale.detach().numpy().ravel().copy(),
              os=1.0, noise=float(model.likelihood.noise),
              mean=float(model.mean_module.constant))
