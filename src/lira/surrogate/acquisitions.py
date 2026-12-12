"""Analytic EI / LogEI on a fitted GP, with a NumPy interface.

Design decision D-03 (docs/scientific_decisions.md): LIRA uses BoTorch's
*analytic* ``ExpectedImprovement`` and ``LogExpectedImprovement`` (q = 1).
The legacy code used MC ``qLogExpectedImprovement`` with a fat-tailed softplus
smoothing (tau_relu = 1e-6, tau_max = 1e-2) and 256 QMC samples; that object is
not the logarithm of EI, so it cannot be used to study EI-versus-LogEI rank
identity.  Analytic EI and LogEI satisfy LogEI = log(EI) mathematically and
differ only in floating-point behaviour, which is exactly what we want to test.

Both are evaluated through the *same* BoTorch code path (``_mean_and_sigma``,
``_scaled_improvement``, ``_ei_helper`` / ``_log_ei_helper``).
:func:`posterior_terms` computes both from one posterior call and is unit-tested
to be bitwise equal to the BoTorch acquisition modules.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from botorch.acquisition.analytic import (
    ExpectedImprovement,
    LogExpectedImprovement,
    _ei_helper,
    _log_ei_helper,
    _scaled_improvement,
)

from lira.surrogate.gp import FittedGP
from lira.utils.device import DTYPE

AcqKind = Literal["ei", "logei"]
ACQ_KINDS: tuple[str, ...] = ("ei", "logei")
MIN_VAR = 1e-12  # BoTorch AnalyticAcquisitionFunction._mean_and_sigma default


class Acquisition:
    """NumPy-facing wrapper around a BoTorch analytic acquisition (maximisation)."""

    def __init__(self, fitted: FittedGP, kind: AcqKind):
        if kind not in ACQ_KINDS:
            raise ValueError(f"unknown acquisition kind {kind!r}")
        self.kind: AcqKind = kind
        self.fitted = fitted
        cls = ExpectedImprovement if kind == "ei" else LogExpectedImprovement
        # best_f MUST be a float64 tensor: BoTorch stores a Python float via torch.as_tensor, which
        # rounds it to float32 unless the global default dtype is float64 (the legacy notebooks set
        # torch.set_default_dtype(torch.double) globally; this package does not touch global state).
        best_f = torch.as_tensor(fitted.best_f, dtype=DTYPE, device=fitted.device)
        self.module = cls(model=fitted.model, best_f=best_f, maximize=True)
        self.device = fitted.device
        self.dim = fitted.dim

    def _to_tensor(self, X: np.ndarray) -> torch.Tensor:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.dim:
            raise ValueError(f"expected (n, {self.dim}) array, got {X.shape}")
        return torch.as_tensor(X, dtype=DTYPE, device=self.device).unsqueeze(-2)  # n x 1 x d

    def values(self, X: np.ndarray) -> np.ndarray:
        Xt = self._to_tensor(X)
        with torch.no_grad():
            v = self.module(Xt)
        return v.detach().cpu().numpy().astype(float).reshape(-1)

    def values_and_grads(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xt = self._to_tensor(X).requires_grad_(True)
        v = self.module(Xt)
        (g,) = torch.autograd.grad(v.sum(), Xt)
        return (v.detach().cpu().numpy().astype(float).reshape(-1),
                g.detach().cpu().numpy().astype(float).reshape(Xt.shape[0], -1))


@dataclass
class PosteriorTerms:
    """Everything the acquisition landscape is made of, at a set of points."""

    mean: np.ndarray    # posterior mean in the maximisation frame (= -predicted objective)
    sigma: np.ndarray   # posterior std (variance clamped at MIN_VAR as in BoTorch)
    u: np.ndarray       # standardised improvement (mean - best_f) / sigma
    ei: np.ndarray      # analytic EI   (bitwise equal to ExpectedImprovement)
    logei: np.ndarray   # analytic LogEI (bitwise equal to LogExpectedImprovement)


def posterior_terms(fitted: FittedGP, X: np.ndarray, batch_size: int = 4096) -> PosteriorTerms:
    """EI and LogEI (and their ingredients) from a single posterior evaluation per point."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    outs: dict[str, list[np.ndarray]] = {k: [] for k in ("mean", "sigma", "u", "ei", "logei")}
    best_f = torch.as_tensor(fitted.best_f, dtype=DTYPE, device=fitted.device)
    for s in range(0, X.shape[0], batch_size):
        Xt = torch.as_tensor(X[s : s + batch_size], dtype=DTYPE, device=fitted.device).unsqueeze(-2)
        with torch.no_grad():
            post = fitted.model.posterior(Xt)
            mean = post.mean.squeeze(-2)
            sigma = post.variance.clamp_min(MIN_VAR).sqrt().view(mean.shape)
            u = _scaled_improvement(mean, sigma, best_f, True)
            ei = (sigma * _ei_helper(u)).squeeze(-1)
            logei = (_log_ei_helper(u) + sigma.log()).squeeze(-1)
        for k, v in (("mean", mean), ("sigma", sigma), ("u", u), ("ei", ei), ("logei", logei)):
            outs[k].append(v.detach().cpu().numpy().astype(float).reshape(-1))
    return PosteriorTerms(**{k: np.concatenate(v) if v else np.zeros(0) for k, v in outs.items()})


def make_acquisition(fitted: FittedGP, kind: AcqKind) -> Acquisition:
    return Acquisition(fitted, kind)
