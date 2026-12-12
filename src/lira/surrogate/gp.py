"""Gaussian-process surrogate: fit, hyper-parameter extraction, deterministic rebuild.

The model reproduces the legacy ``build_gp`` (Phase-3 Part1 cell 9):
BoTorch ``SingleTaskGP``, Matérn-5/2 ARD kernel with GammaPrior(3, 6) on the
lengthscales and Interval(0.005, 4) constraint, ScaleKernel with
GammaPrior(2, 0.15), Gaussian likelihood with GammaPrior(1.1, 0.05) and noise
floor 1e-6, ``Standardize(m=1)`` outcome transform, fit by
``fit_gpytorch_mll(max_attempts=3)``, objective negated (BoTorch maximises).

Documented modification (docs M-GP-1): inputs are already on the unit cube, so
the legacy ``Normalize(d, bounds)`` input transform (a fixed affine map onto the
unit cube) is replaced by passing unit-cube inputs directly.  The two are
mathematically identical; :mod:`tests.regression` checks numerical agreement.

Frozen problems store the training data and the *fitted constrained
hyper-parameters*; :func:`rebuild_gp` reconstructs the exact posterior without
refitting (docs D-08).
"""
from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.constraints import GreaterThan, Interval
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import GammaPrior

from lira.utils.device import DTYPE


@dataclass(frozen=True)
class GPConfig:
    """Model configuration (all values are the legacy defaults)."""

    kernel: str = "matern52"
    lengthscale_prior: tuple[float, float] = (3.0, 6.0)
    lengthscale_bounds: tuple[float, float] = (0.005, 4.0)
    outputscale_prior: tuple[float, float] = (2.0, 0.15)
    noise_prior: tuple[float, float] = (1.1, 0.05)
    noise_floor: float = 1e-6
    fit_max_attempts: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GPConfig:
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


@dataclass
class FittedGP:
    """A fitted (or rebuilt) GP together with what is needed to reproduce it."""

    model: SingleTaskGP
    X: np.ndarray                      # (n, d) unit-cube training inputs
    y: np.ndarray                      # (n,)  objective values (minimisation)
    config: GPConfig
    hyperparameters: dict[str, Any]
    fit_status: str = "ok"             # ok | fallback_init | rebuilt
    fit_time_s: float = 0.0
    fit_message: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def best_f(self) -> float:
        """Incumbent in the GP's maximisation frame: max(-y) = -min(y)."""
        return float(-np.min(self.y))

    @property
    def dim(self) -> int:
        return int(self.X.shape[1])

    @property
    def device(self) -> torch.device:
        return self.model.train_inputs[0].device

    def lengthscales(self) -> np.ndarray:
        return np.asarray(self.hyperparameters["lengthscale"], dtype=float)


def _build_model(X: np.ndarray, y: np.ndarray, cfg: GPConfig, device: torch.device) -> SingleTaskGP:
    if cfg.kernel != "matern52":
        raise ValueError(f"unsupported kernel {cfg.kernel!r}")
    Xt = torch.as_tensor(np.atleast_2d(X), dtype=DTYPE, device=device)
    Yt = -torch.as_tensor(np.asarray(y, dtype=float).reshape(-1, 1), dtype=DTYPE, device=device)
    d = Xt.shape[-1]
    base = MaternKernel(nu=2.5, ard_num_dims=d, lengthscale_prior=GammaPrior(*cfg.lengthscale_prior),
                        lengthscale_constraint=Interval(*cfg.lengthscale_bounds))
    covar = ScaleKernel(base, outputscale_prior=GammaPrior(*cfg.outputscale_prior))
    lik = GaussianLikelihood(noise_prior=GammaPrior(*cfg.noise_prior), noise_constraint=GreaterThan(cfg.noise_floor))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SingleTaskGP(Xt, Yt, covar_module=covar, likelihood=lik, outcome_transform=Standardize(m=1))
    return model.to(device=device, dtype=DTYPE)


def extract_hyperparameters(model: SingleTaskGP) -> dict[str, Any]:
    """Constrained (natural-scale) hyper-parameters, as plain Python floats."""
    covar = model.covar_module
    return {
        "lengthscale": covar.base_kernel.lengthscale.detach().cpu().double().numpy().ravel().tolist(),
        "outputscale": float(covar.outputscale.detach().cpu()),
        "noise": float(model.likelihood.noise.detach().cpu().ravel()[0]),
        "mean_constant": float(model.mean_module.constant.detach().cpu().ravel()[0]),
    }


def _set_hyperparameters(model: SingleTaskGP, hp: dict[str, Any]) -> None:
    dev = model.train_inputs[0].device
    covar = model.covar_module
    covar.base_kernel.lengthscale = torch.as_tensor(hp["lengthscale"], dtype=DTYPE, device=dev).reshape(1, -1)
    covar.outputscale = torch.as_tensor(hp["outputscale"], dtype=DTYPE, device=dev)
    model.likelihood.noise = torch.as_tensor([hp["noise"]], dtype=DTYPE, device=dev)
    with torch.no_grad():
        model.mean_module.constant.fill_(float(hp["mean_constant"]))


def fit_gp(X: np.ndarray, y: np.ndarray, config: GPConfig | None = None, *, device: torch.device | str = "cpu",
           seed: int = 0) -> FittedGP:
    """Fit the legacy GP on unit-cube data.  ``seed`` only matters if a fit attempt
    fails and BoTorch resamples initial hyper-parameters from the priors."""
    cfg = config or GPConfig()
    device = torch.device(device)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if not np.all(np.isfinite(y)):
        raise ValueError("non-finite objective values in GP training data")
    model = _build_model(X, y, cfg, device)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    t0 = time.perf_counter()
    status, msg = "ok", ""
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit_gpytorch_mll(mll, max_attempts=cfg.fit_max_attempts)
        except Exception as e:  # legacy behaviour: keep the initial hyper-parameters, but record it
            status, msg = "fallback_init", f"{type(e).__name__}: {e}"
    model.eval()
    return FittedGP(model=model, X=X, y=y, config=cfg, hyperparameters=extract_hyperparameters(model),
                    fit_status=status, fit_time_s=time.perf_counter() - t0, fit_message=msg)


def rebuild_gp(X: np.ndarray, y: np.ndarray, hyperparameters: dict[str, Any], config: GPConfig | None = None, *,
               device: torch.device | str = "cpu") -> FittedGP:
    """Deterministically rebuild a fitted GP from data + stored hyper-parameters (no refit)."""
    cfg = config or GPConfig()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    model = _build_model(X, y, cfg, torch.device(device))
    _set_hyperparameters(model, hyperparameters)
    model.eval()
    return FittedGP(model=model, X=X, y=y, config=cfg, hyperparameters=extract_hyperparameters(model),
                    fit_status="rebuilt")


def tr_lengthscale_weights(lengthscale: np.ndarray) -> np.ndarray:
    """TuRBO trust-region weights (legacy ``lengthscale_weights``): mean- then geometric-mean normalised."""
    ell = np.asarray(lengthscale, dtype=float).ravel()
    w = ell / max(ell.mean(), 1e-9)
    return w / np.prod(np.power(w, 1.0 / len(w)))
