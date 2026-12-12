"""Benchmark problems for LIRA.

Every problem is exposed on the **unit cube** ``[0, 1]^d`` (minimisation).  The
TR-BO loop, the GP and all inner solvers work in unit-cube coordinates; the
affine map to the native box is applied only inside :meth:`Problem.__call__`.
This is equivalent to the legacy code's ``Normalize(bounds)`` input transform
(a fixed affine map) and keeps frozen problems free of native-scale details.

Problem generators
------------------
``bbob``       BBOB noiseless f1..f24 via ``ioh`` (pinned to 0.3.22, the version
               used for the legacy sweep).  Primary training/evaluation suite.
``mabbob``     MA-BBOB (Vermetten et al. 2023): random affine combinations of
               BBOB functions, via ``ioh.problem.ManyAffine(instance, d)``.
               Primary *cross-generator* test suite (docs D-12).
``gpsample``   Samples from a Matérn-5/2 GP prior via random Fourier features;
               a structurally different secondary generator (docs D-12).

Problem specs are strings so that they can live in YAML configs and file names:
``bbob:f=15,i=1,d=5`` / ``mabbob:i=3,d=10`` / ``gpsample:s=7,d=5,ls=0.2``.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Problem:
    """A black-box minimisation problem on the unit cube."""

    name: str
    generator: str
    dim: int
    lower: np.ndarray
    upper: np.ndarray
    f_opt: float | None
    _f_native: Callable[[np.ndarray], float] = field(repr=False)
    meta: dict[str, Any] = field(default_factory=dict)
    n_calls: int = 0

    def to_native(self, x01: np.ndarray) -> np.ndarray:
        x01 = np.asarray(x01, dtype=float)
        return self.lower + x01 * (self.upper - self.lower)

    def to_unit(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=float) - self.lower) / (self.upper - self.lower)

    def __call__(self, x01: np.ndarray) -> float:
        x01 = np.asarray(x01, dtype=float).reshape(-1)
        if x01.shape[0] != self.dim:
            raise ValueError(f"expected {self.dim}-d point, got shape {x01.shape}")
        if np.any(x01 < -1e-12) or np.any(x01 > 1 + 1e-12):
            raise ValueError("point outside the unit cube")
        self.n_calls += 1
        return float(self._f_native(self.to_native(np.clip(x01, 0.0, 1.0))))

    def batch(self, X01: np.ndarray) -> np.ndarray:
        return np.array([self(x) for x in np.atleast_2d(X01)], dtype=float)

    @property
    def spec(self) -> str:
        return self.meta["spec"]


def parse_spec(spec: str) -> tuple[str, dict[str, str]]:
    gen, _, rest = spec.partition(":")
    kv = dict(item.split("=", 1) for item in rest.split(",") if item)
    return gen.strip(), {k.strip(): v.strip() for k, v in kv.items()}


def make_problem(spec: str) -> Problem:
    gen, kv = parse_spec(spec)
    if gen == "bbob":
        p = make_bbob(int(kv["f"]), int(kv.get("i", 1)), int(kv["d"]))
    elif gen == "mabbob":
        p = make_mabbob(int(kv["i"]), int(kv["d"]))
    elif gen == "gpsample":
        p = make_gp_sample(int(kv["s"]), int(kv["d"]), float(kv.get("ls", 0.2)), int(kv.get("m", 1024)))
    else:
        raise ValueError(f"unknown problem generator {gen!r} in spec {spec!r}")
    p.meta["spec"] = spec
    return p


def make_bbob(fid: int, instance: int, dim: int) -> Problem:
    import ioh

    prob = ioh.get_problem(fid, instance=instance, dimension=dim, problem_class=ioh.ProblemClass.BBOB)

    def f(x: np.ndarray, _p=prob) -> float:
        return float(_p(np.asarray(x, dtype=float).tolist()))

    return Problem(
        name=f"BBOB-f{fid:02d}-i{instance}-d{dim}", generator="bbob", dim=dim,
        lower=np.asarray(prob.bounds.lb, dtype=float), upper=np.asarray(prob.bounds.ub, dtype=float),
        f_opt=float(prob.optimum.y), _f_native=f,
        meta={"fid": fid, "instance": instance, "function_group": f"bbob-f{fid:02d}", "spec": f"bbob:f={fid},i={instance},d={dim}"},
    )


def make_mabbob(instance: int, dim: int) -> Problem:
    import ioh

    prob = ioh.problem.ManyAffine(instance, dim)

    def f(x: np.ndarray, _p=prob) -> float:
        return float(_p(np.asarray(x, dtype=float).tolist()))

    weights = np.asarray(prob.weights, dtype=float)
    return Problem(
        name=f"MABBOB-i{instance}-d{dim}", generator="mabbob", dim=dim,
        lower=np.asarray(prob.bounds.lb, dtype=float), upper=np.asarray(prob.bounds.ub, dtype=float),
        f_opt=float(prob.optimum.y), _f_native=f,
        meta={"instance": instance, "function_group": f"mabbob-i{instance}", "weights": weights.tolist(),
              "spec": f"mabbob:i={instance},d={dim}"},
    )


def make_gp_sample(seed: int, dim: int, lengthscale: float = 0.2, n_features: int = 1024) -> Problem:
    """Matérn-5/2 GP prior sample on [0,1]^d via random Fourier features.

    Spectral density of Matérn-nu is a multivariate Student-t with 2*nu dof:
    omega = z / (ell * sqrt(g / (2 nu))), z ~ N(0, I), g ~ chi2(2 nu).
    f(x) = sqrt(2 / m) * sum_j w_j cos(omega_j . x + b_j), w ~ N(0,1).
    The optimum is unknown (``f_opt=None``); regret is reported against the best
    value found by any method (documented in the protocol).
    """
    rng = np.random.default_rng(np.random.SeedSequence([20240601, seed, dim]))
    nu = 2.5
    z = rng.standard_normal((n_features, dim))
    g = rng.chisquare(2 * nu, size=(n_features, 1))
    omega = z / (lengthscale * np.sqrt(g / (2 * nu)))
    b = rng.uniform(0, 2 * np.pi, n_features)
    w = rng.standard_normal(n_features)
    scale = np.sqrt(2.0 / n_features)

    def f(x: np.ndarray) -> float:
        return float(scale * np.dot(w, np.cos(omega @ np.asarray(x, dtype=float) + b)))

    return Problem(
        name=f"GPS-s{seed}-d{dim}-ls{lengthscale:g}", generator="gpsample", dim=dim,
        lower=np.zeros(dim), upper=np.ones(dim), f_opt=None, _f_native=f,
        meta={"seed": seed, "lengthscale": lengthscale, "function_group": f"gpsample-s{seed}",
              "spec": f"gpsample:s={seed},d={dim},ls={lengthscale:g}"},
    )


def function_group(spec: str) -> str:
    """Grouping key for leakage-free cross-validation (one group per underlying function)."""
    gen, kv = parse_spec(spec)
    if gen == "bbob":
        return f"bbob-f{int(kv['f']):02d}"
    if gen == "mabbob":
        return f"mabbob-i{int(kv['i'])}"
    if gen == "gpsample":
        return f"gpsample-s{int(kv['s'])}"
    raise ValueError(spec)


BBOB_GROUPS = {
    "separable": [1, 2, 3, 4, 5],
    "low_moderate_conditioning": [6, 7, 8, 9],
    "high_conditioning_unimodal": [10, 11, 12, 13, 14],
    "multimodal_adequate_structure": [15, 16, 17, 18, 19],
    "multimodal_weak_structure": [20, 21, 22, 23, 24],
}
