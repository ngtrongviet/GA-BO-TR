"""Frozen inner acquisition-optimisation problems.

A frozen problem captures the inner problem of one TR-BO outer iteration so that
every solver can be run on *exactly* the same acquisition landscape later,
without re-running the outer loop:

* GP training data (unit cube), GP configuration and the fitted constrained
  hyper-parameters (the GP is rebuilt deterministically, never re-fitted and
  never pickled -- docs D-08);
* the trust region (bounds, length, centre/incumbent, TuRBO counters);
* the shared seed points (incumbent + best archive points inside the TR);
* checksum points with stored mean, sigma, EI and LogEI, used by
  :meth:`FrozenProblem.validate` to prove the landscape was reproduced;
* provenance (problem spec, outer seed, iteration, driver solver, package
  versions, device).

The acquisition type (EI or LogEI) is *not* part of the frozen problem: both are
defined by the same GP and incumbent and are an experimental factor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lira.datasets.serialization import (
    atomic_write_json,
    content_hash,
    from_jsonable_floats,
    read_json,
)
from lira.solvers.base import AcquisitionOracle
from lira.surrogate.acquisitions import AcqKind, make_acquisition, posterior_terms
from lira.surrogate.gp import FittedGP, GPConfig, rebuild_gp

SCHEMA_VERSION = 1
N_CHECKSUM_POINTS = 64


@dataclass
class FrozenProblem:
    problem_spec: str
    generator: str
    function_group: str
    dim: int
    outer_seed: int
    outer_iteration: int
    n_objective_evals: int
    driver: str
    X_train: np.ndarray
    y_train: np.ndarray
    gp_config: dict[str, Any]
    hyperparameters: dict[str, Any]
    gp_fit_status: str
    tr_lower: np.ndarray
    tr_upper: np.ndarray
    tr_length: float
    center: np.ndarray
    turbo_state: dict[str, Any]
    seed_points: np.ndarray
    checksum_X: np.ndarray
    checksum: dict[str, np.ndarray]
    n_restarts_so_far: int = 0
    context: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    problem_id: str = ""

    # ------------------------------------------------------------------ build
    def rebuild(self, device: str = "cpu") -> FittedGP:
        return rebuild_gp(self.X_train, self.y_train, self.hyperparameters, GPConfig.from_dict(self.gp_config),
                          device=device)

    def make_oracle(self, kind: AcqKind, budget: float, *, grad_cost: float = 0.0, device: str = "cpu",
                    fitted: FittedGP | None = None, evaluate_seed_points: bool = True) -> AcquisitionOracle:
        """Oracle on this problem's TR; seed points are evaluated first (tag ``seed``, charged)."""
        fitted = fitted or self.rebuild(device)
        oracle = AcquisitionOracle(make_acquisition(fitted, kind), self.tr_lower, self.tr_upper, budget,
                                   grad_cost=grad_cost)
        if evaluate_seed_points and len(self.seed_points):
            oracle.evaluate(self.seed_points, tag="seed")
        return oracle

    def validate(self, device: str = "cpu", rtol: float = 1e-9, atol: float = 1e-12) -> dict[str, Any]:
        """Rebuild the GP and compare checksum posterior quantities with the stored ones."""
        fitted = self.rebuild(device)
        t = posterior_terms(fitted, self.checksum_X)
        report: dict[str, Any] = {"ok": True}
        for k in ("mean", "sigma", "logei"):
            new, old = getattr(t, k), self.checksum[k]
            err = float(np.max(np.abs(new - old) / (atol + rtol * np.abs(old)))) if len(old) else 0.0
            report[f"{k}_max_scaled_err"] = err
            report[f"{k}_max_abs_err"] = float(np.max(np.abs(new - old))) if len(old) else 0.0
            report["ok"] &= err <= 1.0
        zero_old, zero_new = self.checksum["ei"] == 0.0, t.ei == 0.0
        report["ei_zero_pattern_equal"] = bool(np.array_equal(zero_old, zero_new))
        report["ok"] &= report["ei_zero_pattern_equal"]
        report["hyperparameters_equal"] = bool(
            np.allclose(fitted.hyperparameters["lengthscale"], self.hyperparameters["lengthscale"], rtol=1e-12, atol=0))
        report["ok"] = bool(report["ok"])
        return report

    # ------------------------------------------------------------ serialise
    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FrozenProblem:
        if d.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported frozen-problem schema {d.get('schema_version')}")
        arr = {k: from_jsonable_floats(d[k]) for k in ("X_train", "y_train", "tr_lower", "tr_upper", "center",
                                                       "seed_points", "checksum_X")}
        if arr["seed_points"].size == 0:
            arr["seed_points"] = np.zeros((0, int(d["dim"])))
        chk = {k: from_jsonable_floats(v) for k, v in d["checksum"].items()}
        rest = {k: v for k, v in d.items() if k not in arr and k != "checksum"}
        return cls(**rest, **arr, checksum=chk)

    def save(self, directory: str | Path) -> Path:
        return atomic_write_json(Path(directory) / f"{self.problem_id}.json", self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> FrozenProblem:
        return cls.from_dict(read_json(path))


def capture(*, fitted: FittedGP, problem_spec: str, generator: str, function_group: str, outer_seed: int,
            outer_iteration: int, driver: str, tr_lower: np.ndarray, tr_upper: np.ndarray, tr_length: float,
            center: np.ndarray, turbo_state: dict[str, Any], seed_points: np.ndarray, n_restarts_so_far: int,
            provenance: dict[str, Any], checksum_seed: int, context: dict[str, float] | None = None) -> FrozenProblem:
    from lira.solvers.sobol import sobol_points

    Xc = sobol_points(N_CHECKSUM_POINTS, np.asarray(tr_lower), np.asarray(tr_upper), checksum_seed)
    Xc = np.vstack([np.asarray(center)[None, :], Xc])
    t = posterior_terms(fitted, Xc)
    fp = FrozenProblem(
        problem_spec=problem_spec, generator=generator, function_group=function_group, dim=fitted.dim,
        outer_seed=int(outer_seed), outer_iteration=int(outer_iteration), n_objective_evals=int(len(fitted.y)),
        driver=driver, X_train=fitted.X.copy(), y_train=fitted.y.copy(), gp_config=fitted.config.to_dict(),
        hyperparameters=dict(fitted.hyperparameters), gp_fit_status=fitted.fit_status,
        tr_lower=np.asarray(tr_lower, dtype=float).copy(), tr_upper=np.asarray(tr_upper, dtype=float).copy(),
        tr_length=float(tr_length), center=np.asarray(center, dtype=float).copy(), turbo_state=dict(turbo_state),
        seed_points=np.asarray(seed_points, dtype=float).reshape(-1, fitted.dim).copy(), checksum_X=Xc,
        checksum={"mean": t.mean, "sigma": t.sigma, "u": t.u, "ei": t.ei, "logei": t.logei},
        n_restarts_so_far=int(n_restarts_so_far), provenance=provenance, context=dict(context or {}),
    )
    fp.problem_id = "fp-" + content_hash({"spec": problem_spec, "seed": outer_seed, "it": outer_iteration,
                                          "driver": driver, "X": fp.X_train, "hp": fp.hyperparameters})
    return fp


def load_dataset(directory: str | Path) -> list[FrozenProblem]:
    return [FrozenProblem.load(p) for p in sorted(Path(directory).glob("fp-*.json"))]
