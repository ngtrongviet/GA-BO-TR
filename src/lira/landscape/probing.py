"""Sobol landscape probe inside the trust region.

A probe is ``n`` scrambled-Sobol points in the TR box (deterministic in the
probe seed), evaluated through the oracle with tag ``probe`` so that the
evaluations are charged to the shared part of the inner budget exactly once.
The same evaluations are then

* turned into landscape features (:mod:`lira.landscape.features`), and
* left in the oracle history, where every solver may reuse them for free
  (L-BFGS-B start selection, GA warm start, CMA-ES initial mean, Sobol
  incumbent).  This is the "probe reuse" design (docs D-09): the probe *is*
  L-BFGS-B's raw-sample stage, so routing adds no evaluations relative to a
  BoTorch-style multi-start L-BFGS-B with ``raw_samples = probe size``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lira.solvers.base import AcquisitionOracle
from lira.solvers.sobol import sobol_points
from lira.surrogate.acquisitions import PosteriorTerms


@dataclass
class Probe:
    X: np.ndarray            # (n, d) unit-cube coordinates
    Z: np.ndarray            # (n, d) TR-normalised coordinates in [0, 1]^d
    terms: PosteriorTerms
    center_z: np.ndarray | None
    seed: int

    @property
    def n(self) -> int:
        return int(self.X.shape[0])


def run_probe(oracle: AcquisitionOracle, n: int, seed: int, center: np.ndarray | None = None) -> Probe:
    lo, hi = oracle.lower, oracle.upper
    X = sobol_points(int(n), lo, hi, int(seed))
    terms = oracle.evaluate_terms(X, tag="probe")
    span = np.maximum(hi - lo, 1e-300)
    Z = (X - lo) / span
    cz = None if center is None else np.clip((np.asarray(center) - lo) / span, 0.0, 1.0)
    return Probe(X=X, Z=Z, terms=terms, center_z=cz, seed=int(seed))
