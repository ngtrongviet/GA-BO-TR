"""TuRBO-1 trust-region state machine (port of legacy Phase-3 Part2 cell 5).

Semantics are identical to ``lira.legacy.phase3.TurboState`` /
``update_turbo_state`` (minimisation, success if y_next < y_best - 1e-3 max(|y_best|, 1),
success_tolerance 10, failure_tolerance ceil(max(4, d)), length in [2^-7, 1.6],
initial 0.8).  Trust-region bounds are computed directly on the unit cube,
which equals the legacy computation (normalise -> clip -> map back) without the
round trip through native coordinates.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from lira.surrogate.gp import tr_lengthscale_weights


@dataclass
class TurboState:
    dim: int
    batch_size: int = 1
    length: float = 0.8
    length_min: float = 0.5**7
    length_max: float = 1.6
    failure_counter: int = 0
    failure_tolerance: int = 0
    success_counter: int = 0
    success_tolerance: int = 10
    best_value: float = float("inf")
    restart_triggered: bool = False

    def __post_init__(self) -> None:
        if self.failure_tolerance == 0:
            self.failure_tolerance = int(math.ceil(max(4.0 / self.batch_size, float(self.dim) / self.batch_size)))

    def to_dict(self) -> dict:
        return asdict(self)


def update_turbo_state(state: TurboState, y_next: float, y_best_prev: float) -> TurboState:
    tol = 1e-3 * max(abs(y_best_prev), 1.0)
    if y_next < y_best_prev - tol:
        state.success_counter += 1
        state.failure_counter = 0
    else:
        state.success_counter = 0
        state.failure_counter += 1
    if state.success_counter == state.success_tolerance:
        state.length = min(2.0 * state.length, state.length_max)
        state.success_counter = 0
    elif state.failure_counter == state.failure_tolerance:
        state.length /= 2.0
        state.failure_counter = 0
    state.best_value = min(state.best_value, y_next)
    if state.length < state.length_min:
        state.restart_triggered = True
    return state


def trust_region_unit(center: np.ndarray, length: float, lengthscale: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Anisotropic TR box on the unit cube; ``lengthscale=None`` gives an isotropic box."""
    center = np.asarray(center, dtype=float)
    w = np.ones_like(center) if lengthscale is None else tr_lengthscale_weights(lengthscale)
    half = 0.5 * length * w
    lo = np.clip(center - half, 0.0, 1.0)
    hi = np.clip(center + half, 0.0, 1.0)
    return np.minimum(lo, hi), np.maximum(lo, hi)
