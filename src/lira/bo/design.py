"""Initial designs.  ``lhs_unit`` is the legacy ``lhs_sample`` on the unit cube
(same RandomState call sequence, so native points are bit-identical)."""
from __future__ import annotations

import numpy as np


def lhs_unit(n: int, d: int, rng: np.random.RandomState) -> np.ndarray:
    cut = np.linspace(0, 1, n + 1)
    U = np.zeros((n, d))
    for j in range(d):
        u = rng.uniform(cut[:-1], cut[1:])
        rng.shuffle(u)
        U[:, j] = u
    return U
