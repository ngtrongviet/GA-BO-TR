"""Deterministic seed derivation.

All randomness in LIRA is derived from an integer *base seed* plus a tuple of
string/int keys via a cryptographic hash, so that

* seeds are stable across Python sessions and machines (no ``hash()``),
* independent streams (e.g. outer-loop LHS vs. inner-solver vs. probe) never
  share a seed by accident,
* adding a new stream does not shift existing ones.
"""
from __future__ import annotations

import hashlib
import random

import numpy as np

_MASK32 = (1 << 31) - 1


def derive_seed(base: int, *keys: object) -> int:
    """Return a 31-bit non-negative seed derived from ``base`` and ``keys``."""
    h = hashlib.sha256(repr((int(base),) + tuple(str(k) for k in keys)).encode())
    return int.from_bytes(h.digest()[:8], "little") & _MASK32


def numpy_rng(base: int, *keys: object) -> np.random.Generator:
    return np.random.default_rng(derive_seed(base, *keys))


def legacy_random_state(seed: int) -> np.random.RandomState:
    """``np.random.RandomState`` used where bit-compatibility with legacy code matters."""
    return np.random.RandomState(int(seed))


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy's legacy global RNG and torch (CPU + CUDA)."""
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))  # noqa: NPY002 - legacy global RNG is seeded on purpose
    torch.manual_seed(seed)
