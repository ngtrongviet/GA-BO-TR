"""Seeds, designs and small helpers shared by all modules."""
import zlib
from typing import Optional

import numpy as np


def derive_seed(*parts) -> int:
    """Independent 31-bit seed from any mix of ints and strings.

    Every random stream (design, probe, each solver, ...) has its own key, so
    adding a solver or a feature never shifts another component's stream.
    """
    key = [zlib.crc32(str(p).encode()) for p in parts]
    return int(np.random.SeedSequence(key).generate_state(1)[0] % (2**31 - 1))


def lhs_unit(n: int, d: int, rng: np.random.RandomState) -> np.ndarray:
    """Latin hypercube in [0,1]^d.  Same draws as the legacy prototype's `lhs_sample`."""
    cut = np.linspace(0, 1, n + 1)
    U = np.zeros((n, d))
    for j in range(d):
        u = rng.uniform(cut[:-1], cut[1:]); rng.shuffle(u); U[:, j] = u
    return U


def sobol_in_box(n: int, lo: np.ndarray, hi: np.ndarray, seed: int) -> np.ndarray:
    """n scrambled Sobol points in the box [lo, hi]."""
    import warnings
    from scipy.stats import qmc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # n need not be a power of two
        U = qmc.Sobol(len(lo), scramble=True, seed=seed).random(n)
    return lo + U * (hi - lo)


def in_box(X: np.ndarray, lo: np.ndarray, hi: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    return np.all((X >= lo - tol) & (X <= hi + tol), axis=1)


def box_coords(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Map the box to [0,1]^d.  Distances between probe points are taken here."""
    return (X - lo) / np.maximum(hi - lo, 1e-300)


def spearman(a, b) -> float:
    """Spearman correlation; nan when either side is constant."""
    from scipy.stats import rankdata
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])
