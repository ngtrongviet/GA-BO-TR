"""EI versus LogEI identification diagnostics.

Mathematically LogEI = log(EI), a strictly increasing transform, so any solver
that only uses the *ordering* of acquisition values (Sobol argmax, GA with
tournament/elitism, CMA-ES ranking) makes identical decisions on both -- *if*
the computed orderings agree.  In float64 they can disagree in three ways,
each measured here rather than assumed:

1. **Exact ties under EI** that LogEI resolves (EI underflows to 0.0 for
   u < ~-39): ordinal solvers break ties by position, LogEI by value.
2. **Strict inversions**: EI_i > EI_j but LogEI_i < LogEI_j (or vice versa),
   e.g. from cancellation in ``phi(u) + u Phi(u)`` for moderately negative u, or
   from BoTorch's piecewise LogEI evaluation.
3. **Non-rank criteria inside the solver** (stopping tolerances on raw values,
   gradient magnitudes): measured by comparing paired solver runs
   (:func:`paired_trajectory_divergence`).
"""
from __future__ import annotations

import numpy as np


def pairwise_order_stats(ei: np.ndarray, logei: np.ndarray, max_n: int = 4096) -> dict[str, float]:
    """Counts over unordered pairs (i < j) of the probe points."""
    ei = np.asarray(ei, dtype=float)[:max_n]
    lg = np.asarray(logei, dtype=float)[:max_n]
    n = ei.size
    iu = np.triu_indices(n, 1)
    de = np.sign(ei[:, None] - ei[None, :])[iu]
    dl = np.sign(lg[:, None] - lg[None, :])[iu]
    n_pairs = de.size
    inversions = int(np.sum(de * dl < 0))
    ei_tie_logei_strict = int(np.sum((de == 0) & (dl != 0)))
    logei_tie_ei_strict = int(np.sum((dl == 0) & (de != 0)))
    both_tie = int(np.sum((de == 0) & (dl == 0)))
    return {
        "n_points": int(n), "n_pairs": int(n_pairs),
        "strict_inversions": inversions,
        "ei_ties_resolved_by_logei": ei_tie_logei_strict,
        "logei_ties_resolved_by_ei": logei_tie_ei_strict,
        "ties_both": both_tie,
        "frac_pairs_order_identical": float(np.mean(de == dl)) if n_pairs else float("nan"),
    }


def argmax_agreement(ei: np.ndarray, logei: np.ndarray) -> dict[str, object]:
    ei = np.asarray(ei, dtype=float)
    lg = np.asarray(logei, dtype=float)
    am_ei, am_lg = int(np.argmax(ei)), int(np.argmax(lg))
    n_ei_max = int(np.sum(ei == ei[am_ei]))
    return {"argmax_ei": am_ei, "argmax_logei": am_lg, "argmax_equal": am_ei == am_lg,
            "n_tied_at_ei_max": n_ei_max, "ei_max_is_zero": bool(ei[am_ei] == 0.0)}


def paired_trajectory_divergence(X_ei: np.ndarray, X_logei: np.ndarray, atol: float = 0.0) -> dict[str, object]:
    """First evaluation index at which two solver runs (same seed, EI vs LogEI) query different points."""
    n = min(len(X_ei), len(X_logei))
    if n == 0:
        return {"first_divergence": None, "n_compared": 0, "identical": len(X_ei) == len(X_logei)}
    diff = np.max(np.abs(np.asarray(X_ei[:n]) - np.asarray(X_logei[:n])), axis=1) > atol
    first = int(np.argmax(diff)) if diff.any() else None
    return {"first_divergence": first, "n_compared": int(n),
            "identical": first is None and len(X_ei) == len(X_logei),
            "len_ei": int(len(X_ei)), "len_logei": int(len(X_logei))}
