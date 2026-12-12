"""Paired statistics with explicit units of analysis.

Units (docs/experimental_protocol.md §5): repeated solver executions and probe
replicates are *nested* inside frozen problems, frozen problems inside outer
runs, outer runs inside function instances, instances inside BBOB functions.
Tests are run on the highest-level unit that is exchangeable for the claim
(usually the **function**, n = 24 for BBOB): lower levels are first averaged
within the unit with :func:`aggregate`.  Nothing here pools correlated
observations as if they were independent.

Ties: two paired values are tied if ``|a - b| <= tie_tol``.  Ties are reported
separately; the sign test excludes them; the Wilcoxon test uses the
``zero_method='wilcox'`` convention (zero differences dropped) and reports the
number of non-zero pairs actually tested.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon


def aggregate(df: pd.DataFrame, unit_cols: Sequence[str], value_cols: Sequence[str], how: str = "mean") -> pd.DataFrame:
    """Collapse nested replicates to one value per unit."""
    return df.groupby(list(unit_cols), as_index=False)[list(value_cols)].agg(how)


def win_loss_tie(a: np.ndarray, b: np.ndarray, tie_tol: float = 0.0, lower_is_better: bool = True) -> dict[str, int]:
    d = np.asarray(a, float) - np.asarray(b, float)
    if not lower_is_better:
        d = -d
    tie = np.abs(d) <= tie_tol
    return {"wins": int(np.sum((d < 0) & ~tie)), "losses": int(np.sum((d > 0) & ~tie)), "ties": int(tie.sum())}


def rank_biserial_paired(a: np.ndarray, b: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation (Kerby 2014) of d = a - b; range [-1, 1].
    Negative means a tends to be smaller (better, for losses)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = pd.Series(np.abs(d)).rank().to_numpy()
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size == 0 or b.size == 0:
        return math.nan
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (a.size * b.size))


def bootstrap_ci_mean_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, alpha: float = 0.05,
                           seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap CI of mean(a - b) over paired units."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if d.size == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def paired_test(a: np.ndarray, b: np.ndarray, tie_tol: float = 0.0, lower_is_better: bool = True,
                seed: int = 0) -> dict[str, float]:
    """Wilcoxon signed-rank + sign test + effect sizes + bootstrap CI for paired units."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    wlt = win_loss_tie(a, b, tie_tol, lower_is_better)
    d = a - b
    d_nt = d[np.abs(d) > tie_tol]
    if d_nt.size >= 1:
        try:
            p_w = float(wilcoxon(d_nt, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p_w = math.nan
    else:
        p_w = 1.0
    n_dec = wlt["wins"] + wlt["losses"]
    p_s = float(binomtest(wlt["wins"], n_dec, 0.5).pvalue) if n_dec > 0 else 1.0
    mean, lo, hi = bootstrap_ci_mean_diff(a, b, seed=seed)
    return {"n_units": int(a.size), "n_untied": int(d_nt.size), **wlt, "p_wilcoxon": p_w, "p_sign": p_s,
            "rank_biserial": rank_biserial_paired(a, b), "mean_a": float(a.mean()) if a.size else math.nan,
            "mean_b": float(b.mean()) if b.size else math.nan, "median_diff": float(np.median(d)) if d.size else math.nan,
            "mean_diff": mean, "mean_diff_ci_low": lo, "mean_diff_ci_high": hi}


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1); NaN stays NaN."""
    p = np.asarray(pvalues, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = pv.size
    if m == 0:
        return out
    order = np.argsort(pv)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * pv[i]))
        adj[i] = running
    out[ok] = adj
    return out


def compare_to_control(units: pd.DataFrame, unit_col: str, method_col: str, value_col: str, control: str,
                       tie_tol: float = 0.0, lower_is_better: bool = True) -> pd.DataFrame:
    """One-vs-control paired tests over units, Holm-corrected across methods."""
    wide = units.pivot_table(index=unit_col, columns=method_col, values=value_col, aggfunc="mean")
    rows = []
    for m in wide.columns:
        if m == control:
            continue
        pair = wide[[m, control]].dropna()
        rows.append({"method": m, "control": control, **paired_test(pair[m].to_numpy(), pair[control].to_numpy(),
                                                                     tie_tol, lower_is_better)})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_wilcoxon_holm"] = holm(df["p_wilcoxon"].to_numpy())
        df["p_sign_holm"] = holm(df["p_sign"].to_numpy())
    return df
