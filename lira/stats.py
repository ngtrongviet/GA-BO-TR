"""Statistics of the protocol.  The unit is a function, never a run.

Regrets are minimised.  A12 is oriented so that > 0.5 favours the first method.
"""
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata, wilcoxon

REGRET_FLOOR = 1e-8                       # COCO's final target: smaller regrets count as equal
TIE_TOL = 1e-12                           # a function ties when |A12 - 0.5| <= TIE_TOL


def a12(a: Sequence[float], b: Sequence[float]) -> float:
    """Vargha-Delaney: P(a < b) + P(a = b)/2 over all run pairs (smaller is better)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = rankdata(np.concatenate([a, b]))
    n, m = len(a), len(b)
    return float(1.0 - (r[:n].sum() - n * (n + 1) / 2) / (n * m))


def holm(p: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    m, order = len(p), np.argsort(p, kind="stable")
    adj = np.empty(m)
    adj[order] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    return adj


def final_values(runs: pd.DataFrame) -> pd.Series:
    """Final regret, floored at 1e-8; the raw best value where f_opt is unknown."""
    reg = np.maximum(runs["best"] - runs["f_opt"], REGRET_FLOOR)
    return reg.where(runs["f_opt"].notna(), runs["best"])


def unit_scores(runs: pd.DataFrame, a: str, b: str) -> pd.Series:
    """One score per function: the mean over its (dimension, instance) cells of A12(a, b).

    `a` and `b` are arm names.  Cells that lack either arm are an error, so a
    crashed run cannot silently drop out of a comparison.
    """
    df = runs.assign(final=final_values(runs))
    A, B = df[df.arm == a], df[df.arm == b]
    keys = ["unit", "dim", "instance", "budget"]
    ca, cb = A.groupby(keys)["final"].apply(np.array), B.groupby(keys)["final"].apply(np.array)
    if set(ca.index) != set(cb.index):
        raise ValueError(f"{a} and {b} cover different problems: {sorted(set(ca.index) ^ set(cb.index))[:5]} ...")
    s = pd.Series({k: a12(ca[k], cb[k]) for k in ca.index})
    s.index = pd.MultiIndex.from_tuples(s.index, names=keys)
    return s.groupby("unit").mean()


def paired_test(scores: np.ndarray, center: float = 0.5) -> Dict[str, float]:
    """Two-sided Wilcoxon signed-rank on score - center, with the sign test beside it."""
    x = np.asarray(scores, float) - center
    x = np.where(np.abs(x) <= TIE_TOL, 0.0, x)
    w, l = int((x > 0).sum()), int((x < 0).sum())
    if w + l == 0:
        return {"wins": 0, "losses": 0, "ties": len(x), "p_wilcoxon": 1.0, "p_sign": 1.0, "a12": center}
    return {"wins": w, "losses": l, "ties": int((x == 0).sum()),
            "p_wilcoxon": float(wilcoxon(x[x != 0], alternative="two-sided").pvalue),
            "p_sign": float(binomtest(w, w + l, 0.5).pvalue), "a12": float(np.mean(scores))}


def compare_family(runs: pd.DataFrame, pairs: List[tuple]) -> pd.DataFrame:
    """Each (a, b) pair over functions, Holm-adjusted within the family."""
    rows = [{"a": a, "b": b, **paired_test(unit_scores(runs, a, b).to_numpy())} for a, b in pairs]
    df = pd.DataFrame(rows)
    df["holm_wilcoxon"], df["holm_sign"] = holm(df.p_wilcoxon), holm(df.p_sign)
    return df


def power_by_resampling(scores: np.ndarray, n_units: int = 24, alpha: float = 0.05 / 3, n_boot: int = 2000,
                        seed: int = 0) -> float:
    """Chance that the two-sided Wilcoxon test favours `a` when functions are redrawn from the pilot.

    alpha defaults to Holm's first step among three primary tests.
    """
    rng, s = np.random.RandomState(seed), np.asarray(scores, float)
    hits = 0
    for _ in range(n_boot):
        t = paired_test(s[rng.randint(len(s), size=n_units)])
        hits += t["p_wilcoxon"] < alpha and t["a12"] > 0.5
    return hits / n_boot


def sign_test_wins_needed(n: int, alpha: float = 0.05 / 3) -> Optional[int]:
    """Smallest number of wins out of n (no ties) that is significant two-sided; None if no number is."""
    return next((w for w in range(n // 2, n + 1) if binomtest(w, n, 0.5).pvalue < alpha and w > n / 2), None)


# ── Anytime metrics ─────────────────────────────────────────────────────
TARGETS = np.logspace(2, -8, 51)          # COCO's 51 targets


def regret_curve(y: np.ndarray, f_opt: float) -> np.ndarray:
    return np.maximum(np.minimum.accumulate(y) - f_opt, REGRET_FLOOR)


def ecdf(curves: List[np.ndarray], targets: np.ndarray = TARGETS) -> np.ndarray:
    """Share of (run, target) pairs reached after each evaluation.  Curves share one length."""
    R = np.vstack(curves)
    return np.mean(R[:, :, None] <= targets[None, None, :] * (1 + 1e-12), axis=(0, 2))


def log_regret_auc(curve: np.ndarray) -> float:
    """Mean log10 regret over the run (area under the log-regret curve per evaluation)."""
    return float(np.mean(np.log10(curve)))


# ── Reliability ─────────────────────────────────────────────────────────
def icc(values: np.ndarray) -> float:
    """One-way random ICC(1,1): rows are problems, columns are probe seeds."""
    V = np.asarray(values, float)
    V = V[np.all(np.isfinite(V), axis=1)]
    n, k = V.shape
    if n < 2 or k < 2 or V.std() == 0:
        return float("nan")
    msb = k * np.var(V.mean(axis=1), ddof=1)
    msw = np.sum((V - V.mean(axis=1, keepdims=True)) ** 2) / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))
