"""Landscape features of the acquisition inside the trust region.

Scale features (stage A only) use EI/LogEI values.  Rank features use nothing
but the ranking of the probe values and the probe geometry, so they are
unchanged by every strictly increasing transform of the acquisition.
Distances are taken in box coordinates, where every side has length 1.
Definitions follow the feature table of the proposal; the choices it leaves
open are listed in docs/scientific_decisions.md (S-07 to S-10).
"""
from typing import Dict, List

import numpy as np
from scipy.spatial.distance import cdist, pdist

from .acquisition import Acquisition
from .solvers import Probe
from .utils import box_coords, spearman

N_GRAD = 10                                                  # gradient calls per LIRA probe

SCALE_FEATURES = ["tie_share", "grad_q25", "grad_q50", "grad_q75", "quad_r2"]
SHARED_FEATURES = ["basin_share", "mode_count"]              # rank-invariant, stages A and B
NBC_FEATURES = ["nbc_mean_ratio", "nbc_sd_ratio", "nbc_cor", "nbc_coeff_var", "nbc_indegree_cor"]
RANK_FEATURES = SHARED_FEATURES + NBC_FEATURES + ["dispersion", "ic_hmax", "ic_m0", "rank_dist_cor"]
STAGE_A_FEATURES = SCALE_FEATURES + SHARED_FEATURES
CONTEXT_FEATURES = ["ctx_box_over_ls", "ctx_n_in_box", "ctx_dim", "ctx_iter_share"]


# ── Nearest-better graph ────────────────────────────────────────────────
def nearest_better(D: np.ndarray, order: np.ndarray):
    """Index of and distance to the nearest better point.  The best point has -1 and nan."""
    n = len(order)
    R = D[np.ix_(order, order)].copy()
    R[np.triu_indices(n)] = np.inf                            # keep strictly better points only
    nb, dist = np.full(n, -1), np.full(n, np.nan)
    j = np.argmin(R[1:], axis=1)
    nb[order[1:]] = order[j]
    dist[order[1:]] = R[np.arange(1, n), j]
    return nb, dist


def chain_ends(D: np.ndarray, order: np.ndarray, nb, dist, phi: float = 1.5, cut: str = "nbc", k: int = 40):
    """End point of every point's nearest-better chain.

    Uncut, all chains end at the best point, so a cutting rule is needed:
    nbc  drop edges longer than phi times the mean edge (Preuss' nearest-better
         clustering).  Default, with phi = 1.5 instead of Preuss' 2: see S-07.
    knn  keep an edge only if the better point is among the k nearest
         neighbours, so chain ends are local maxima of the k-NN graph.
    """
    n = len(order)
    if cut == "nbc":
        keep = dist <= phi * np.nanmean(dist)
    elif cut == "knn":
        kth = np.partition(D, min(k, n - 1), axis=1)[:, min(k, n - 1)]   # column 0 is the point itself
        keep = dist <= kth
    else:
        raise ValueError(cut)
    end = np.arange(n)
    for i in order[1:]:                                       # best first, so end[nb[i]] is final
        if keep[i]:
            end[i] = end[nb[i]]
    return end


def information_content(Z: np.ndarray, ranks01: np.ndarray, seed: int, D: np.ndarray = None):
    """H_max and M_0 of Munoz et al. (2015) on ranks, along a nearest-neighbour walk."""
    n = len(Z)
    D = cdist(Z, Z) if D is None else D
    i = int(np.random.RandomState(seed).randint(n))
    free = np.ones(n, bool); free[i] = False
    walk = [i]
    for _ in range(n - 1):
        i = int(np.argmin(np.where(free, D[i], np.inf)))
        free[i] = False; walk.append(i)
    walk = np.array(walk)
    step = np.maximum(D[walk[:-1], walk[1:]], 1e-12)
    slope = np.diff(ranks01[walk]) / step
    eps = np.concatenate([[0.0], np.logspace(-5, 15, 200) * np.abs(slope).max() / 1e3])
    H = np.empty(len(eps))
    for m, e in enumerate(eps):
        s = np.where(slope > e, 1, np.where(slope < -e, -1, 0))
        a, b = s[:-1], s[1:]
        diff = a != b
        p = np.bincount((3 * (a + 1) + (b + 1))[diff], minlength=9) / len(a)
        p = p[p > 0]
        H[m] = -(p * np.log(p) / np.log(6)).sum()
    s0 = np.sign(slope); s0 = s0[s0 != 0]
    m0 = (1 + np.count_nonzero(np.diff(s0))) / len(slope) if len(s0) else 0.0
    return float(H.max()), float(m0)


def pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0


# ── Feature sets ────────────────────────────────────────────────────────
def rank_features(Z: np.ndarray, v: np.ndarray, seed: int = 0, cut: str = "nbc") -> Dict[str, float]:
    """All rank-invariant features of probe points Z (box coordinates) with values v."""
    from scipy.stats import rankdata
    n = len(v)
    order = np.argsort(-v, kind="stable")
    r = rankdata(-v)                                          # 1 = best; ties share a rank
    D = cdist(Z, Z)
    nb, dist = nearest_better(D, order)
    end = chain_ends(D, order, nb, dist, cut=cut)
    best = order[0]
    ends = np.unique(end)

    E = D + np.diag(np.full(n, np.inf))
    nn = E.min(axis=1)                                        # nearest neighbour, every point
    nbd = np.where(np.isnan(dist), nn, dist)                  # pflacco's convention for the best point
    ratio = nn / np.maximum(nbd, 1e-300)
    indeg = np.bincount(nb[nb >= 0], minlength=n)
    q = max(2, int(np.ceil(0.1 * n)))
    hmax, m0 = information_content(Z, r / n, seed, D)
    return {
        "basin_share": float(np.mean(end == best)),
        "mode_count": float(np.sum(r[ends] <= 0.25 * n)),
        "nbc_mean_ratio": float(nn.mean() / nbd.mean()),
        "nbc_sd_ratio": float(nn.std() / max(nbd.std(), 1e-300)),
        "nbc_cor": pearson(nn, nbd),
        "nbc_coeff_var": float(ratio.std(ddof=1) / max(ratio.mean(), 1e-300)),
        "nbc_indegree_cor": pearson(indeg, r),               # fitness replaced by its rank
        "dispersion": float(pdist(Z[order[:q]]).mean() / pdist(Z).mean()),
        "ic_hmax": hmax, "ic_m0": m0,
        "rank_dist_cor": spearman(r, D[best]),
    }


def quad_r2(Z: np.ndarray, v: np.ndarray) -> float:
    """Adjusted R2 of v ~ 1 + z_i + z_i^2 (2d+1 terms, so it exists at d = 20 and N_p = 64)."""
    n, d = Z.shape
    if n <= 2 * d + 2 or v.std() == 0:
        return float("nan")
    A = np.hstack([np.ones((n, 1)), Z - 0.5, (Z - 0.5) ** 2])
    res = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    return float(1 - (res @ res / (n - 2 * d - 1)) / (np.sum((v - v.mean()) ** 2) / (n - 1)))


def scale_features(acq: Acquisition, probe: Probe, lo, hi) -> Dict[str, float]:
    """Costs N_GRAD gradient calls; the caller charges them."""
    n = probe.n_sobol
    X, lei, width = probe.X[:n], probe.logei[:n], hi - lo
    log_acq = acq if acq.kind == "logei" else Acquisition(acq.gp, "logei")
    norms = [np.linalg.norm(log_acq.value_grad(X[i])[1] * width) for i in np.argsort(-lei, kind="stable")[:N_GRAD]]
    g = np.log10(np.maximum(norms, 1e-300))
    q25, q50, q75 = np.quantile(g, [0.25, 0.5, 0.75])
    return {"tie_share": float(np.mean(probe.ei[:n] == 0.0)), "grad_q25": float(q25), "grad_q50": float(q50),
            "grad_q75": float(q75), "quad_r2": quad_r2(box_coords(X, lo, hi), lei)}


def context_features(lo, hi, ls, length: float, n_in_box: int, d: int, iter_share: float) -> Dict[str, float]:
    return {"ctx_box_over_ls": box_over_ls(length, ls), "ctx_n_in_box": float(n_in_box), "ctx_dim": float(d),
            "ctx_iter_share": float(iter_share)}


def box_over_ls(length: float, ls: np.ndarray) -> float:
    """Box side over lengthscale.  Equal in every dimension before clipping, because
    the sides are L * ls_i / geomean(ls)."""
    return float(length / np.exp(np.mean(np.log(ls))))


def lira_features(acq: Acquisition, probe: Probe, lo, hi, seed: int = 0, cut: str = "nbc") -> Dict[str, float]:
    """phi_A and phi_B of Algorithm 1, on the Sobol points plus the archive points."""
    f = scale_features(acq, probe, lo, hi)
    f.update(rank_features(box_coords(probe.X, lo, hi), probe.logei, seed, cut))
    return f


# ── Comparison sets ─────────────────────────────────────────────────────
def order_disagreement(ei: np.ndarray, logei: np.ndarray) -> Dict[str, float]:
    """Share of probe pairs that computed EI orders differently from LogEI."""
    a, b = np.sign(ei[:, None] - ei[None]), np.sign(logei[:, None] - logei[None])
    iu = np.triu_indices(len(ei), 1)
    a, b = a[iu], b[iu]
    return {"pair_tied": float(np.mean((a == 0) & (b != 0))), "pair_inverted": float(np.mean(a * b < 0)),
            "pair_disagree": float(np.mean(a != b))}


def ela_features(Z: np.ndarray, v: np.ndarray, seed: int = 0) -> Dict[str, float]:
    """Standard pflacco features on raw values: the 'all-ELA' ablation, not used by LIRA."""
    import warnings
    import pandas as pd
    from pflacco import classical_ela_features as ela
    Xdf, y = pd.DataFrame(Z, columns=[f"x{i}" for i in range(Z.shape[1])]), pd.Series(v, name="y")
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn, kw in ((ela.calculate_ela_meta, {}), (ela.calculate_ela_distribution, {}),
                       (ela.calculate_dispersion, {}), (ela.calculate_nbc, {}), (ela.calculate_pca, {}),
                       (ela.calculate_information_content, {"seed": seed})):
            try:
                res = fn(Xdf, y, **kw)
            except Exception as e:                            # reported, not hidden: the column stays nan
                out[f"failed.{fn.__name__}"] = 1.0
                print(f"[ela] {fn.__name__} failed: {type(e).__name__}: {e}")
                continue
            out.update({k: float(x) for k, x in res.items() if "costs" not in k})
    return out


def feature_names(which: str, columns: List[str] = ()) -> List[str]:
    """Columns of a named feature set."""
    sets = {"stage_a": STAGE_A_FEATURES, "rank": RANK_FEATURES, "context": CONTEXT_FEATURES}
    if which in sets:
        return list(sets[which])
    if which == "all_ela":
        return sorted(c for c in columns if c.startswith(("ela_", "disp.", "nbc.", "pca.", "ic.")))
    raise ValueError(which)
