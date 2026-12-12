"""Acquisition-landscape features computed from a Sobol probe.

Classical ELA features were designed for objective functions; an acquisition
landscape is different (non-negative, often numerically flat, peaked near the
incumbent, values spanning hundreds of orders of magnitude).  The features
below are therefore defined on the *LogEI* scale (finite everywhere in float64)
plus explicit EI-scale *degeneracy* features (exact zeros, ties), posterior
features (u, sigma) and spatial features on TR-normalised coordinates.

The same feature vector is used whether the solver will optimise EI or LogEI:
both come from one posterior evaluation per probe point; the acquisition type is
a *context* feature.  Every feature is documented in ``FEATURE_DOCS`` (name ->
(group, definition, interpretation)); ``docs/landscape_features.md`` is
generated from it.  Undefined features are NaN, never silently 0.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import kurtosis, skew, spearmanr

from lira.landscape.probing import Probe

EI_SUBNORMAL = np.finfo(float).tiny          # 2.2e-308
U_UNDERFLOW = -38.0                          # float64 EI underflows to 0/subnormal below about u = -38

FEATURE_DOCS: dict[str, tuple[str, str, str]] = {
    # ---- distribution of LogEI values
    "lei_max": ("distribution", "max_i LogEI(x_i)", "Best probe value (log units); absolute level of attainable improvement."),
    "lei_mean": ("distribution", "mean_i LogEI(x_i)", "Average log acquisition level."),
    "lei_std": ("distribution", "std_i LogEI(x_i)", "Spread of the log acquisition; ~0 means a flat landscape."),
    "lei_q05": ("distribution", "5 % quantile of LogEI", "Lower tail level."),
    "lei_q25": ("distribution", "25 % quantile of LogEI", ""),
    "lei_q50": ("distribution", "median LogEI", ""),
    "lei_q75": ("distribution", "75 % quantile of LogEI", ""),
    "lei_q95": ("distribution", "95 % quantile of LogEI", ""),
    "lei_iqr": ("distribution", "q75 - q25 of LogEI", "Robust spread."),
    "lei_top_gap": ("distribution", "max - q95 of LogEI", "How much the best probe point stands out (peakedness)."),
    "lei_max_minus_median": ("distribution", "max - median of LogEI", "Dynamic range between typical and best point (log units)."),
    "lei_skew": ("distribution", "sample skewness of LogEI", "Asymmetry; strongly positive = few high peaks over a low floor."),
    "lei_kurt": ("distribution", "excess kurtosis of LogEI", "Tail heaviness of the log-acquisition distribution."),
    # ---- EI-scale degeneracy / concentration
    "ei_frac_zero": ("ei_scale", "fraction of probe points with EI == 0.0 exactly (float64)", "Plateau of exact ties under EI (u < ~-39)."),
    "ei_frac_subnormal": ("ei_scale", "fraction with 0 < EI < 2.2e-308", "Points whose EI is representable only as subnormal."),
    "ei_frac_tiny_rel": ("ei_scale", "fraction with EI < 1e-12 * max EI", "Effectively-zero region relative to the peak."),
    "ei_top1pct_mass": ("ei_scale", "sum of top-1 % EI values / sum of EI", "Mass concentration (1 = one dominant peak). NaN if all EI are 0."),
    "ei_eff_support": ("ei_scale", "exp(H(p))/n with p = EI / sum EI", "Effective fraction of points carrying EI mass. NaN if all 0."),
    "ei_frac_unique": ("ei_scale", "#distinct EI values / n", "Tie structure under EI (rank-information available to ordinal solvers)."),
    "lei_frac_unique": ("ei_scale", "#distinct LogEI values / n", "Tie structure under LogEI."),
    "frac_nonfinite": ("ei_scale", "fraction of non-finite EI or LogEI values", "Numerical failures (should be 0)."),
    # ---- posterior anatomy
    "u_max": ("posterior", "max_i u_i, u = (mu - best_f)/sigma", "Best standardised improvement; >0 means a predicted improvement exists."),
    "u_q50": ("posterior", "median u", "Typical standardised improvement."),
    "u_q05": ("posterior", "5 % quantile of u", ""),
    "u_frac_underflow": ("posterior", "fraction with u < -38", "Fraction of the TR where EI is numerically 0/subnormal."),
    "u_frac_positive": ("posterior", "fraction with u > 0", "Fraction of the TR with predicted improvement."),
    "sigma_cv": ("posterior", "std(sigma) / mean(sigma)", "Heterogeneity of posterior uncertainty in the TR."),
    "log_sigma_rel": ("posterior", "log10(median sigma / std(y_train))", "Uncertainty relative to the observed objective spread."),
    "mu_range_over_sigma": ("posterior", "(max mu - min mu) / median sigma", "Mean variation vs. uncertainty: exploitation- vs exploration-dominated."),
    "corr_mu_sigma": ("posterior", "Spearman(mu, sigma)", "Coupling between predicted value and uncertainty."),
    # ---- spatial structure (TR-normalised coordinates)
    "nn_autocorr": ("spatial", "Pearson corr of LogEI(x_i) and LogEI(nn(x_i))", "Smoothness at probe resolution (1 = smooth, ~0 = rugged)."),
    "frac_local_max": ("spatial", "fraction of points exceeding all of their k = 2d nearest neighbours", "Multimodality proxy (kNN-graph local maxima)."),
    "n_local_max": ("spatial", "number of kNN-graph local maxima", ""),
    "top_dispersion": ("spatial", "mean pairwise dist. of top-5 % points / mean pairwise dist. of all points", "ELA-dispersion analogue; small = single basin."),
    "n_top_clusters": ("spatial", "single-linkage clusters among top-10 % points at threshold 0.2 sqrt(d)", "Basin-count proxy."),
    "fdc": ("spatial", "Spearman(LogEI, distance to best probe point)", "Fitness-distance correlation; strongly negative = funnel."),
    "nb_dist_ratio": ("spatial", "mean nearest-better distance / mean nearest-neighbour distance", "NBC-type ratio; large = separated basins."),
    "best_dist_center": ("spatial", "|z_best - z_center| / sqrt(d)", "Distance of the best probe point from the TR centre (incumbent)."),
    "best_on_boundary": ("spatial", "fraction of coordinates of z_best within 0.02 of the TR boundary", "Optimum pushed to the TR boundary."),
    # ---- optional gradient features (only when computed; cost charged as gradient evaluations)
    "log10_grad_logei_q50": ("gradient", "log10 median ||grad LogEI|| at the top-m probe points", "Steepness near the best region."),
    "grad_ei_frac_zero": ("gradient", "fraction of top-m probe points with ||grad EI|| == 0", "Vanishing EI gradients (L-BFGS-B stalls)."),
}

FEATURE_NAMES: tuple[str, ...] = tuple(k for k, v in FEATURE_DOCS.items() if v[0] != "gradient")
GRADIENT_FEATURE_NAMES: tuple[str, ...] = tuple(k for k, v in FEATURE_DOCS.items() if v[0] == "gradient")


def _q(a: np.ndarray, q: float) -> float:
    return float(np.quantile(a, q)) if a.size else math.nan


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else math.nan


def _mean_pairwise(Z: np.ndarray) -> float:
    n = Z.shape[0]
    if n < 2:
        return math.nan
    return float(pdist(Z).mean())


def compute_features(probe: Probe, y_train_std: float | None = None) -> dict[str, float]:
    """All non-gradient features (see ``FEATURE_DOCS``)."""
    t = probe.terms
    Z = probe.Z
    n, d = Z.shape
    L, E = t.logei, t.ei
    finite = np.isfinite(L) & np.isfinite(E)
    Lf = L[finite]
    f: dict[str, float] = {}

    # distribution (LogEI)
    if Lf.size:
        f.update(lei_max=float(Lf.max()), lei_mean=float(Lf.mean()), lei_std=float(Lf.std()),
                 lei_q05=_q(Lf, .05), lei_q25=_q(Lf, .25), lei_q50=_q(Lf, .5), lei_q75=_q(Lf, .75), lei_q95=_q(Lf, .95))
        f["lei_iqr"] = f["lei_q75"] - f["lei_q25"]
        f["lei_top_gap"] = f["lei_max"] - f["lei_q95"]
        f["lei_max_minus_median"] = f["lei_max"] - f["lei_q50"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f["lei_skew"] = float(skew(Lf)) if Lf.std() > 0 else math.nan
            f["lei_kurt"] = float(kurtosis(Lf)) if Lf.std() > 0 else math.nan

    # EI scale
    Ef = E[np.isfinite(E)]
    f["ei_frac_zero"] = float(np.mean(Ef == 0.0)) if Ef.size else math.nan
    f["ei_frac_subnormal"] = float(np.mean((Ef > 0) & (Ef < EI_SUBNORMAL))) if Ef.size else math.nan
    emax = float(Ef.max()) if Ef.size else 0.0
    f["ei_frac_tiny_rel"] = float(np.mean(Ef < 1e-12 * emax)) if emax > 0 else 1.0
    s = float(Ef.sum()) if Ef.size else 0.0
    if s > 0 and np.isfinite(s):
        k = max(1, int(round(0.01 * Ef.size)))
        f["ei_top1pct_mass"] = float(np.sort(Ef)[-k:].sum() / s)
        p = Ef[Ef > 0] / s
        f["ei_eff_support"] = float(np.exp(-(p * np.log(p)).sum()) / Ef.size)
    else:
        f["ei_top1pct_mass"] = math.nan
        f["ei_eff_support"] = math.nan
    f["ei_frac_unique"] = float(np.unique(Ef).size / max(Ef.size, 1))
    f["lei_frac_unique"] = float(np.unique(Lf).size / max(Lf.size, 1))
    f["frac_nonfinite"] = float(1.0 - finite.mean())

    # posterior anatomy
    u, mu, sg = t.u, t.mean, t.sigma
    f["u_max"] = float(np.max(u))
    f["u_q50"] = _q(u, .5)
    f["u_q05"] = _q(u, .05)
    f["u_frac_underflow"] = float(np.mean(u < U_UNDERFLOW))
    f["u_frac_positive"] = float(np.mean(u > 0))
    f["sigma_cv"] = float(sg.std() / sg.mean()) if sg.mean() > 0 else math.nan
    f["log_sigma_rel"] = (float(np.log10(np.median(sg) / y_train_std))
                          if y_train_std and y_train_std > 0 and np.median(sg) > 0 else math.nan)
    f["mu_range_over_sigma"] = float(np.ptp(mu) / np.median(sg)) if np.median(sg) > 0 else math.nan
    f["corr_mu_sigma"] = _safe_spearman(mu, sg)

    # spatial
    Zf, Lz = Z[finite], L[finite]
    m = Zf.shape[0]
    if m >= 4:
        tree = cKDTree(Zf)
        kq = min(m - 1, max(2, 2 * d))
        dist, idx = tree.query(Zf, k=kq + 1)
        nn = idx[:, 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ac = np.corrcoef(Lz, Lz[nn])[0, 1] if np.ptp(Lz) > 0 else math.nan
        f["nn_autocorr"] = float(ac) if np.isfinite(ac) else math.nan
        is_max = np.all(Lz[:, None] > Lz[idx[:, 1:]], axis=1)
        f["n_local_max"] = float(is_max.sum())
        f["frac_local_max"] = float(is_max.mean())
        order = np.argsort(-Lz, kind="stable")
        k5 = max(2, int(round(0.05 * m)))
        all_pd = _mean_pairwise(Zf)
        f["top_dispersion"] = _mean_pairwise(Zf[order[:k5]]) / all_pd if all_pd and all_pd > 0 else math.nan
        k10 = max(2, int(round(0.10 * m)))
        top10 = Zf[order[:k10]]
        if top10.shape[0] >= 2:
            lab = fcluster(linkage(top10, method="single"), t=0.2 * math.sqrt(d), criterion="distance")
            f["n_top_clusters"] = float(len(np.unique(lab)))
        else:
            f["n_top_clusters"] = 1.0
        zb = Zf[order[0]]
        f["fdc"] = _safe_spearman(Lz, np.linalg.norm(Zf - zb, axis=1))
        # nearest-better distances
        nb = np.full(m, np.nan)
        for rank, i in enumerate(order[1:], start=1):
            better = Zf[order[:rank]]
            nb[i] = np.min(np.linalg.norm(better - Zf[i], axis=1))
        nnd = dist[:, 1]
        f["nb_dist_ratio"] = float(np.nanmean(nb) / nnd.mean()) if nnd.mean() > 0 else math.nan
        if probe.center_z is not None:
            f["best_dist_center"] = float(np.linalg.norm(zb - probe.center_z) / math.sqrt(d))
        else:
            f["best_dist_center"] = math.nan
        f["best_on_boundary"] = float(np.mean((zb < 0.02) | (zb > 0.98)))
    for k_ in FEATURE_NAMES:
        f.setdefault(k_, math.nan)
    return {k_: f[k_] for k_ in FEATURE_NAMES}


def compute_gradient_features(fitted, X_top: np.ndarray) -> dict[str, float]:
    """Optional gradient features at given points (caller must charge the cost)."""
    from lira.surrogate.acquisitions import Acquisition

    _, g_l = Acquisition(fitted, "logei").values_and_grads(X_top)
    _, g_e = Acquisition(fitted, "ei").values_and_grads(X_top)
    nl = np.linalg.norm(g_l, axis=1)
    ne = np.linalg.norm(g_e, axis=1)
    return {"log10_grad_logei_q50": float(np.log10(np.median(nl))) if np.median(nl) > 0 else math.nan,
            "grad_ei_frac_zero": float(np.mean(ne == 0.0))}
