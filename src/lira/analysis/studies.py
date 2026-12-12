"""Study-level analyses (G1-G4) used by the notebooks.  Inputs are the tidy frames
from :mod:`lira.analysis.aggregation`; outputs are DataFrames (no plotting here)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from lira.analysis import aggregation as agg
from lira.landscape.features import FEATURE_NAMES

SOLVERS = ("lbfgsb", "ga", "cmaes", "sobol")
TIE_TOL = 1e-6


@dataclass
class SolveData:
    results: list
    runs: pd.DataFrame          # with M_hat, log_gap, rel_ei_loss
    refs: pd.DataFrame
    feats: pd.DataFrame
    ctx: pd.DataFrame
    divergence: pd.DataFrame
    probe_order: pd.DataFrame
    failures: pd.DataFrame


def load_solve(exp_dir: str | Path) -> SolveData:
    res = agg.load_results(exp_dir)
    runs = agg.solve_runs_frame(res)
    refs = agg.reference_frame(res)
    runs = agg.add_gaps(runs, agg.reference_max(runs, refs))
    return SolveData(res, runs, refs, agg.features_frame(res), agg.context_frame(res), agg.divergence_frame(res),
                     agg.probe_order_frame(res), agg.load_failures(exp_dir))


# ---------------------------------------------------------------------- G1
def g1_gap_summary(runs: pd.DataFrame, by: tuple[str, ...] = ("acquisition", "solver_key")) -> pd.DataFrame:
    def f(g: pd.DataFrame) -> pd.Series:
        r = g["rel_ei_loss"]
        return pd.Series({"n": len(g), "mean_rel_loss": r.mean(), "median_rel_loss": r.median(),
                          "q90_rel_loss": r.quantile(0.9), "frac_loss_gt_1pct": (r > 0.01).mean(),
                          "frac_loss_gt_10pct": (r > 0.10).mean(), "median_log_gap": g["log_gap"].median(),
                          "frac_status_error": (g["status"] == "error").mean(),
                          "median_runtime_s": g["runtime_s"].median()})
    return runs.groupby(list(by)).apply(f, include_groups=False).reset_index()


def g1_function_level(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean rel. EI loss per function x dim x acquisition x solver (replicates and problems averaged)."""
    return runs.groupby(["function_group", "dim", "acquisition", "solver_key"], as_index=False)["rel_ei_loss"].mean()


# ---------------------------------------------------------------------- G2
def instance_table(runs: pd.DataFrame, budget: int = 2000, probe_size: int = 256) -> pd.DataFrame:
    r = runs[(runs["budget"] == budget) & (runs["probe_size"] == probe_size)]
    wide = r.pivot_table(index=["problem_id", "function_group", "dim", "acquisition", "rep"], columns="solver_key",
                         values="rel_ei_loss", aggfunc="first").reset_index()
    L = wide[list(SOLVERS)].to_numpy()
    best = L.min(axis=1)
    winners = []
    for row, b in zip(L, best):
        w = [s for s, v in zip(SOLVERS, row) if v <= b + TIE_TOL]
        winners.append(w[0] if len(w) == 1 else "tie:" + "+".join(w))
    wide["winner"] = winners
    wide["vbs_loss"] = best
    wide["n_tied_best"] = [(row <= b + TIE_TOL).sum() for row, b in zip(L, best)]
    return wide


def g2_sbs_vbs(inst: pd.DataFrame, unit: str = "function_group") -> pd.DataFrame:
    """Per acquisition: mean loss of every fixed solver and of the VBS, averaged within units first."""
    rows = []
    for acq, g in inst.groupby("acquisition"):
        per_unit = g.groupby(unit)[[*SOLVERS, "vbs_loss"]].mean()
        m = per_unit.mean()
        sbs = min(SOLVERS, key=lambda s: m[s])
        rows.append({"acquisition": acq, **{f"mean_{s}": m[s] for s in SOLVERS}, "mean_vbs": m["vbs_loss"],
                     "sbs": sbs, "sbs_minus_vbs": m[sbs] - m["vbs_loss"], "n_units": len(per_unit),
                     "n_instances": len(g), "frac_instances_all_tied": float((g["n_tied_best"] == 4).mean())})
    return pd.DataFrame(rows)


def g2_winner_shares(inst: pd.DataFrame, by: tuple[str, ...] = ("acquisition", "dim")) -> pd.DataFrame:
    return (inst.groupby(list(by))["winner"].value_counts(normalize=True).rename("share").reset_index())


def g2_winner_stability(inst: pd.DataFrame) -> pd.DataFrame:
    """Is the winner a property of the problem?  Agreement of winners across replicates of the same problem,
    compared with the agreement expected if winners were drawn independently from their marginal shares."""
    rows = []
    for acq, g in inst.groupby("acquisition"):
        piv = g.pivot_table(index="problem_id", columns="rep", values="winner", aggfunc="first").dropna()
        if piv.shape[1] < 2:
            continue
        agree = []
        for _, row in piv.iterrows():
            v = list(row)
            agree.append(np.mean([v[i] == v[j] for i in range(len(v)) for j in range(i + 1, len(v))]))
        shares = g["winner"].value_counts(normalize=True)
        rows.append({"acquisition": acq, "n_problems": len(piv), "pairwise_agreement": float(np.mean(agree)),
                     "chance_agreement": float((shares**2).sum()),
                     "frac_problems_all_reps_same": float(np.mean([len(set(r)) == 1 for r in piv.to_numpy()]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- G3
def g3_paired_quality(runs: pd.DataFrame) -> pd.DataFrame:
    """Per (problem, rep, solver): LogEI-yardstick value of the EI run minus that of the LogEI run."""
    piv = runs.pivot_table(index=["problem_id", "function_group", "dim", "rep", "solver_key"], columns="acquisition",
                           values="logei_at_best", aggfunc="first").reset_index()
    piv["delta_ei_minus_logei"] = piv["ei"] - piv["logei"]
    return piv


def g3_summary(div: pd.DataFrame, paired: pd.DataFrame, order: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s, g in div.groupby("solver_key"):
        p = paired[paired["solver_key"] == s]["delta_ei_minus_logei"]
        rows.append({"solver": s, "n_pairs": len(g), "frac_identical_trajectory": g["identical"].mean(),
                     "median_first_divergence": g["first_divergence"].dropna().median(),
                     "frac_same_final_value": float((p.abs() <= 0).mean()),
                     "frac_ei_worse": float((p < -1e-9).mean()), "frac_ei_better": float((p > 1e-9).mean()),
                     "median_delta_when_differs": float(p[p.abs() > 1e-9].median()) if (p.abs() > 1e-9).any() else 0.0})
    out = pd.DataFrame(rows)
    if len(order):
        out.attrs["probe_strict_inversions_total"] = int(order["strict_inversions"].sum())
        out.attrs["probe_frac_problems_with_inversion"] = float((order["strict_inversions"] > 0).mean())
        out.attrs["probe_frac_problems_with_ei_ties"] = float((order["ei_ties_resolved_by_logei"] > 0).mean())
    return out


def g3_by_plateau(div: pd.DataFrame, order: pd.DataFrame) -> pd.DataFrame:
    """Identity rate split by whether the probe saw an EI exact-zero plateau."""
    m = div.merge(order[["problem_id", "ei_frac_zero"]], on="problem_id", how="left")
    m["plateau"] = np.where(m["ei_frac_zero"] > 0, "EI has exact zeros", "no exact zeros")
    return m.groupby(["solver_key", "plateau"])["identical"].agg(["mean", "size"]).reset_index()


# ---------------------------------------------------------------------- G4
def g4_nan_rates(feats: pd.DataFrame, probe_size: int = 256) -> pd.Series:
    f = feats[feats["probe_size"] == probe_size]
    return f[list(FEATURE_NAMES)].isna().mean().sort_values(ascending=False)


def icc1(values: pd.DataFrame, group_col: str, value_col: str) -> float:
    """One-way random-effects ICC(1) across repeated probes of the same problem."""
    g = values.dropna(subset=[value_col]).groupby(group_col)[value_col]
    k = g.size().median()
    if not np.isfinite(k) or k < 2:
        return np.nan
    grand = values[value_col].mean()
    n = g.ngroups
    msb = (g.size() * (g.mean() - grand) ** 2).sum() / max(n - 1, 1)
    msw = g.apply(lambda x: ((x - x.mean()) ** 2).sum()).sum() / max((g.size() - 1).sum(), 1)
    den = msb + (k - 1) * msw
    return float((msb - msw) / den) if den > 0 else np.nan


def g4_reproducibility(feats: pd.DataFrame, probe_size: int = 256) -> pd.DataFrame:
    f = feats[feats["probe_size"] == probe_size]
    return pd.DataFrame({"feature": list(FEATURE_NAMES),
                         "icc_probe_seed": [icc1(f, "problem_id", n) for n in FEATURE_NAMES]}).sort_values("icc_probe_seed")


def g4_probe_size_sensitivity(feats: pd.DataFrame, reference_size: int = 1024, seed_index: int = 0) -> pd.DataFrame:
    f = feats[feats["probe_seed_index"] == seed_index]
    ref = f[f["probe_size"] == reference_size].set_index("problem_id")
    rows = []
    for P, g in f.groupby("probe_size"):
        if P == reference_size:
            continue
        g = g.set_index("problem_id")
        g = g.loc[ref.index.intersection(g.index)]
        for n in FEATURE_NAMES:
            a, b = g[n], ref.loc[g.index, n]
            ok = a.notna() & b.notna()
            r = spearmanr(a[ok], b[ok]).statistic if ok.sum() > 5 and a[ok].nunique() > 1 and b[ok].nunique() > 1 else np.nan
            rows.append({"probe_size": P, "feature": n, "spearman_vs_ref": r})
    return pd.DataFrame(rows)
