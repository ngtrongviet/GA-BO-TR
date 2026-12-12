"""Turn raw task results into tidy DataFrames.

Gap definitions (docs D-14; never called a "global" gap):

    M_hat(p)       = max LogEI found on frozen problem p by *any* run recorded for p
                     (all solvers, acquisitions, budgets, probes, replicates, and the
                     high-budget reference runs).  An empirical reference maximum.
    log_gap(run)   = M_hat(p) - LogEI(x_best(run))          >= 0, in nats of EI
    rel_ei_loss    = 1 - exp(-log_gap) = 1 - EI(x_best) / exp(M_hat)   in [0, 1]

Every solver's result is measured on the LogEI yardstick (LogEI of its returned
point), regardless of whether it optimised EI or LogEI, so EI runs that end on an
exact-zero plateau are still ranked.  ``rel_ei_loss`` is the primary loss: it is
bounded, interpretable ("fraction of the attainable EI lost") and not dominated by
the enormous log gaps of degenerate problems.  Sensitivity to the reference is
studied with :func:`reference_sensitivity`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lira.datasets.serialization import read_json


def load_results(exp_dir: str | Path) -> list[dict[str, Any]]:
    return [read_json(p)["result"] for p in sorted((Path(exp_dir) / "results").glob("*.json"))]


def load_failures(exp_dir: str | Path) -> pd.DataFrame:
    rows = [read_json(p) for p in sorted((Path(exp_dir) / "failed").glob("*.json"))]
    return pd.DataFrame([{k: r.get(k) for k in ("task_id", "task_type", "error", "time")} for r in rows])


_META = ("problem_id", "problem_spec", "generator", "function_group", "dim", "outer_seed", "outer_iteration",
         "n_train", "driver", "tr_length", "gp_fit_status")


def solve_runs_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        meta = {k: r.get(k) for k in _META}
        for run in r["runs"]:
            row = {**meta, **{k: v for k, v in run.items() if k not in ("convergence", "diagnostics", "anytime",
                                                                         "evals_by_tag", "x_best")}}
            row["seed_evals"] = run["evals_by_tag"].get("seed", 0) if run.get("evals_by_tag") else 0
            row["probe_evals"] = run["evals_by_tag"].get("probe", 0) if run.get("evals_by_tag") else 0
            conv = run.get("convergence", {}) or {}
            row["n_restarts"] = conv.get("n_restarts")
            row["stop_reasons"] = conv.get("stop_reasons")
            row["first_restart_message"] = conv.get("first_restart_message")
            for fr, v in (run.get("anytime") or {}).items():
                row[f"anytime_{fr}"] = v
            rows.append(row)
    return pd.DataFrame(rows)


def reference_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        for ref in r.get("reference", []):
            rows.append({"problem_id": r["problem_id"], "function_group": r["function_group"], "dim": r["dim"], **ref})
    return pd.DataFrame(rows)


def reference_max(runs: pd.DataFrame, refs: pd.DataFrame, use: str = "all") -> pd.Series:
    """M_hat per problem.  ``use``: 'all' (default), 'reference' (reference runs only),
    or 'runs' (main grid only)."""
    parts = []
    if use in ("all", "runs"):
        parts.append(runs.groupby("problem_id")["logei_at_best"].max())
    if use in ("all", "reference") and len(refs):
        parts.append(refs.groupby("problem_id")["logei_at_best"].max())
    return pd.concat(parts, axis=1).max(axis=1).rename("M_hat")


def add_gaps(runs: pd.DataFrame, m_hat: pd.Series) -> pd.DataFrame:
    df = runs.merge(m_hat, left_on="problem_id", right_index=True, how="left")
    df["log_gap"] = (df["M_hat"] - df["logei_at_best"]).clip(lower=0.0)
    df["rel_ei_loss"] = -np.expm1(-df["log_gap"])
    return df


def reference_sensitivity(runs: pd.DataFrame, refs: pd.DataFrame) -> pd.DataFrame:
    """How far does each candidate reference fall short of the overall M_hat?

    Rows: problem x reference variant, with ``shortfall = M_hat(all) - M_variant >= 0``
    (log units).  Variants: the main solver grid alone, each reference solver at
    its full budget, and each reference solver at 10/25/50 % of its budget (from
    its anytime trace; reference runs optimise LogEI, so trace values are LogEI).
    Small shortfalls for cheaper variants indicate that M_hat has stabilised.
    """
    base = reference_max(runs, refs, "all")
    parts = [pd.DataFrame({"variant": "main_grid_only",
                           "shortfall": base - runs.groupby("problem_id")["logei_at_best"].max()})]
    if len(refs):
        for key, g in refs.groupby("key"):
            g = g.set_index("problem_id")
            parts.append(pd.DataFrame({"variant": f"{key}@100%", "shortfall": base.loc[g.index] - g["logei_at_best"]}))
            for fr in ("0.1", "0.25", "0.5"):
                vals = g["anytime"].map(lambda a, fr=fr: a.get(fr, np.nan))
                parts.append(pd.DataFrame({"variant": f"{key}@{float(fr):.0%}", "shortfall": base.loc[g.index] - vals}))
    out = pd.concat(parts).rename_axis("problem_id").reset_index()
    out["shortfall"] = out["shortfall"].clip(lower=0.0)
    return out


def features_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        for f in r.get("features", []):
            rows.append({"problem_id": r["problem_id"], "function_group": r["function_group"], "dim": r["dim"],
                         "generator": r["generator"], "probe_size": f["probe_size"],
                         "probe_seed_index": f["probe_seed_index"], **f["features"]})
    return pd.DataFrame(rows)


def context_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([{"problem_id": r["problem_id"], **(r.get("context") or {})} for r in results])


def divergence_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        for dv in r.get("ei_logei_divergence", []):
            rows.append({"problem_id": r["problem_id"], "function_group": r["function_group"], "dim": r["dim"], **dv})
    return pd.DataFrame(rows)


def probe_order_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        for f in r.get("features", []):
            if "ei_logei_pairs" in f:
                rows.append({"problem_id": r["problem_id"], "function_group": r["function_group"], "dim": r["dim"],
                             "probe_size": f["probe_size"], **f["ei_logei_pairs"],
                             **{f"argmax_{k}": v for k, v in f["argmax"].items()},
                             "ei_frac_zero": f["features"]["ei_frac_zero"]})
    return pd.DataFrame(rows)


def closed_loop_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        f_opt = r.get("f_opt")
        best = np.asarray(r["best_values"], float)
        rows.append({"problem": r["problem"], "problem_name": r["problem_name"], "generator": r["generator"],
                     "function_group": r["function_group"], "dim": r["dim"], "seed": r["seed"],
                     "policy_key": r.get("policy_key", r["policy"]), "final_best": float(best[-1]),
                     "f_opt": f_opt, "final_regret": float(best[-1] - f_opt) if f_opt is not None else np.nan,
                     "auc_log_regret": float(np.mean(np.log10(np.maximum(best - f_opt, 1e-8)))) if f_opt is not None else np.nan,
                     "n_evals": len(r["y_history"]), "wall_time_s": r["wall_time_s"],
                     "n_gp_fit_failures": r["n_gp_fit_failures"], "n_restarts": r["n_restarts"],
                     "solver_counts": pd.Series([it["solver"] for it in r["iterations"]]).value_counts().to_dict(),
                     "mean_inner_runtime_s": float(np.mean([it["solver_runtime_s"] for it in r["iterations"]])),
                     "n_solver_errors": int(sum(it["solver_status"] == "error" for it in r["iterations"]))})
    return pd.DataFrame(rows)


def closed_loop_curves(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        f_opt = r.get("f_opt") or 0.0
        for i, b in enumerate(r["best_values"]):
            rows.append({"problem_name": r["problem_name"], "seed": r["seed"],
                         "policy_key": r.get("policy_key", r["policy"]), "step": i, "regret": b - f_opt})
    return pd.DataFrame(rows)
