"""Selection dataset: one row per *instance* = (frozen problem, acquisition, replicate).

Each row holds
* landscape features of the probe used in that replicate (probe seed index == rep),
* context features of the frozen problem (+ ``is_logei``),
* the loss of every candidate solver in that replicate (default ``rel_ei_loss``),
* grouping columns (``function_group``, ``generator``, ``dim``) for leakage-free CV.
"""
from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from lira.bo.turbo import CONTEXT_FEATURE_NAMES
from lira.landscape.features import FEATURE_NAMES

BASE_SOLVERS: tuple[str, ...] = ("lbfgsb", "ga", "cmaes", "sobol")

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "context": tuple(CONTEXT_FEATURE_NAMES),
    "landscape": tuple(FEATURE_NAMES),
    "context+landscape": tuple(CONTEXT_FEATURE_NAMES) + tuple(FEATURE_NAMES),
}


def build_selection_table(runs: pd.DataFrame, feats: pd.DataFrame, ctx: pd.DataFrame, *, budget: int,
                          probe_size: int, solvers: Sequence[str] = BASE_SOLVERS,
                          loss: str = "rel_ei_loss") -> pd.DataFrame:
    r = runs[(runs["budget"] == budget) & (runs["probe_size"] == probe_size) & (runs["solver_key"].isin(solvers))]
    wide = r.pivot_table(index=["problem_id", "acquisition", "rep"], columns="solver_key", values=loss, aggfunc="first")
    missing = [s for s in solvers if s not in wide.columns]
    if missing:
        raise ValueError(f"no runs for solvers {missing}")
    wide = wide[list(solvers)].add_prefix("loss_").reset_index()
    n_before = len(wide)
    wide = wide.dropna()
    if len(wide) != n_before:
        # incomplete instances (a solver failed) are reported, not silently imputed
        wide.attrs["n_incomplete_dropped"] = n_before - len(wide)
    f = feats[feats["probe_size"] == probe_size].rename(columns={"probe_seed_index": "rep"})
    meta = runs.drop_duplicates("problem_id").set_index("problem_id")[["function_group", "generator", "dim",
                                                                       "outer_iteration", "driver"]]
    out = wide.merge(f.drop(columns=["function_group", "dim", "generator", "probe_size"]), on=["problem_id", "rep"],
                     how="left")
    out = out.merge(ctx, on="problem_id", how="left", suffixes=("", "_ctx"))
    out = out.merge(meta, left_on="problem_id", right_index=True, how="left", suffixes=("", "_meta"))
    out["is_logei"] = (out["acquisition"] == "logei").astype(float)
    if "dim_meta" in out:
        out = out.drop(columns=["dim_meta"])
    return out


def loss_columns(solvers: Sequence[str] = BASE_SOLVERS) -> list[str]:
    return [f"loss_{s}" for s in solvers]
