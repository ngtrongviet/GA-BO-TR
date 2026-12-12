"""Leakage-free evaluation of selectors.

Splits are always by ``function_group`` (one BBOB function = all its instances,
dimensions, outer seeds, outer iterations, acquisitions and replicates), so that
no frozen problem from a test function -- or a correlated sibling of it -- is
ever seen in training or in hyper-parameter tuning.

Reported per test instance: the loss of the selector's choice, of the training
single-best solver (SBS, re-fitted per fold) and of the per-instance oracle (VBS).
The VBS is an *oracle bound*, never an implementable method.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from lira.selection.selector import _chosen_loss, make_selector, table_matrices, tune_and_fit


def _fold_eval(train: pd.DataFrame, test: pd.DataFrame, families: Sequence[str], feature_sets: dict[str, Sequence[str]],
               solvers: list[str], fold: str, seed: int, tune: bool) -> list[pd.DataFrame]:
    outs = []
    _, L_te = table_matrices(test, [], solvers)
    vbs = L_te.min(axis=1)
    sbs_sel = make_selector("sbs", solvers, [], seed).fit(*table_matrices(train, [], solvers))
    sbs_loss = _chosen_loss(L_te, sbs_sel.predict(np.zeros((len(test), 0))), solvers)
    base = test[["problem_id", "acquisition", "rep", "function_group", "generator", "dim"]].copy()
    base["fold"] = fold
    base["vbs_loss"] = vbs
    base["sbs_loss"] = sbs_loss
    base["sbs_choice"] = sbs_sel.sbs_
    for fs_name, fnames in feature_sets.items():
        fnames = list(fnames)
        X_tr, L_tr = table_matrices(train, fnames, solvers)
        X_te, _ = table_matrices(test, fnames, solvers)
        for fam in families:
            if fam == "sbs":
                continue
            if tune:
                sel, info = tune_and_fit(fam, X_tr, L_tr, train["function_group"].to_numpy(), solvers, fnames, seed)
            else:
                sel, info = make_selector(fam, solvers, fnames, seed).fit(X_tr, L_tr), {}
            choice = sel.predict(X_te)
            o = base.copy()
            o["selector"] = fam
            o["feature_set"] = fs_name
            o["choice"] = choice
            o["sel_loss"] = _chosen_loss(L_te, choice, solvers)
            o["chosen_hp"] = str(info.get("chosen_hp", {}))
            outs.append(o)
    return outs


def leave_one_group_out(table: pd.DataFrame, families: Sequence[str], feature_sets: dict[str, Sequence[str]],
                        solvers: list[str], seed: int = 0, tune: bool = True,
                        groups: Iterable[str] | None = None) -> pd.DataFrame:
    outs: list[pd.DataFrame] = []
    for g in groups or sorted(table["function_group"].unique()):
        te = table["function_group"] == g
        outs += _fold_eval(table[~te], table[te], families, feature_sets, solvers, f"lofo:{g}", seed, tune)
    return pd.concat(outs, ignore_index=True)


def holdout_splits(table: pd.DataFrame, families: Sequence[str], feature_sets: dict[str, Sequence[str]],
                   solvers: list[str], strata: dict[str, list[int]] | None, n_repeats: int = 5, seed: int = 0,
                   tune: bool = True) -> pd.DataFrame:
    """Repeated held-out-function splits; with BBOB ``strata`` one function per class is held out."""
    rng = np.random.default_rng(seed)
    groups = sorted(table["function_group"].unique())
    outs: list[pd.DataFrame] = []
    for r in range(n_repeats):
        if strata:
            test_groups = [f"bbob-f{int(rng.choice(fids)):02d}" for fids in strata.values()]
        else:
            test_groups = list(rng.choice(groups, size=max(1, len(groups) // 5), replace=False))
        te = table["function_group"].isin(test_groups)
        if te.sum() == 0 or (~te).sum() == 0:
            continue
        outs += _fold_eval(table[~te], table[te], families, feature_sets, solvers, f"holdout{r}:{'+'.join(test_groups)}",
                           seed + r, tune)
    return pd.concat(outs, ignore_index=True) if outs else pd.DataFrame()


def cross_generator(train: pd.DataFrame, test: pd.DataFrame, families: Sequence[str],
                    feature_sets: dict[str, Sequence[str]], solvers: list[str], seed: int = 0, tune: bool = True) -> pd.DataFrame:
    overlap = set(train["function_group"]) & set(test["function_group"])
    if overlap:
        raise ValueError(f"train/test share function groups: {sorted(overlap)[:5]}")
    return pd.concat(_fold_eval(train, test, families, feature_sets, solvers, "cross_generator", seed, tune),
                     ignore_index=True)


def summarise(preds: pd.DataFrame, unit: str = "function_group") -> pd.DataFrame:
    """Mean losses per (selector, feature set), first averaged within the statistical unit."""
    cols = ["sel_loss", "sbs_loss", "vbs_loss"]
    per_unit = preds.groupby(["selector", "feature_set", unit], as_index=False)[cols].mean()
    s = per_unit.groupby(["selector", "feature_set"], as_index=False)[cols].mean()
    s["gap_closed"] = (s["sbs_loss"] - s["sel_loss"]) / (s["sbs_loss"] - s["vbs_loss"]).replace(0, np.nan)
    s["n_units"] = per_unit.groupby(["selector", "feature_set"]).size().to_numpy()
    return s.sort_values("sel_loss")


def per_unit_losses(preds: pd.DataFrame, unit: str = "function_group") -> pd.DataFrame:
    return preds.groupby(["selector", "feature_set", unit], as_index=False)[["sel_loss", "sbs_loss", "vbs_loss"]].mean()


def describe_choices(preds: pd.DataFrame) -> pd.DataFrame:
    return (preds.groupby(["selector", "feature_set"])["choice"].value_counts(normalize=True)
            .rename("share").reset_index())


def feature_importance(table: pd.DataFrame, feature_names: list[str], solvers: list[str], seed: int = 0,
                       n_repeats: int = 10) -> pd.DataFrame:
    """Grouped-CV permutation importance of a random-forest selector (loss increase when a feature is permuted)."""
    from sklearn.model_selection import GroupKFold

    X, L = table_matrices(table, feature_names, solvers)
    groups = table["function_group"].to_numpy()
    rng = np.random.default_rng(seed)
    k = min(5, len(np.unique(groups)))
    rows: list[dict[str, Any]] = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=k).split(X, groups=groups)):
        sel = make_selector("rf", solvers, feature_names, seed).fit(X[tr], L[tr])
        base = _chosen_loss(L[te], sel.predict(X[te]), solvers).mean()
        for j, n in enumerate(feature_names):
            inc = []
            for _ in range(n_repeats):
                Xp = X[te].copy()
                Xp[:, j] = Xp[rng.permutation(len(te)), j]
                inc.append(_chosen_loss(L[te], sel.predict(Xp), solvers).mean() - base)
            rows.append({"fold": fold, "feature": n, "loss_increase": float(np.mean(inc))})
    df = pd.DataFrame(rows)
    return df.groupby("feature", as_index=False)["loss_increase"].agg(["mean", "std"]).sort_values("mean", ascending=False)
