"""Solver selectors.

All selectors map a feature matrix to one solver name per instance and are
trained *cost-sensitively*: the label is the per-instance best solver and the
sample weight is the loss range across solvers (instances where the choice does
not matter carry no weight).  Ties in the label (``|loss - min| <= tie_tol``)
are broken towards the solver with the lowest mean training loss (the single
best solver), so a selector never gets credit for an arbitrary tie order.

Families (no neural networks, by design):
  sbs           single best solver on the training data (a "best fixed" baseline)
  rule_apriori  hand-written rule fixed *before* looking at any data (docs D-15)
  tree2         depth-2 decision tree (interpretable learned rule)
  logreg        multinomial logistic regression (standardised features)
  rf            random-forest classifier
  gbt           histogram gradient-boosted trees
  rf_reg        per-solver random-forest loss regression, choose argmin
Hyper-parameters are tuned by *nested* grouped CV inside the training data only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SELECTOR_FAMILIES = ("sbs", "rule_apriori", "tree2", "logreg", "rf", "gbt", "rf_reg")


def labels_and_weights(L: np.ndarray, solvers: list[str], tie_tol: float) -> tuple[np.ndarray, np.ndarray, list[str]]:
    mean_loss = L.mean(axis=0)
    priority = list(np.argsort(mean_loss, kind="stable"))
    y = np.empty(L.shape[0], dtype=object)
    for i, row in enumerate(L):
        best = row.min()
        cand = [j for j in priority if row[j] <= best + tie_tol]
        y[i] = solvers[cand[0]]
    w = L.max(axis=1) - L.min(axis=1)
    return y, w, [solvers[j] for j in priority]


class Selector:
    family = "base"

    def __init__(self, solvers: list[str], feature_names: list[str], tie_tol: float = 1e-6, seed: int = 0,
                 **hp: Any):
        self.solvers, self.feature_names, self.tie_tol, self.seed, self.hp = list(solvers), list(feature_names), tie_tol, seed, hp
        self.sbs_: str | None = None

    def fit(self, X: np.ndarray, L: np.ndarray) -> Selector:
        self.sbs_ = self.solvers[int(np.argmin(L.mean(axis=0)))]
        self._fit(X, L)
        return self

    def _fit(self, X: np.ndarray, L: np.ndarray) -> None:
        pass

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_one(self, x: dict[str, float]) -> tuple[str, dict[str, Any]]:
        X = np.array([[x.get(n, np.nan) for n in self.feature_names]], dtype=float)
        return str(self.predict(X)[0]), {}


class SBSSelector(Selector):
    family = "sbs"

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self.sbs_] * len(X), dtype=object)


class AprioriRuleSelector(Selector):
    """Rule written before any experiment was run (docs D-15), from these hypotheses:
    * EI with a large exact-zero plateau -> ordinal, global search does not stall: Sobol;
    * several separated high-value regions (multimodal) -> GA;
    * a single smooth basin -> gradient refinement: L-BFGS-B;
    * otherwise (single basin, rugged / anisotropic) -> CMA-ES.
    Falls back to the SBS if a required feature is missing."""

    family = "rule_apriori"

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = {n: i for i, n in enumerate(self.feature_names)}
        out = []
        for row in X:
            def g(n: str, row: np.ndarray = row) -> float:
                return row[idx[n]] if n in idx else math.nan
            if g("is_logei") == 0.0 and g("ei_frac_zero") > 0.5 and "sobol" in self.solvers:
                out.append("sobol")
            elif g("n_top_clusters") >= 3 and "ga" in self.solvers:
                out.append("ga")
            elif g("n_top_clusters") == 1 and g("nn_autocorr") > 0.9 and "lbfgsb" in self.solvers:
                out.append("lbfgsb")
            elif np.isfinite(g("n_top_clusters")) and "cmaes" in self.solvers:
                out.append("cmaes")
            else:
                out.append(self.sbs_)
        return np.array(out, dtype=object)


_CLF_GRIDS: dict[str, list[dict[str, Any]]] = {
    "tree2": [{"min_samples_leaf": m} for m in (5, 20)],
    "logreg": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "rf": [{"min_samples_leaf": m, "max_features": f} for m in (1, 5) for f in ("sqrt", 0.5)],
    "gbt": [{"learning_rate": lr, "max_depth": md} for lr in (0.05, 0.2) for md in (3, None)],
    "rf_reg": [{"min_samples_leaf": m} for m in (1, 5)],
}


def _make_estimator(family: str, seed: int, **hp: Any):
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    if family == "tree2":
        return make_pipeline(imp, DecisionTreeClassifier(max_depth=2, random_state=seed, **hp))
    if family == "logreg":
        return make_pipeline(imp, StandardScaler(), LogisticRegression(max_iter=5000, random_state=seed, **hp))
    if family == "rf":
        return make_pipeline(imp, RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1, **hp))
    if family == "gbt":
        return make_pipeline(imp, HistGradientBoostingClassifier(random_state=seed, max_iter=200, **hp))
    if family == "rf_reg":
        return make_pipeline(imp, RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=1, **hp))
    raise ValueError(family)


class SklearnSelector(Selector):
    def __init__(self, family: str, *args: Any, **kw: Any):
        super().__init__(*args, **kw)
        self.family = family
        self.model_: Any = None
        self.constant_: str | None = None

    def _fit(self, X: np.ndarray, L: np.ndarray) -> None:
        if self.family == "rf_reg":
            self.model_ = clone(_make_estimator("rf_reg", self.seed, **self.hp)).fit(X, L)
            return
        y, w, _ = labels_and_weights(L, self.solvers, self.tie_tol)
        if len(set(y)) < 2 or w.sum() <= 0:
            self.constant_ = str(y[0]) if len(y) else self.sbs_
            return
        est = _make_estimator(self.family, self.seed, **self.hp)
        last = est.steps[-1][0]
        est.fit(X, y.astype(str), **{f"{last}__sample_weight": w + 1e-12})
        self.model_ = est

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.constant_ is not None:
            return np.array([self.constant_] * len(X), dtype=object)
        if self.family == "rf_reg":
            pred = self.model_.predict(X)
            return np.array([self.solvers[j] for j in np.argmin(pred, axis=1)], dtype=object)
        return self.model_.predict(X).astype(object)

    def scores(self, X: np.ndarray) -> dict[str, np.ndarray]:
        if self.constant_ is not None or self.model_ is None:
            return {}
        if self.family == "rf_reg":
            return dict(zip(self.solvers, self.model_.predict(X).T))
        proba = self.model_.predict_proba(X)
        return dict(zip(self.model_.classes_, proba.T))

    def predict_one(self, x: dict[str, float]) -> tuple[str, dict[str, Any]]:
        X = np.array([[x.get(n, np.nan) for n in self.feature_names]], dtype=float)
        s = {k: float(v[0]) for k, v in self.scores(X).items()}
        return str(self.predict(X)[0]), {"scores": s}


def make_selector(family: str, solvers: list[str], feature_names: list[str], seed: int = 0, tie_tol: float = 1e-6,
                  **hp: Any) -> Selector:
    if family == "sbs":
        return SBSSelector(solvers, feature_names, tie_tol, seed)
    if family == "rule_apriori":
        return AprioriRuleSelector(solvers, feature_names, tie_tol, seed)
    return SklearnSelector(family, solvers, feature_names, tie_tol=tie_tol, seed=seed, **hp)


def _chosen_loss(L: np.ndarray, choice: np.ndarray, solvers: list[str]) -> np.ndarray:
    j = np.array([solvers.index(c) for c in choice])
    return L[np.arange(len(L)), j]


def tune_and_fit(family: str, X: np.ndarray, L: np.ndarray, groups: np.ndarray, solvers: list[str],
                 feature_names: list[str], seed: int = 0, inner_folds: int = 4, tie_tol: float = 1e-6) -> tuple[Selector, dict[str, Any]]:
    """Nested model selection: choose hyper-parameters by grouped inner CV on the training data only."""
    grid = _CLF_GRIDS.get(family, [{}])
    n_groups = len(np.unique(groups))
    best_hp, best_score, scores = grid[0], math.inf, []
    if len(grid) > 1 and n_groups >= 2:
        k = min(inner_folds, n_groups)
        for hp in grid:
            losses = []
            for tr, va in GroupKFold(n_splits=k).split(X, groups=groups):
                sel = make_selector(family, solvers, feature_names, seed, tie_tol, **hp).fit(X[tr], L[tr])
                losses.append(_chosen_loss(L[va], sel.predict(X[va]), solvers).mean())
            s = float(np.mean(losses))
            scores.append({"hp": hp, "inner_cv_loss": s})
            if s < best_score:
                best_hp, best_score = hp, s
    sel = make_selector(family, solvers, feature_names, seed, tie_tol, **best_hp).fit(X, L)
    return sel, {"chosen_hp": best_hp, "inner_cv": scores}


@dataclass
class SelectorArtifact:
    selector: Selector
    feature_names: list[str]
    solvers: list[str]
    train_groups: list[str]
    meta: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path


def load_selector(path: str | Path) -> SelectorArtifact:
    art = joblib.load(path)
    if not isinstance(art, SelectorArtifact):
        raise TypeError(f"{path} is not a SelectorArtifact")
    return art


def table_matrices(table: pd.DataFrame, feature_names: list[str], solvers: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X = np.array(table.reindex(columns=feature_names).to_numpy(dtype=float), copy=True)
    X[~np.isfinite(X)] = np.nan
    L = table[[f"loss_{s}" for s in solvers]].to_numpy(dtype=float)
    return X, L
