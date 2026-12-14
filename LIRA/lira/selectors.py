"""Two-stage router, its ablations and the online baselines.

Training table: one row per (frozen problem, probe seed) with feature columns,
`gap_<solver>` labels (averaged over solver seeds), `unit` (the BBOB function),
`dim`, `v_census` and `lbfgsb_cost`.  Selectors never see a unit they are
tested on; `LiraSelector.units` records what they were trained on and the BO
runner refuses a leaking combination.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .features import RANK_FEATURES, STAGE_A_FEATURES, feature_names
from .solvers import PORTFOLIO, RANK_SOLVERS


def _matrix(rows, cols: List[str]) -> np.ndarray:
    """Feature matrix; undefined features become -1, outside every feature's range of interest."""
    X = rows[cols] if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)[cols]
    return np.clip(np.nan_to_num(X.to_numpy(float), nan=-1.0, posinf=1e12, neginf=-1e12), -1e30, 1e30)


def _by_problem(df: pd.DataFrame) -> np.ndarray:
    """Weight rows so every frozen problem counts once."""
    return 1.0 / df.groupby("problem")["problem"].transform("size").to_numpy(float)


# ── Stage A: derived rule (Proposition 3) ───────────────────────────────
@dataclass
class StartCounts:
    """k per dimension: starts the remaining budget pays for at the median run cost."""
    cost: Dict[int, float]

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "StartCounts":
        return cls({int(d): float(c) for d, c in df.groupby("dim")["lbfgsb_cost"].median().items()})

    def k(self, d: int, budget_left: int) -> int:
        """Costs are interpolated linearly in log(d); held constant outside the training range."""
        ds = np.array(sorted(self.cost))
        c = np.interp(np.log(d), np.log(ds), [self.cost[x] for x in ds])
        return max(1, int(budget_left // max(c, 1.0)))


class DerivedStageA:
    """Use L-BFGS-B iff (1 - v)^k <= delta, v calibrated to the start census."""

    def __init__(self, delta: float = 0.05, feature: str = "basin_share", calibrate: bool = True):
        self.delta, self.feature, self.calibrate = delta, feature, calibrate

    def fit(self, df: pd.DataFrame) -> "DerivedStageA":
        from sklearn.isotonic import IsotonicRegression
        self.counts = StartCounts.fit(df)
        if self.calibrate:
            self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self.iso.fit(df[self.feature], df["v_census"], sample_weight=_by_problem(df))
        return self

    def basin(self, f: Dict[str, float]) -> float:
        v = f[self.feature]
        return float(self.iso.predict([v])[0]) if self.calibrate else float(v)

    def miss(self, f, d: int, budget_left: int) -> float:
        return float((1 - self.basin(f)) ** self.counts.k(d, budget_left))

    def use_gradient(self, f, d: int, budget_left: int) -> bool:
        return self.miss(f, d, budget_left) <= self.delta


class LearnedStageA:
    """Gradient-boosted trees on the gap difference L-BFGS-B minus GA."""

    def __init__(self, features: Optional[List[str]] = None, seed: int = 0):
        self.features, self.seed = features or STAGE_A_FEATURES, seed

    def fit(self, df: pd.DataFrame) -> "LearnedStageA":
        self.model = gap_difference_model(self.seed)
        self.model.fit(_matrix(df, self.features), df["gap_lbfgsb"] - df["gap_ga"], sample_weight=_by_problem(df))
        return self

    def predict(self, rows) -> np.ndarray:
        return self.model.predict(_matrix(rows, self.features))

    def use_gradient(self, f, d: int, budget_left: int) -> bool:
        return bool(self.predict([f])[0] <= 0)


def gap_difference_model(seed: int = 0):
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, min_samples_leaf=10,
                                     subsample=0.8, random_state=seed)


# ── Stage B: forest over rank-based solvers, and its distilled tree ─────
class StageB:
    """Predicts the gap of each candidate solver and picks the smallest."""

    def __init__(self, features: Optional[List[str]] = None, solvers=RANK_SOLVERS, seed: int = 0):
        self.features, self.solvers, self.seed = features or RANK_FEATURES, tuple(solvers), seed
        self.tree = None

    def fit(self, df: pd.DataFrame) -> "StageB":
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.tree import DecisionTreeRegressor
        X, Y, w = _matrix(df, self.features), df[[f"gap_{s}" for s in self.solvers]].to_numpy(float), _by_problem(df)
        self.forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=self.seed)
        self.forest.fit(X, Y, sample_weight=w)
        # Distillation: the tree learns the forest's predictions, not the labels.
        self.tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=5, random_state=self.seed)
        self.tree.fit(X, self.forest.predict(X), sample_weight=w)
        return self

    def predict(self, rows, use_tree: bool = False) -> np.ndarray:
        return (self.tree if use_tree else self.forest).predict(_matrix(rows, self.features))

    def choose(self, f: Dict[str, float], use_tree: bool = False) -> str:
        return self.solvers[int(np.argmin(self.predict([f], use_tree)[0]))]

    def tree_rules(self) -> str:
        """The distilled rule as text, with fixed thresholds."""
        from sklearn.tree import export_text
        return export_text(self.tree, feature_names=self.features) + f"outputs: predicted gap of {self.solvers}"


# ── Router ──────────────────────────────────────────────────────────────
@dataclass
class LiraSelector:
    """stage_a 'derived' | 'learned'; stage_b 'forest' | 'tree'."""
    stage_a: str = "derived"
    stage_b: str = "forest"
    delta: float = 0.05
    basin_feature: str = "basin_share"
    seed: int = 0
    units: List[str] = field(default_factory=list)

    def fit(self, df: pd.DataFrame) -> "LiraSelector":
        self.units = sorted(df["unit"].unique())
        self.A = (DerivedStageA(self.delta, self.basin_feature) if self.stage_a == "derived"
                  else LearnedStageA(seed=self.seed)).fit(df)
        self.B = StageB(seed=self.seed).fit(df)
        return self

    def with_options(self, **kw) -> "LiraSelector":
        """Same fitted models, other options (e.g. stage_b='tree' or another delta)."""
        import copy
        new = copy.copy(self)
        for k, v in kw.items():
            setattr(new, k, v)
        if "delta" in kw and new.stage_a == "derived":
            new.A = copy.copy(self.A); new.A.delta = kw["delta"]
        return new

    def route(self, f: Dict[str, float], d: int, budget_left: int) -> str:
        if self.A.use_gradient(f, d, budget_left):
            return "lbfgsb"
        return self.B.choose(f, use_tree=self.stage_b == "tree")


class FlatSelector:
    """One forest over all four solvers on any feature set (context-only, all-ELA ablations)."""

    def __init__(self, which: str, columns=(), seed: int = 0):
        self.which = which
        self.B = StageB(feature_names(which, columns), PORTFOLIO, seed)

    def fit(self, df: pd.DataFrame) -> "FlatSelector":
        self.units = sorted(df["unit"].unique())
        self.B.fit(df)
        return self

    def route(self, f, d: int, budget_left: int) -> str:
        return self.B.choose(f)


# ── Online baseline without landscape information ───────────────────────
class Exp3:
    """EXP3 (Auer et al., 2002) over solvers.

    The proposal leaves the reward open.  It must lie in [0, 1] and use only
    the chosen solver: the share of the returned point's EI that the solver
    added to the best probe point, 1 - EI(probe best) / EI(x).
    """

    def __init__(self, horizon: int, seed: int, arms=PORTFOLIO):
        self.arms, K = tuple(arms), len(arms)
        self.gamma = min(1.0, np.sqrt(K * np.log(K) / ((np.e - 1) * max(horizon, 1))))
        self.logw, self.rng = np.zeros(K), np.random.RandomState(seed)

    def probs(self) -> np.ndarray:
        w = np.exp(self.logw - self.logw.max())
        return (1 - self.gamma) * w / w.sum() + self.gamma / len(w)

    def choose(self) -> str:
        self.last = int(self.rng.choice(len(self.arms), p=self.probs()))
        return self.arms[self.last]

    def update(self, logei_probe: float, logei_x: float):
        reward = float(np.clip(-np.expm1(min(0.0, logei_probe - logei_x)), 0.0, 1.0))
        self.logw[self.last] += self.gamma * reward / self.probs()[self.last] / len(self.arms)
        return reward


# ── Offline scores ──────────────────────────────────────────────────────
MIN_ROOM = 1e-4          # mean inner gap below which there is nothing to route for


def closed_gap(gap_sbs: np.ndarray, gap_sel: np.ndarray, gap_vbs: np.ndarray) -> float:
    """Share of the SBS-to-VBS inner gap closed; nan when the room is below MIN_ROOM,
    because the ratio would then divide rounding errors."""
    room = float(np.mean(gap_sbs) - np.mean(gap_vbs))
    return float("nan") if room < MIN_ROOM else float((np.mean(gap_sbs) - np.mean(gap_sel)) / room)
