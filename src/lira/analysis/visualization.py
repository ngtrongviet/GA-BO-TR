"""Static paper figures (matplotlib).

Conventions (dataviz skill): categorical hues in a fixed order and bound to the
*entity* (a solver keeps its colour in every figure, whatever is filtered);
thin marks, recessive grid, a legend for >= 2 series, one y-axis per panel,
text in text colours.  Palette = the skill's validated reference categorical
theme (light surface); identity is never conveyed by colour alone (legends /
labels always present).
"""
from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

# entity -> colour, fixed for the whole project
ENTITY_COLORS = {
    "lbfgsb": CATEGORICAL[0], "ga": CATEGORICAL[1], "cmaes": CATEGORICAL[2], "sobol": CATEGORICAL[3],
    "portfolio": CATEGORICAL[4], "split": CATEGORICAL[5], "lira": CATEGORICAL[6], "vbs": "#666666",
}
LABELS = {"lbfgsb": "L-BFGS-B", "ga": "GA", "cmaes": "CMA-ES", "sobol": "Sobol", "portfolio": "Portfolio (4×¼B)",
          "split": "Sobol→L-BFGS-B", "lira": "LIRA", "vbs": "VBS (oracle)", "sbs": "SBS"}


def color(entity: str) -> str:
    return ENTITY_COLORS.get(entity.split(":")[-1], TEXT2)


def label(entity: str) -> str:
    return LABELS.get(entity.split(":")[-1], entity)


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 2.0,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.dpi": 120, "savefig.bbox": "tight",
    })


def ecdf(ax, values_by_entity: dict[str, np.ndarray], xlabel: str, logx: bool = False, floor: float = 1e-12) -> None:
    """Empirical CDF per entity (losses: further left/up is better)."""
    for ent, v in values_by_entity.items():
        v = np.sort(np.asarray(v, float))
        if logx:
            v = np.maximum(v, floor)
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=color(ent), label=label(ent), lw=1.8)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("fraction of instances")
    ax.legend(loc="lower right")


def share_bars(ax, shares: pd.DataFrame, group_col: str, entity_col: str, value_col: str,
               order: Sequence[str]) -> None:
    """Horizontal 100 % bars per group (e.g. winner shares per dimension)."""
    groups = list(shares[group_col].unique())
    left = np.zeros(len(groups))
    for ent in order:
        vals = np.array([shares[(shares[group_col] == g) & (shares[entity_col] == ent)][value_col].sum() for g in groups])
        ax.barh(range(len(groups)), vals, left=left, color=color(ent), label=label(ent), edgecolor="white", linewidth=2)
        left += vals
    ax.set_yticks(range(len(groups)), [str(g) for g in groups])
    ax.set_xlim(0, 1)
    ax.set_xlabel("share")
    ax.legend(ncol=len(order), loc="upper center", bbox_to_anchor=(0.5, -0.25))


def convergence(ax, curves: pd.DataFrame, entity_col: str = "policy_key", x: str = "step", y: str = "regret",
                floor: float = 1e-8) -> None:
    """Median and inter-quartile band of best-so-far regret per entity (log scale)."""
    for ent, g in curves.groupby(entity_col):
        piv = g.pivot_table(index=x, columns=["problem_name", "seed"], values=y)
        q = np.nanquantile(np.maximum(piv.to_numpy(), floor), [0.25, 0.5, 0.75], axis=1)
        ax.plot(piv.index, q[1], color=color(ent), label=label(ent), lw=1.8)
        ax.fill_between(piv.index, q[0], q[2], color=color(ent), alpha=0.12, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("objective evaluations after initial design")
    ax.set_ylabel("simple regret")
    ax.legend()
