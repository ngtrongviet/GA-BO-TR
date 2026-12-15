"""Figures 1 to 7.  Each is drawn from a table in results/<scale>/tables; the table is the exact data.

Colour belongs to the solver, in every figure.  LIRA is always the dark ink line.
"""
import os
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import experiments as ex

INK, MUTED, GRID, GRAY = "#191919", "#666666", "#e4e4e4", "#b0b0b0"
COLOR = {"lbfgsb": "#257de0", "ga": "#f47230", "cmaes": "#00b894", "sobol": "#f2a600",
         "lira": INK, "memetic": MUTED, "split": GRAY}
NAME = {"lbfgsb": "L-BFGS-B", "ga": "GA", "cmaes": "CMA-ES", "sobol": "Sobol", "lira": "LIRA", "memetic": "Memetic",
        "split": "Budget split", "sbs": "single best", "vbs": "VBS@C"}
STYLE = {"memetic": (0, (6, 2)), "split": (0, (1, 1.5))}
PART = {"numerical": "#257de0", "topology": "#f47230"}
GROUPS = {"separable": "f1–5", "moderate": "f6–9", "ill-conditioned": "f10–14", "multimodal": "f15–19",
          "weak-structure": "f20–24"}
WIDTH = 7.2                                                  # inches: double column, 183 mm

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.5, "lines.solid_capstyle": "round",
    "pdf.fonttype": 42, "savefig.dpi": 300, "figure.constrained_layout.use": True})


def _save(fig, scale, name):
    if scale != "full":
        fig.suptitle(f"{scale} run: software check, not a result", fontsize=6.5, color=MUTED, x=0.995, ha="right")
    for ext in ("pdf", "png"):
        fig.savefig(ex.path(scale, "figures", f"{name}.{ext}"))
    plt.close(fig)


def _panel(ax, letter, title=""):
    ax.set_title(title, loc="left", pad=6)
    ax.annotate(letter, (0, 1), xytext=(-22, 6), xycoords="axes fraction", textcoords="offset points",
                fontweight="bold", fontsize=8.5, va="bottom")


def _reference(ax, y, label, where="right"):
    ax.axhline(y, color=MUTED, lw=1.1, ls=(0, (6, 4)), zorder=1)
    ax.annotate(label, (1 if where == "right" else 0, y), xycoords=("axes fraction", "data"), xytext=(0, 2),
                textcoords="offset points", ha=where, va="bottom", color=MUTED, fontsize=6)


def fig1_loop(scale, out, studies):
    """Method schematic."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    ax.set(xlim=(0, 100), ylim=(0, 34)); ax.axis("off")

    def box(x, y, w, h, title, body="", edge=GRAY, face="#f7f7f7"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=face, ec=edge, lw=0.9))
        ax.text(x + w / 2, y + h / 2 + (1.7 if body else 0), title, ha="center", va="center", fontsize=7,
                fontweight="bold")
        if body:
            ax.text(x + w / 2, y + h / 2 - 2.0, body, ha="center", va="center", fontsize=6, color=MUTED)

    def arrow(a, b, text="", dy=1.2):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, shrinkA=1, shrinkB=1))
        if text:
            ax.text((a[0] + b[0]) / 2 - 0.8, (a[1] + b[1]) / 2 + dy, text, ha="right", va="center", fontsize=6,
                    color=MUTED)
    box(1, 13, 14, 9, "GP and box", "LogEI in $B_t$")
    box(20, 13, 14, 9, "Probe", "$N_p$ Sobol + archive")
    box(39, 13, 17, 9, "Stage A", r"$(1-\hat v^*)^k \leq \delta$ ?", INK)
    box(62, 3, 15, 8, "Stage B", "rank features only", INK)
    box(62, 24, 15, 8, "L-BFGS-B", "multi-start", COLOR["lbfgsb"], "white")
    for y, s in ((10.5, "ga"), (5, "cmaes"), (-0.5, "sobol")):
        box(84, y, 14, 4.6, NAME[s], "", COLOR[s], "white")
    arrow((15, 17.5), (20, 17.5)); arrow((34, 17.5), (39, 17.5))
    arrow((56, 19.5), (62, 27), "yes", 1); arrow((56, 15.5), (62, 8), "no", -1)
    for y in (12.8, 7.3, 1.8):
        arrow((77, 7), (84, y))
    ax.text(84, 28, "Any branch returns one point;\nf is evaluated once and\nthe box is updated", fontsize=6, color=MUTED,
            va="center")
    ax.set_ylim(-1.5, 34)
    _save(fig, scale, "fig1_loop")


def fig2_atlas(scale, out, studies):
    a = studies["atlas"]
    a = a[a.solver.isin(list(COLOR))].merge(studies["meta"][["id", "stratum", "rel_side"]], left_on="problem",
                                            right_on="id")
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.5), sharey=True)
    solvers = ["lbfgsb", "ga", "cmaes", "sobol"]
    groups = [g for g in GROUPS if g in set(a.group)]
    for j, s in enumerate(solvers):
        m = a[a.solver == s].groupby(["group", "unit"]).gap.mean().groupby("group").mean()
        ax[0].scatter(np.arange(len(groups)) + (j - 1.5) * 0.17, m.reindex(groups), s=26, color=COLOR[s], lw=1,
                      edgecolor="white", label=NAME[s], zorder=3)
        t = a[a.solver == s].groupby("stratum").agg(x=("rel_side", "median"), y=("gap", "mean")).sort_values("x")
        ax[1].plot(t.x, t.y, color=COLOR[s], marker="o", ms=4.5, mec="white", mew=0.8, label=NAME[s])
    ax[0].set_xticks(range(len(groups)), [GROUPS[g] for g in groups])
    ax[0].set(xlabel="BBOB group", ylabel="mean inner gap at C")
    ax[1].set(xlabel="box side / lengthscale (median of stratum)", xscale="log")
    ax[1].xaxis.set_major_locator(plt.LogLocator(subs=(1, 2, 5)))
    ax[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax[1].xaxis.set_minor_formatter(plt.NullFormatter())
    for x in ax:
        x.grid(axis="y")
    ax[0].set_ylim(bottom=0)
    ax[0].legend(loc="upper left", ncols=4, columnspacing=1, handletextpad=0.2)
    ax[0].set_ylim(0, 1.18 * max(ax[0].get_ylim()[1], ax[1].get_ylim()[1]))          # room for the legend
    _panel(ax[0], "a", "By function group"); _panel(ax[1], "b", "By box size")
    _save(fig, scale, "fig2_atlas")


def fig3_decomposition(scale, out, studies):
    d = out["decomposition"]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.5), sharey=True)
    for x, key, order in ((ax[0], "tie_stratum", ["no ties", "ties up to 50%", "ties above 50%"]),
                          (ax[1], "group", list(GROUPS))):
        order = [o for o in order if o in set(d[key].astype(str))]
        m = d.assign(k=d[key].astype(str)).groupby("k")[["numerical", "topology"]].mean().reindex(order)
        n = d[key].astype(str).value_counts()
        for j, p in enumerate(("numerical", "topology")):
            x.bar(np.arange(len(order)) + (j - 0.5) * 0.2, m[p], 0.18, color=PART[p],
                  label={"numerical": "numerical", "topology": "topology and search"}[p])
        x.set_xticks(range(len(order)), [f"{GROUPS.get(o, o)}\nn = {n[o]}" for o in order])
        x.axhline(0, color=MUTED, lw=0.6); x.grid(axis="y")
        x.set_xlim(-0.6, max(len(order), 3) - 0.4)           # few categories must not stretch the bars
    ax[0].set_ylabel("part of L-BFGS-B's inner gap\nrelative to the GA")
    ax[1].legend()
    _panel(ax[0], "a", "By tie share under EI"); _panel(ax[1], "b", "By function group")
    _save(fig, scale, "fig3_decomposition")


def fig4_census(scale, out, studies):
    m = out["misses"]
    f = studies["features"]
    f = f[f.n_probe == ex.INNER[scale]["n_probe"]].groupby("problem").basin_share.mean()
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH * 0.75, 2.6))
    ax[0].plot([0, 1], [0, 1], color=MUTED, lw=1.1, ls=(0, (6, 4)))
    ax[0].scatter(m.v_census, m.id.map(f), s=16, color=COLOR["lbfgsb"], alpha=0.6, lw=0)
    ax[0].set(xlabel="basin share, start census", ylabel="basin share, probe (uncalibrated)", xlim=(-.03, 1.03),
              ylim=(-.03, 1.03))
    ks = [1, 2, 5, 10]
    for key, lab, c in (("uniform", "uniform starts", "#257de0"), ("boltz", "Boltzmann starts", "#f47230"),
                        ("rank", "best-ranked starts", "#00b894")):
        ax[1].plot(range(4), [m[f"miss_{key}_{k}"].mean() for k in ks], color=c, marker="o", ms=4.5, mec="white",
                   mew=0.8, label=lab)
    ax[1].plot(range(4), [m[f"miss_pred_{k}"].mean() for k in ks], color=MUTED, lw=1.1, ls=(0, (6, 4)),
               label=r"predicted, $(1-v^*)^k$")
    ax[1].set_xticks(range(4), ks)
    ax[1].set(xlabel="number of starts k", ylabel="miss rate", ylim=(0, None))
    ax[1].grid(axis="y"); ax[1].legend()
    _panel(ax[0], "a", "Basin share"); _panel(ax[1], "b", "Multi-start misses")
    _save(fig, scale, "fig4_census")


def fig5_tree(scale, out, studies):
    import joblib
    from sklearn.tree import plot_tree
    B = joblib.load(ex.path(scale, "selectors", "all.joblib"))["lira"].B
    r = out["rubber_ruler"]
    r = r[r.order_kept]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.7), width_ratios=[2.2, 1])
    plot_tree(B.tree, feature_names=B.features, ax=ax[0], fontsize=5.5, impurity=False, label="none", precision=2)
    for t in ax[0].texts:                                    # leaves: name the solver with the smallest gap
        s = t.get_text().split("\n")
        keep = s[0] if "<=" in s[0] else None
        if keep is None:
            import re
            v = [float(q) for q in re.findall(r"\[\s*(-?[\d.eE+-]+)\s*\]", t.get_text())]
            keep = NAME[B.solvers[int(np.argmin(v))]] if len(v) == len(B.solvers) else t.get_text()
        t.set_text(keep.replace("_", " "))
    maps = list(dict.fromkeys(r["map"]))
    for j, (k, lab, c) in enumerate((("lira", "LIRA, stage B", INK), ("all_ela", "all-ELA selector", "#f47230"))):
        v = r.groupby("map")[k + "_shift"].mean().reindex(maps)
        ax[1].bar(np.arange(len(maps)) + (j - 0.5) * 0.24, v, 0.22, color=c, label=lab)
        for i, q in enumerate(v):
            ax[1].text(i + (j - 0.5) * 0.24, q, "0" if q == 0 else f"{q:.2g}", ha="center", va="bottom", fontsize=6,
                       color=MUTED)
    ax[1].set_xticks(range(len(maps)), maps)
    ax[1].set(ylabel="largest change in a predicted gap (mean)", xlabel="increasing map applied to LogEI")
    ax[1].margins(y=0.35)
    ax[1].legend(loc="upper left")
    _panel(ax[0], "a", "Distilled stage-B rule (left branch: condition holds)"); _panel(ax[1], "b", "Rubber Ruler Test")
    _save(fig, scale, "fig5_tree")


def fig6_outer(scale, out, studies):
    e, a = out["ecdf"], out["a12_per_function"]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.0), width_ratios=[1.2, 1])
    for arm in ["split", "memetic", "sobol", "cmaes", "ga", "lbfgsb", "lira"]:
        g = e[e.arm == arm]
        ax[0].plot(g.evals_per_dim, g.ecdf, color=COLOR[arm], ls=STYLE.get(arm, "-"), label=NAME[arm],
                   lw=2 if arm == "lira" else 1.4)
    h, l = ax[0].get_legend_handles_labels()
    ax[0].legend(h[::-1], l[::-1], loc="upper left")
    ax[0].set(xlabel="evaluations / d", ylabel="share of (run, target) pairs reached", ylim=(0, None))
    ax[0].grid(axis="y")
    comps = list(dict.fromkeys(a.comparison))
    rng = np.random.RandomState(0)
    for i, c in enumerate(comps):
        v = a[a.comparison == c].a12.to_numpy()
        ax[1].scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=18, color=COLOR["lbfgsb"], alpha=0.65, lw=0)
        ax[1].plot([i - 0.22, i + 0.22], [v.mean()] * 2, color=INK, lw=2)
    _reference(ax[1], 0.5, "no difference, 0.5")
    nice = [" vs\n".join(NAME.get(p, p) for p in c.split(" vs ")) for c in comps]
    ax[1].set_xticks(range(len(comps)), nice)
    ax[1].set(ylabel="A12 per function (above 0.5: first arm wins)", ylim=(-0.03, 1.03), xlim=(-0.5, len(comps) - 0.5))
    _panel(ax[0], "a", "Runtime ECDF, 51 targets"); _panel(ax[1], "b", "Primary comparisons (bar: mean)")
    _save(fig, scale, "fig6_outer")


def fig7_split(scale, out, studies):
    t = out["routing_vs_splitting"].set_index("group")
    t = t.reindex([g for g in GROUPS if g in t.index])
    fig, ax = plt.subplots(figsize=(WIDTH * 0.45, 2.5))
    hi = max(t.selection_regret.max(), t.dilution_cost.max(), 1e-6) * 1.2
    ax.plot([0, hi], [0, hi], color=MUTED, lw=1.1, ls=(0, (6, 4)))
    ax.text(hi * 0.97, hi * 0.22, "routing better", ha="right", color=MUTED, fontsize=6)
    ax.text(hi * 0.03, hi * 0.94, "splitting better", color=MUTED, fontsize=6)
    ax.scatter(t.dilution_cost, t.selection_regret, s=28, color=COLOR["lbfgsb"], edgecolor="white", lw=1, zorder=3)
    used = []
    for g, r in t.iterrows():                                # points that coincide stack their labels
        n = sum(abs(r.dilution_cost - x) < 0.12 * hi and abs(r.selection_regret - y) < 0.05 * hi for x, y in used)
        used.append((r.dilution_cost, r.selection_regret))
        ax.annotate(GROUPS[g], (r.dilution_cost, r.selection_regret), xytext=(5, 4 + 8 * n),
                    textcoords="offset points", fontsize=6)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(plt.MaxNLocator(4))
    ax.set(xlabel="dilution cost of splitting", ylabel="selection regret of LIRA", xlim=(-hi * .03, hi),
           ylim=(-hi * .03, hi))
    _save(fig, scale, "fig7_split")


def draw_all(scale: str, out: Dict[str, pd.DataFrame], studies: Dict[str, pd.DataFrame]):
    for fn in (fig1_loop, fig2_atlas, fig3_decomposition, fig4_census, fig5_tree, fig6_outer, fig7_split):
        try:
            fn(scale, out, studies)
        except KeyError as e:
            print(f"[figures] {fn.__name__} skipped: no table {e}")
    print(f"[figures] written to {os.path.dirname(ex.path(scale, 'figures', 'x'))}")
