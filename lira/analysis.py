"""Tables, gates and figure data from the stored results.

Every number is recomputed from results/<scale>/runs and results/<scale>/study.
A part whose inputs are missing is reported as missing, never filled in.
"""
import json
import os
import time
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from . import experiments as ex
from .features import CONTEXT_FEATURES, RANK_FEATURES, STAGE_A_FEATURES
from .selectors import MIN_ROOM, closed_gap
from .solvers import PORTFOLIO, RANK_SOLVERS
from .stats import (compare_family, ecdf, final_values, icc, log_regret_auc, paired_test, power_by_resampling,
                    regret_curve, sign_test_wins_needed, unit_scores)
from .utils import spearman

DELTAS = (0.01, 0.02, 0.05, 0.1, 0.2)
MULTIMODAL = ("multimodal", "weak-structure")               # f15-24


# ── Loading ─────────────────────────────────────────────────────────────
def load_runs(scale: str) -> pd.DataFrame:
    """One row per stored run."""
    folder, rows = os.path.dirname(ex.path(scale, "runs", "x")), []
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".npz") or ".tmp" in f:
            continue
        r = ex.load_run(os.path.join(folder, f))
        m = r["meta"]
        row = {k: m.get(k) for k in ("run_id", "arm", "problem", "unit", "group", "suite", "dim", "instance", "seed",
                                     "budget", "f_opt", "seconds")}
        row["best"], row["y"] = float(r["y"].min()), r["y"]
        row["f_opt"] = np.nan if row["f_opt"] is None else row["f_opt"]
        if "it_evals" in r:
            t_fit, t_probe, t_feat, t_solve = (r[f"it_{k}"] for k in ("t_fit", "t_probe", "t_features", "t_solve"))
            row.update(evals_per_it=float(np.median(r["it_evals"])), s_fit=float(np.median(t_fit)),
                       s_probe=float(np.median(t_probe)), s_features=float(np.median(t_feat)),
                       s_solve=float(np.median(t_solve)),
                       overhead=float(t_feat.sum() / (t_fit + t_probe + t_feat + t_solve).sum()),
                       share_lbfgsb=float(np.mean(r["it_choice"] == "lbfgsb")))
        else:
            n_it = max(1, len(r["y"]) - max(5, m["dim"]))
            row["s_total"] = m["seconds"] / n_it
        rows.append(row)
    return pd.DataFrame(rows)


def block_runs(runs: pd.DataFrame, scale: str, block: str, arms: Optional[List[str]] = None) -> pd.DataFrame:
    """The runs of one block (optionally other arms on the same problems, seeds and budgets)."""
    b = ex.blocks(scale)[block]
    keys = pd.DataFrame([(p, int(s), ex.outer_budget(b["budget"], p)) for p in b["problems"] for s in b["seeds"]],
                        columns=["problem", "seed", "budget"])
    arms = arms or b["arms"]
    sub = runs.merge(keys, on=["problem", "seed", "budget"])
    if "sbs" in arms:                                         # the SBS differs per held-out function
        own = sub[[a == ex.resolve_arm(scale, "sbs", u) for a, u in zip(sub.arm, sub.unit)]].assign(arm="sbs")
        sub = pd.concat([sub[sub.arm != "sbs"], own])
    sub = sub[sub.arm.isin(arms)]
    want = len(keys) * len(set(arms))
    if len(sub) != want:
        raise FileNotFoundError(f"block {block}: {len(sub)} of {want} runs present")
    return sub.reset_index(drop=True)


# ── Selectors on held-out functions ─────────────────────────────────────
def held_out(scale: str, table: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Every selector's choice and gap on rows of functions it never saw."""
    choice, diff = [], []
    inner = ex.INNER[scale]
    for unit, g in table.groupby("unit"):
        M = joblib.load(ex.path(scale, "selectors", f"without_{unit}.joblib"))
        lira = M["lira"]
        assert unit not in lira.units
        left = inner["inner_budget"] - inner["n_probe"] - 10
        stage_b = {t: np.array(RANK_SOLVERS)[lira.B.predict(g, t).argmin(axis=1)] for t in (False, True)}
        grad_learned = M["learned_a"].A.predict(g) <= 0
        gaps = g[[f"gap_{s}" for s in PORTFOLIO]].to_numpy()
        rows = g.to_dict("records")
        for delta in DELTAS:
            A = lira.with_options(delta=delta).A
            grad = np.array([A.use_gradient(f, int(f["dim"]), left) for f in rows])
            for tree in (False, True) if delta == lira.delta else (False,):
                name = "lira_tree" if tree else ("lira" if delta == lira.delta else f"lira_delta_{delta}")
                choice.append(_chosen(g, name, np.where(grad, "lbfgsb", stage_b[tree])))
        choice.append(_chosen(g, "lira_learned_a", np.where(grad_learned, "lbfgsb", stage_b[False])))
        for name in ("context", "all_ela"):
            choice.append(_chosen(g, name, np.array(PORTFOLIO)[M[name].B.predict(g).argmin(axis=1)]))
        choice.append(_chosen(g, "sbs", np.full(len(g), ex.resolve_arm(scale, "sbs", unit))))
        choice.append(_chosen(g, "vbs", np.array(PORTFOLIO)[gaps.argmin(axis=1)]))
        for s in ex.SBS_POOL:
            choice.append(_chosen(g, s, np.full(len(g), s)))
        diff.append(pd.DataFrame({
            "problem": g.problem, "seed": g.seed, "unit": unit, "group": g.group, "dim": g.dim, "stratum": g.stratum,
            "measured": g.gap_lbfgsb - g.gap_ga,
            **{k: M[f"diff_{k}"].predict(g) for k in ("rank", "stage_a", "context", "all_ela")}}))
    return {"choice": pd.concat(choice, ignore_index=True), "diff": pd.concat(diff, ignore_index=True)}


def stage_a_confusion(scale: str, table: pd.DataFrame, problems=None) -> pd.DataFrame:
    """Derived stage A against the census, leave-one-function-out, for each delta (S-27).

    One row per (frozen problem, probe seed).  `need`: the census miss (1 - v_census)^k exceeds
    delta, so L-BFGS-B should be left; `leave`: stage A leaves it.  AUC of the predicted miss
    against `need`.  `problems` restricts the rows (first-round problems before closed-loop runs).
    """
    from sklearn.metrics import roc_auc_score
    inner = ex.INNER[scale]
    left = inner["inner_budget"] - inner["n_probe"] - 10
    t = table if problems is None else table[table.problem.isin(problems)]
    pred, true = [], []
    for unit, g in t.groupby("unit"):
        A = joblib.load(ex.path(scale, "selectors", f"without_{unit}.joblib"))["lira"].A
        for f in g.to_dict("records"):
            k = A.counts.k(int(f["dim"]), left)
            pred.append(A.miss(f, int(f["dim"]), left)); true.append((1 - f["v_census"]) ** k)
    pred, true, rows = np.array(pred), np.array(true), []
    for delta in DELTAS:
        need, leave = true > delta, pred > delta
        rows.append({"delta": delta, "rows": len(pred), "need": int(need.sum()), "leave": int(leave.sum()),
                     "caught": int((need & leave).sum()), "false_leave": int((leave & ~need).sum()),
                     "missed": int((need & ~leave).sum()),
                     "mean_true_miss_kept": float(true[~leave].mean()) if (~leave).any() else np.nan,
                     "auc": float(roc_auc_score(need, pred)) if 0 < need.sum() < len(need) else np.nan})
    return pd.DataFrame(rows)


def _chosen(g, name, solver):
    gap = np.array([g[f"gap_{s}"].iloc[i] for i, s in enumerate(solver)])
    return pd.DataFrame({"selector": name, "problem": g.problem.to_numpy(), "unit": g.unit.to_numpy(),
                         "group": g.group.to_numpy(), "dim": g.dim.to_numpy(), "solver": solver, "gap": gap})


def unit_mean(df: pd.DataFrame, col: str = "gap") -> float:
    """Mean over functions of the mean over frozen problems."""
    return float(df.groupby(["unit", "problem"])[col].mean().groupby("unit").mean().mean())


def selector_table(choice: pd.DataFrame) -> pd.DataFrame:
    by = {s: g.groupby(["unit", "problem"]).gap.mean().groupby("unit").mean() for s, g in choice.groupby("selector")}
    return pd.DataFrame([{"selector": s, "mean_gap": v.mean(), "closed_gap": closed_gap(by["sbs"], v, by["vbs"])}
                         for s, v in by.items()]).sort_values("mean_gap")


# ── Research questions on frozen problems ───────────────────────────────
def signal(diff: pd.DataFrame) -> pd.DataFrame:
    """RQ3: signed Spearman of predicted against measured gap difference, overall and inside
    box-size strata (mean over dimension x stratum cells with any variation)."""
    d = diff.groupby(["problem", "unit", "dim", "stratum"]).mean(numeric_only=True).reset_index()
    rows = []
    for m in ("rank", "stage_a", "context", "all_ela"):
        within = [spearman(g[m], g.measured) for _, g in d.groupby(["dim", "stratum"])
                  if len(g) >= 5 and g.measured.nunique() > 1 and g[m].nunique() > 1]
        rows.append({"model": m, "rho": spearman(d[m], d.measured),
                     "rho_within_strata": float(np.mean(within)) if within else np.nan, "n_strata": len(within),
                     "n_problems": len(d)})
    return pd.DataFrame(rows)


def rubber_ruler(scale: str, studies: Dict[str, pd.DataFrame], max_problems: int = 60) -> pd.DataFrame:
    """Rubber Ruler Test: stretch the probe values by strictly increasing maps and look at the decision.

    LIRA's stage B and its derived stage A read ranks only, so they must not
    move at all.  The all-ELA selector reads values.
    """
    from .acquisition import Acquisition
    from .features import ela_features, rank_features
    from .frozen import FrozenProblem
    from .solvers import make_probe
    from .utils import box_coords, derive_seed
    maps = {"exp": lambda v: np.exp(v - v.max()), "cube": lambda v: ((v - v.mean()) / v.std()) ** 3,
            "affine": lambda v: 7.0 * v + 3.0}
    inner, rows = ex.INNER[scale], []
    ids = studies["meta"].id.to_numpy()
    ids = ids[np.linspace(0, len(ids) - 1, min(max_problems, len(ids))).astype(int)]
    for pid in ids:
        fp = FrozenProblem.load(ex.path(scale, "frozen", pid + ".npz"))
        M = joblib.load(ex.path(scale, "selectors", f"without_{fp.meta['unit']}.joblib"))
        n, d = inner["n_probe"], len(fp.lo)
        p = make_probe(Acquisition(fp.gp, "logei"), fp.lo, fp.hi, n, derive_seed(pid, "rubber"))
        Z, v = box_coords(p.X, fp.lo, fp.hi), p.logei
        left = inner["inner_budget"] - n - 10

        def decide(w):
            r, e = rank_features(Z, w), ela_features(Z[:n], w[:n])
            return (M["lira"].route(r, d, left), M["all_ela"].B.choose(e), M["lira"].B.predict([r])[0],
                    M["all_ela"].B.predict([e])[0])
        base = decide(v)
        for name, g in maps.items():
            w = g(v)
            kept = np.array_equal(np.argsort(np.argsort(-v, kind="stable")), np.argsort(np.argsort(-w, kind="stable"))) \
                and len(np.unique(w)) == len(np.unique(v))
            new = decide(w)
            rows.append({"problem": pid, "map": name, "order_kept": kept, "lira_changed": new[0] != base[0],
                         "all_ela_changed": new[1] != base[1], "lira_shift": float(np.abs(new[2] - base[2]).max()),
                         "all_ela_shift": float(np.abs(new[3] - base[3]).max())})
    return pd.DataFrame(rows)


def decomposition(studies) -> pd.DataFrame:
    """RQ2: numerical and topological parts of L-BFGS-B's gap, with the interaction, per problem."""
    t = studies["two_by_two"]
    g = t[t.solver != "check"].pivot_table(index=["problem", "unit", "group", "dim"], columns=["solver", "acq"],
                                           values="gap", aggfunc="mean")
    c = t[t.solver == "check"].groupby("problem").agg(ga_identical=("ga_identical", "mean"),
                                                     tie_share=("tie_share", "mean"),
                                                     pair_disagree=("pair_disagree", "mean"))
    out = pd.DataFrame({"L_EI": g["lbfgsb", "ei"], "L_LogEI": g["lbfgsb", "logei"], "G_EI": g["ga", "ei"],
                        "G_LogEI": g["ga", "logei"]})
    out["numerical"], out["topology"] = out.L_EI - out.L_LogEI, out.L_LogEI - out.G_LogEI
    out["total"] = out.L_EI - out.G_LogEI
    out["interaction"] = out.numerical - (out.G_EI - out.G_LogEI)
    out = out.reset_index().merge(c, left_on="problem", right_index=True)
    out["tie_stratum"] = pd.cut(out.tie_share, [-1, 0, 0.5, 1], labels=["no ties", "ties up to 50%", "ties above 50%"])
    return out


def routing_vs_splitting(studies, choice, scale) -> pd.DataFrame:
    """Proposition 4 per BBOB group.  Minima are taken per probe seed, as in the identity."""
    a = studies["atlas"]
    full = a[a.solver.isin(PORTFOLIO)].groupby(["problem", "seed"]).gap.min().groupby("problem").mean()
    quarter = studies["quarter"].groupby(["problem", "seed"]).gap.min().groupby("problem").mean()
    lira = choice[choice.selector == "lira"].groupby(["group", "unit", "problem"]).gap.mean().reset_index()
    lira["selection_regret"] = lira.gap - lira.problem.map(full)
    lira["dilution_cost"] = lira.problem.map(quarter) - lira.problem.map(full)
    lira["routing_minus_splitting"] = lira.gap - lira.problem.map(quarter)
    assert np.allclose(lira.routing_minus_splitting, lira.selection_regret - lira.dilution_cost, atol=1e-12)
    return lira.groupby(["group", "unit"]).mean(numeric_only=True).groupby("group").mean().reset_index()


def probe_size_icc(studies) -> pd.DataFrame:
    f, rows = studies["features"], []
    for size, g in f.groupby("n_probe"):
        for c in STAGE_A_FEATURES + [c for c in RANK_FEATURES if c not in STAGE_A_FEATURES]:
            rows.append({"n_probe": int(size), "feature": c, "icc": icc(g.pivot(index="problem", columns="seed",
                                                                               values=c).to_numpy())})
    return pd.DataFrame(rows).pivot(index="feature", columns="n_probe", values="icc").reset_index()


def probe_size_selection(scale, studies) -> pd.DataFrame:
    """Closed gap of LIRA when its features come from another probe size (selector refitted per fold).
    Labels are those of the default probe, so this isolates the information in the features."""
    from .selectors import LiraSelector
    default, rows = ex.INNER[scale]["n_probe"], []
    for size in sorted(studies["features"].n_probe.unique()):
        tab, out = ex.training_table(studies, size), []
        for unit, g in tab.groupby("unit"):
            sel = LiraSelector().fit(tab[tab.unit != unit])
            left = ex.INNER[scale]["inner_budget"] - default - 10
            b = np.array(RANK_SOLVERS)[sel.B.predict(g).argmin(axis=1)]
            grad = np.array([sel.A.use_gradient(f, int(f["dim"]), left) for f in g.to_dict("records")])
            out += [_chosen(g, "lira", np.where(grad, "lbfgsb", b)),
                    _chosen(g, "sbs", np.full(len(g), ex.resolve_arm(scale, "sbs", unit))),
                    _chosen(g, "vbs", np.array(PORTFOLIO)[g[[f"gap_{s}" for s in PORTFOLIO]].to_numpy().argmin(1)])]
        t = selector_table(pd.concat(out)).set_index("selector")
        rows.append({"n_probe": int(size), "mean_gap": t.mean_gap["lira"], "closed_gap": t.closed_gap["lira"]})
    return pd.DataFrame(rows)


def probe_reuse(studies) -> pd.DataFrame:
    """Gap of each solver with the shared probe against a solver that pays for the probe and ignores it."""
    a = studies["atlas"]
    return pd.DataFrame([{"solver": s, "gap_reuse": unit_mean(a[a.solver == s]),
                          "gap_no_reuse": unit_mean(a[a.solver == f"{s}_cold"])} for s in PORTFOLIO])


# ── Outer loop ──────────────────────────────────────────────────────────
def outer_summary(sub: pd.DataFrame) -> pd.DataFrame:
    """Median final regret and mean area under the log-regret curve per arm."""
    s = sub.assign(final=final_values(sub))
    s["auc"] = [log_regret_auc(regret_curve(y, f)) if np.isfinite(f) else np.nan for y, f in zip(s.y, s.f_opt)]
    return s.groupby("arm").agg(runs=("final", "size"), median_final=("final", "median"),
                                mean_log_auc=("auc", "mean")).reset_index()


def ecdf_table(sub: pd.DataFrame, n_grid: int = 60) -> pd.DataFrame:
    """Runtime ECDF against evaluations per dimension, averaged over dimensions."""
    per_dim = sub.budget.to_numpy() / sub.dim.to_numpy()
    grid, rows = np.linspace(0, per_dim.min(), n_grid + 1)[1:], []
    for arm, g in sub.groupby("arm"):
        curves = []
        for d, h in g.groupby("dim"):
            e = ecdf([regret_curve(y, f) for y, f in zip(h.y, h.f_opt)])
            curves.append(e[np.clip(np.ceil(grid * d).astype(int) - 1, 0, len(e) - 1)])
        rows += [{"arm": arm, "evals_per_dim": x, "ecdf": v} for x, v in zip(grid, np.mean(curves, axis=0))]
    return pd.DataFrame(rows)


# ── Pilot: power and room, set before any stake run ─────────────────────
N_PRIMARY = 3                                               # stake, LIRA vs SBS, LIRA vs L-BFGS-B
G1_ALPHA = 0.05 / N_PRIMARY                                 # Holm's first step among the primary tests


def round_one(studies: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Studies restricted to first-round frozen problems (sampled from the drivers' runs, not LIRA's)."""
    m = studies["meta"]
    keep = set(m.id[m["round"].fillna(1) == 1]) if "round" in m else set(m.id)
    return {k: (v[v.id.isin(keep)] if k == "meta" else v[v.problem.isin(keep)]) for k, v in studies.items()}


def pilot_effects(atlas: pd.DataFrame, dims, min_room: float = MIN_ROOM) -> pd.Series:
    """Per-function A12 of VBS@C against L-BFGS-B at C on frozen problems (smaller gap is better).

    Pairs are formed over all (problem, seed) cells of a function, as for outer regrets.  VBS@C
    counts as better in a cell only when it beats L-BFGS-B by at least `min_room` (the room
    threshold of room.csv); smaller differences are rounding, so the cell ties.  A threshold on the
    room, not a floor on the gaps, also ties cells where every solver is stuck in the same mode.
    """
    a = atlas[atlas.solver.isin(PORTFOLIO) & atlas.dim.isin(list(dims))]
    cell = a.pivot_table(index=["unit", "problem", "seed"], columns="solver", values="gap", aggfunc="mean")
    if cell.empty:
        raise ValueError(f"no frozen problems at d in {sorted(dims)}")
    lbfgsb = cell["lbfgsb"]
    vbs = cell[list(PORTFOLIO)].min(axis=1)
    vbs = vbs.where(lbfgsb - vbs >= min_room, lbfgsb)
    from .stats import a12
    return pd.Series({u: a12(vbs[u].to_numpy(), lbfgsb[u].to_numpy())
                      for u in cell.index.get_level_values("unit").unique()}).sort_index()


def functions_needed(n_units: int, alpha: float = None) -> Optional[int]:
    """Fewest functions with room for the stake test to pass when no function goes the other way.

    VBS@C never loses a cell, so every per-function A12 is at least 0.5 and the exact Wilcoxon p
    is 2 / 2^n over the n functions with room: the pilot can only say whether n is large enough.
    """
    alpha = G1_ALPHA if alpha is None else alpha
    return next((n for n in range(1, n_units + 1)
                 if paired_test(np.r_[np.full(n, 0.6), np.full(n_units - n, 0.5)])["p_wilcoxon"] < alpha), None)


def room_table(atlas: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Room left by L-BFGS-B at C, by dimension and box-size stratum (R1)."""
    from .frozen import SUCCESS_GAP
    a = atlas[atlas.solver.isin(PORTFOLIO)]
    cell = a.pivot_table(index=["problem", "seed"], columns="solver", values="gap", aggfunc="mean").reset_index()
    cell["vbs"] = cell[list(PORTFOLIO)].min(axis=1)
    cell = cell.merge(meta[["id", "dim", "stratum", "rel_side"]], left_on="problem", right_on="id")
    cell["room"] = cell.lbfgsb - cell.vbs
    return cell.groupby(["dim", "stratum"]).agg(
        problems=("problem", "nunique"), median_rel_side=("rel_side", "median"), gap_lbfgsb=("lbfgsb", "mean"),
        gap_vbs=("vbs", "mean"), room=("room", "mean"), share_lbfgsb_fails=("lbfgsb", lambda g: (g >= SUCCESS_GAP).mean()),
        share_with_room=("room", lambda r: (r >= MIN_ROOM).mean())).reset_index()


GO_LEVEL = 0.8                                              # pass probability needed to run the stake block


def stage_pilot(scale: str) -> Dict:
    """Stage `pilot` (after study, before the stake block): go / no-go for the stake, and the room table.

    Per-function effects come from first-round frozen problems (pilot_effects).  Since VBS@C never
    loses a cell, the resampled pass probability is P(Bin(n_stake, q) >= functions_needed), q being
    the share of functions with room: it measures how common room is, not the size of an effect.
    It is written once to gates/pilot.json, only when every frozen problem has a current study,
    and never recomputed, so it is fixed before the closed-loop runs G1 judges.
    """
    from .frozen import STUDY_VERSION
    out = ex.path(scale, "gates", "pilot.json")
    frozen = {f[:-4] for f in os.listdir(os.path.dirname(ex.path(scale, "frozen", "x"))) if f.endswith(".npz")}
    studies = ex.load_studies(scale)
    old = studies["meta"].get("study_version", pd.Series(1, index=studies["meta"].index)).fillna(1) < STUDY_VERSION
    if frozen - set(studies["meta"].id) or old.any():
        raise ValueError(f"{len(frozen - set(studies['meta'].id))} frozen problems lack a study and "
                         f"{int(old.sum())} studies predate study version {STUDY_VERSION}: run `study` first")
    studies = round_one(studies)
    room = room_table(studies["atlas"], studies["meta"])
    room.to_csv(ex.path(scale, "tables", "room.csv"), index=False)
    print(room.to_string(index=False))
    if os.path.exists(out):
        with open(out) as fh:
            res = json.load(fh)
        print(f"[pilot] set on {res['set_at']}; delete {out} to set it again")
        return res
    b = ex.blocks(scale)["stake"]
    dims = sorted({int(p.split("d=")[1]) for p in b["problems"]})
    n_units = len({ex.unit_of(p) for p in b["problems"]})
    s = pilot_effects(studies["atlas"], dims)
    # L-BFGS-B runs are shared with the snapshot block; only the stake's own arms show that it has started.
    stake_done = [t["file"] for t in ex.run_tasks(scale, "stake")
                  if t["arm"] in ("vbs", "lbfgsb_4c") and os.path.exists(t["file"])]
    p_pass = power_by_resampling(s.to_numpy(), n_units=n_units, alpha=G1_ALPHA)
    res = {"dims": dims, "n_pilot_functions": len(s), "n_stake_functions": n_units, "alpha": G1_ALPHA,
           "min_room": MIN_ROOM, "share_functions_with_room": float((s > 0.5).mean()),
           "functions_with_room_needed": functions_needed(n_units), "pass_probability": p_pass,
           "go": bool(p_pass >= GO_LEVEL), "go_level": GO_LEVEL,
           "a12_per_function": s.to_dict(), "stake_runs_present": len(stake_done),
           "set_at": time.strftime("%Y-%m-%d %H:%M:%S"), **ex.git_state()}
    _write_json(out, res)
    print(json.dumps({k: v for k, v in res.items() if k != "a12_per_function"}, indent=1, default=float))
    return res


def _write_json(file: str, obj: Dict):
    with open(file + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(file + ".tmp", file)


# ── Gates ───────────────────────────────────────────────────────────────
def gate_g1(stake: pd.DataFrame, atlas: pd.DataFrame, pilot: Dict) -> Dict:
    """G1 from the stake block alone, with the pilot fixed before it.

    The stake test passes when p < 0.05 / 3.  Then 3p, an upper bound on its Holm-adjusted p
    whatever the two LIRA tests later give, is below 0.05: the decision cannot depend on LIRA.
    This is stricter than the proposal's Holm p < 0.05 (S-28).  A pilot written after stake runs
    existed cannot have been fixed in advance: G1 is then undecided, not failed.
    `atlas` must hold first-round frozen problems only.
    """
    if pilot["stake_runs_present"]:
        raise ValueError(f"the pilot was set with {pilot['stake_runs_present']} stake runs present; "
                         "G1 needs a pilot fixed before the stake block")
    res = paired_test(unit_scores(stake, "vbs", "lbfgsb").to_numpy())
    # "4C does not close the gap": VBS@C still ahead of L-BFGS-B at 4C over functions.
    c4 = paired_test(unit_scores(stake, "vbs", "lbfgsb_4c").to_numpy())
    per_group = atlas[atlas.solver.isin(PORTFOLIO)].groupby(["group", "unit", "solver"]).gap.mean() \
        .groupby(["group", "solver"]).mean().unstack()
    best = per_group.idxmin(axis=1).to_dict()
    ok = [res["a12"] > 0.5 and res["p_wilcoxon"] < G1_ALPHA, c4["a12"] > 0.5 and c4["p_wilcoxon"] < 0.05,
          len(set(best.values())) > 1]
    return {"passed": all(ok), "vbs_beats_lbfgsb": ok[0], "4c_does_not_close": ok[1], "no_single_best": ok[2],
            "alpha": G1_ALPHA, "holm_p_bound": min(1.0, N_PRIMARY * res["p_wilcoxon"]),
            "pilot_go": pilot["go"], "pilot_pass_probability": pilot["pass_probability"], "vbs_vs_lbfgsb": res, "vbs_vs_lbfgsb_4c": c4, "best_per_group": best}


def gate_g2(g2: pd.DataFrame) -> Dict:
    s = paired_test(unit_scores(g2, "adascale_vbs", "adascale_lbfgsb").to_numpy())
    c4 = paired_test(unit_scores(g2, "adascale_vbs", "adascale_lbfgsb_4c").to_numpy())
    v = paired_test(unit_scores(g2, "lbfgsb", "vanilla_bo").to_numpy())
    ok = [s["a12"] > 0.5 and s["p_wilcoxon"] < 0.05, c4["a12"] > 0.5 and c4["p_wilcoxon"] < 0.05,
          not (v["a12"] < 0.5 and v["p_wilcoxon"] < 0.05)]
    return {"passed": all(ok), "stake_under_adascale": ok[0], "4c_does_not_close": ok[1],
            "tr_not_worse_than_vanilla": ok[2], "adascale_vbs_vs_lbfgsb": s, "adascale_vbs_vs_4c": c4,
            "tr_lbfgsb_vs_vanilla_bo": v}


def gate_g3(sig: pd.DataFrame) -> Dict:
    s = sig.set_index("model")
    ok = [s.rho["rank"] >= 0.3, s.rho_within_strata["rank"] > s.rho_within_strata["context"]]
    return {"passed": all(bool(x) for x in ok), "rho": s.rho["rank"], "rho_at_least_0.3": bool(ok[0]),
            "beats_context_within_strata": bool(ok[1]), "within_rank": s.rho_within_strata["rank"],
            "within_context": s.rho_within_strata["context"]}


def gate_g4(sel: pd.DataFrame, primary: pd.DataFrame, overhead: float) -> Dict:
    t = sel.set_index("selector")
    c = t.closed_gap["lira"]
    p = primary[(primary.a == "lira") & (primary.b == "sbs")].iloc[0]
    ok = [c >= 0.3, p.a12 > 0.5 and p.holm_wilcoxon < 0.05, overhead < 0.05]
    return {"passed": all(bool(x) for x in ok), "closed_gap": c, "sbs_to_vbs_room": t.mean_gap["sbs"] - t.mean_gap["vbs"],
            "closes_30_percent": bool(ok[0]),
            "beats_sbs": bool(ok[1]), "overhead": overhead, "overhead_below_5_percent": bool(ok[2])}


# ── Everything ──────────────────────────────────────────────────────────
def analyse(scale: str) -> List[Dict]:
    """Write tables (csv), gates (json) and figures.  Returns the parts that failed."""
    out, gates, problems = {}, {}, []
    state: Dict = {}

    def part(name, fn):
        """One part; missing inputs are reported and the rest goes on."""
        try:
            res = fn()
        except (FileNotFoundError, KeyError, ValueError) as e:
            problems.append({"task": name, "error": f"{type(e).__name__}: {e}"})
            print(f"[analyse] {name}: NOT AVAILABLE ({type(e).__name__}: {str(e)[:150]})")
            return None
        if isinstance(res, pd.DataFrame):
            out[name] = res
            res.to_csv(ex.path(scale, "tables", f"{name}.csv"), index=False)
        return res

    runs = load_runs(scale)
    studies = ex.load_studies(scale)
    table = pd.read_pickle(ex.path(scale, "training.pkl"))
    state.update(runs=runs, studies=studies, table=table)

    # frozen problems
    h = held_out(scale, table)
    sel = part("selectors", lambda: selector_table(h["choice"]))
    sig = part("signal", lambda: signal(h["diff"]))
    dec = part("decomposition", lambda: decomposition(studies))
    part("routing_vs_splitting", lambda: routing_vs_splitting(studies, h["choice"], scale))
    part("rubber_ruler", lambda: rubber_ruler(scale, studies))
    part("stage_a_confusion", lambda: stage_a_confusion(scale, table, set(round_one(studies)["meta"].id)))
    part("probe_icc", lambda: probe_size_icc(studies))
    part("probe_size", lambda: probe_size_selection(scale, studies))
    part("probe_reuse", lambda: probe_reuse(studies))
    part("atlas", lambda: studies["atlas"].assign(success=lambda d: d.gap < 0.01)
         .groupby(["group", "dim", "solver"])[["gap_C4", "gap_C2", "gap", "success"]].mean().reset_index())
    part("misses", lambda: studies["meta"][["id", "unit", "group", "dim", "v_census"] +
                                           [c for c in studies["meta"] if c.startswith("miss_")]])

    # closed loop: families of the protocol
    def primary():
        main = block_runs(runs, scale, "main", ["lira", "lbfgsb", "sbs"])
        d10 = block_runs(runs, scale, "stake", ["vbs", "lbfgsb"])
        both = pd.concat([main.assign(scope="all"), d10.assign(scope="stake")])
        rows = pd.concat([compare_family(d10, [("vbs", "lbfgsb")]),
                          compare_family(main, [("lira", "sbs"), ("lira", "lbfgsb")])], ignore_index=True)
        from .stats import holm
        rows["holm_wilcoxon"], rows["holm_sign"] = holm(rows.p_wilcoxon), holm(rows.p_sign)
        # Where LIRA never leaves L-BFGS-B, wins between the two are trajectory noise (S-19).
        rows["lira_share_not_lbfgsb"] = [np.nan, *[1 - main[main.arm == "lira"].share_lbfgsb.mean()] * 2]
        state["primary_runs"] = both
        return rows

    def secondary():
        a = compare_family(block_runs(runs, scale, "main", ["lira", "memetic", "split"]),
                           [("lira", "memetic"), ("lira", "split")])
        b = compare_family(block_runs(runs, scale, "d10", ["lira", "hedge", "per_run"]),
                           [("lira", "hedge"), ("lira", "per_run")])
        from .stats import holm
        rows = pd.concat([a, b], ignore_index=True)
        rows["holm_wilcoxon"], rows["holm_sign"] = holm(rows.p_wilcoxon), holm(rows.p_sign)
        return rows

    def subgroup():
        """The one planned subgroup test: multimodal functions (f15-24) against the rest."""
        from scipy.stats import mannwhitneyu
        m = block_runs(runs, scale, "main", ["lira", "sbs"])
        s, g = unit_scores(m, "lira", "sbs"), m.groupby("unit").group.first()
        multi = g.loc[s.index].isin(MULTIMODAL).to_numpy()
        return pd.DataFrame([{"a12_multimodal": s[multi].mean(), "a12_rest": s[~multi].mean(),
                              "p_mannwhitney": mannwhitneyu(s[multi], s[~multi]).pvalue}])

    prim = part("primary", primary)
    part("secondary", secondary)
    part("subgroup", subgroup)
    part("primary_by_group", lambda: _by_group(state["primary_runs"], runs))
    part("outer_all_arms", lambda: pd.concat([
        outer_summary(block_runs(runs, scale, b)).assign(block=b)
        for b in ("main", "d10", "controls", "reference", "long", "mabbob")]))
    part("implementation_prior_generality", lambda: compare_family(
        block_runs(runs, scale, "d10", ["lira", "lbfgsb", "lbfgsb_coupled", "lira_gamma", "lbfgsb_gamma", "lira_tree",
                                       "vanilla_lira", "vanilla_lbfgsb"]),
        [("lbfgsb", "lbfgsb_coupled"), ("lira_gamma", "lbfgsb_gamma"), ("lira_tree", "lira"),
         ("vanilla_lira", "vanilla_lbfgsb")]))
    part("outer_baselines", lambda: compare_family(
        block_runs(runs, scale, "d10", ["lira", "turbo1", "gabotr", "hebo", "vanilla_bo", "adascale_lbfgsb",
                                       "iso_bo"]),
        [("lira", b) for b in ("turbo1", "gabotr", "hebo", "vanilla_bo", "adascale_lbfgsb", "iso_bo")]))
    part("mabbob", lambda: compare_family(block_runs(runs, scale, "mabbob"), [("lira", "sbs"), ("lira", "lbfgsb")]))
    part("long", lambda: compare_family(block_runs(runs, scale, "long"), [("lira", "sbs"), ("lira", "lbfgsb")]))
    part("real", lambda: block_runs(runs, scale, "real").groupby(["problem", "arm"]).best
         .agg(["median", "min", "max", "size"]).reset_index())
    part("ecdf", lambda: ecdf_table(block_runs(runs, scale, "main")))
    part("a12_per_function", lambda: _a12_per_function(state["primary_runs"]))
    part("runtime", lambda: runs.groupby(["dim", "arm"])[[c for c in (
        "evals_per_it", "s_fit", "s_probe", "s_features", "s_solve", "s_total", "overhead", "share_lbfgsb")
        if c in runs]].median().reset_index())
    part("time_matched", lambda: compare_family(block_runs(runs, scale, "main", ["lira_tm", "lbfgsb_tm"]),
                                                [("lira_tm", "lbfgsb_tm")]))

    def g0():
        """The old comparison with the cause isolated: same method, only the L-BFGS-B implementation differs."""
        sub = block_runs(runs, scale, "g0")
        t = compare_family(sub, [("gabotr", "qlogei_coupled"), ("gabotr", "qlogei_decoupled"),
                                 ("qlogei_decoupled", "qlogei_coupled")])
        sec = sub.groupby("arm").seconds.mean()
        return t.assign(seconds_a=t.a.map(sec), seconds_b=t.b.map(sec))
    part("g0", g0)

    # gates
    def pilot():
        """G1's power, fixed by stage `pilot` before the stake runs (never recomputed here)."""
        with open(ex.path(scale, "gates", "pilot.json")) as fh:
            return json.load(fh)
    part("pilot", lambda: pd.DataFrame([{k: v for k, v in pilot().items() if k != "a12_per_function"}]))

    def put(name, fn):
        """A gate is frozen in gates/<name>.json once decided; later analyses report the frozen decision."""
        frozen = ex.path(scale, "gates", f"{name}.json")
        if os.path.exists(frozen):
            with open(frozen) as fh:
                gates[name] = json.load(fh)
            print(f"[analyse] {name}: decided on {gates[name]['decided_at']}; delete {frozen} to decide again")
            return
        g = part(name, fn)
        if g is None:
            gates[name] = {"passed": None, "reason": problems[-1]["error"]}
            return
        gates[name] = {**g, "decided_at": time.strftime("%Y-%m-%d %H:%M:%S"), **ex.git_state()}
        _write_json(frozen, gates[name])
    put("G1", lambda: gate_g1(block_runs(runs, scale, "stake"), round_one(studies)["atlas"], pilot()))
    put("G2", lambda: gate_g2(block_runs(runs, scale, "g2")))
    put("G3", lambda: gate_g3(_need(sig, "signal")))
    put("G4", lambda: gate_g4(_need(sel, "selectors"), _need(prim, "primary"),
                              float(runs[runs.arm == "lira"].overhead.median())))
    if dec is not None:
        clean = dec[dec.tie_share == 0]
        gates["RQ2"] = {"gap_falls_by_half": (bool(dec.L_LogEI.mean() <= 0.5 * dec.L_EI.mean())
                                               if dec.L_EI.mean() >= MIN_ROOM else None),   # no gap, no claim
                        "L_EI": dec.L_EI.mean(), "L_LogEI": dec.L_LogEI.mean(),
                        "ga_identical_on_tie_free": float(clean.ga_identical.mean()), "n_tie_free": len(clean)}
    if scale != "full":
        gates["note"] = f"scale '{scale}' checks the software; these are not research results"
    _write_json(ex.path(scale, "tables", "gates.json"), gates)
    print(json.dumps(gates, indent=1, default=float))
    from .figures import draw_all
    draw_all(scale, out, studies)
    return [p for p in problems if p["task"] != "time_matched"]


def _need(x, name):
    if x is None:
        raise ValueError(f"needs '{name}'")
    return x


def _by_group(both: pd.DataFrame, runs) -> pd.DataFrame:
    rows = []
    for (a, b), scope in {("vbs", "lbfgsb"): "stake", ("lira", "sbs"): "all", ("lira", "lbfgsb"): "all"}.items():
        sub = both[both.scope == scope]
        s, g = unit_scores(sub, a, b), sub.groupby("unit").group.first()
        rows += [{"a": a, "b": b, "group": k, "a12": v.mean(), "n_functions": len(v)}
                 for k, v in s.groupby(g.loc[s.index].to_numpy())]
    return pd.DataFrame(rows)


def _a12_per_function(both: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (a, b), scope in {("vbs", "lbfgsb"): "stake", ("lira", "sbs"): "all", ("lira", "lbfgsb"): "all"}.items():
        s = unit_scores(both[both.scope == scope], a, b)
        out.append(pd.DataFrame({"comparison": f"{a} vs {b}", "unit": s.index, "a12": s.to_numpy()}))
    return pd.concat(out)


def price_full_plan() -> pd.DataFrame:
    """G0: core-hours of the full plan, from one measured run per arm and dimension (`--scale pricing`).

    Time per run is scaled by the number of evaluations.  That is too low for the 500-evaluation
    block, where the GP is larger, so it is scaled by evaluations squared there (an upper guess).
    Real problems use the proposal's 2 h per run.  A d = 60 iteration at 1,000 points was measured at about 7 s
    on an idle core (5 s fit, 1 s L-BFGS-B), which supports that figure (implementation_log.md).
    """
    runs = load_runs("pricing")
    sec = runs.groupby(["arm", "dim"]).seconds.mean()
    rows = []
    for name, b in ex.blocks("full").items():
        hours, unpriced = 0.0, set()
        for p in b["problems"]:
            for arm in b["arms"]:
                if name == "real":
                    hours += 2.0 * len(b["seeds"]); continue
                d = int(p.split("d=")[1])
                k = ("lbfgsb" if arm == "sbs" else arm, d)     # the SBS is unknown before training
                t = sec.get(k)
                if t is None and arm in sec.index.get_level_values(0):    # timed in another dimension
                    dd = sec[arm].index.to_numpy()
                    near = int(dd[np.argmin(np.abs(np.log(dd / d)))])
                    t = sec[arm, near] * (d / near) ** 2              # an upper guess for GP-free arms
                if t is None:
                    unpriced.add(k); continue
                hours += t / 3600 * (ex.outer_budget(b["budget"], p) / (20 * d)) ** 2 * len(b["seeds"])
        rows.append({"block": name, "runs": len(b["problems"]) * len(b["arms"]) * len(b["seeds"]),
                     "core_hours": round(hours, 1), "not_priced": sorted(unpriced) or ""})
    return pd.DataFrame(rows)
