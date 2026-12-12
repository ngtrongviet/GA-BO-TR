"""Generate the research notebooks in notebooks/ (single source of truth for their code).

    python scripts/build_notebooks.py            # (re)write notebooks without outputs
    python scripts/build_notebooks.py --execute  # also execute them in a clean kernel

Notebooks only import ``lira`` and read ``$LIRA_DATA_ROOT/raw`` (default experiments/raw);
derived tables/figures go to experiments/processed and experiments/reports (regenerated
idempotently from raw results; raw results are never written by notebooks).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = '''import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from lira.experiments.configs import data_root
from lira.analysis import visualization as viz, aggregation as agg, studies
from lira.utils.provenance import collect_provenance
viz.set_style()
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.precision", 4)
RAW, PROC, REP = data_root() / "raw", data_root() / "processed", data_root() / "reports"
FIG = REP / "figures"; FIG.mkdir(parents=True, exist_ok=True); PROC.mkdir(parents=True, exist_ok=True)
REPO = data_root().parent

def need(p):
    p = Path(p)
    if not p.exists():
        raise FileNotFoundError(f"missing {p}: run the prerequisite experiment listed in the header first")
    return p
print(collect_provenance()["git"], collect_provenance()["packages"]["botorch"])'''


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


NOTEBOOKS: dict[str, list] = {}

# ---------------------------------------------------------------------------------------------
NOTEBOOKS["00_repository_audit"] = [
    md("""# 00 · Repository audit (G0)
Inventory of the legacy GA-BO-TR repository and the facts the LIRA protocol relies on.
**Prerequisites:** none (reads `Phase 3/` read-only).  See `docs/architecture.md` §1 for the narrative audit."""),
    code(SETUP),
    md("## Legacy files"),
    code('''rows = []
for p in sorted(REPO.glob("Phase */**/*")):
    if p.is_file():
        rows.append({"phase": p.relative_to(REPO).parts[0], "path": str(p.relative_to(REPO)), "kb": round(p.stat().st_size / 1024)})
inv = pd.DataFrame(rows); inv.groupby("phase")["kb"].agg(["count", "sum"])'''),
    md("## Stored legacy BBOB sweep: structure and recorded compute"),
    code('''bbob = json.load(open(need(REPO / "Phase 3/results_gabotr/bbob_sweep.json")))
print({m: (len(v), len(next(iter(v.values())))) for m, v in bbob.items()})   # (problems, seeds) per method
pd.read_csv(REPO / "Phase 3/results_gabotr/compute_disclosure.csv")'''),
    md("""## Legacy GA defect (D-L1), demonstrated on the ported code
With γ = 0 the legacy GA compares per-batch normalised fitness values across generations, so it returns the best
point of its initial population."""),
    code('''import torch
from lira.legacy import phase3 as L
tf = L.make_bbob(1, 1, 5)
X0 = L.lhs_sample(5, tf.bounds, np.random.RandomState(0)); y0 = tf.batch(X0); gp = L.build_gp(X0, y0, tf.bounds)
rows = []
for s in range(5):
    calls = []
    def acq(X):
        calls.append(X.copy()); return L.qlogei_div_values(gp, y0, X, X0, 0.0)
    xb, _ = L.GAOptimizer(tf.bounds, 80, 20, 40, seed=s).optimise(acq, warm_start=X0[np.argsort(y0)[:5]])
    raw = lambda X: L.qlogei_values(gp, y0, np.atleast_2d(X))
    allX = np.vstack(calls)
    rows.append({"seed": s, "returned_is_initial_best": bool(np.allclose(xb, calls[0][np.argmax(raw(calls[0]))])),
                 "lost_log_acq": float(raw(allX).max() - raw(xb)[0]), "n_evaluations": len(allX)})
pd.DataFrame(rows)'''),
]

NOTEBOOKS["01_baseline_reproduction"] = [
    md("""# 01 · Baseline reproduction (G0)
Compares CPU re-runs of the ported legacy code with the stored Phase-3 CUDA results.
**Prerequisite:** `python scripts/legacy_regression.py ... --out experiments/reports/legacy_regression_d5_v2.json`
(see `docs/implementation_log.md` for the exact command)."""),
    code(SETUP),
    code('''rep = json.load(open(need(REP / "legacy_regression_d5_v2.json")))
df = pd.DataFrame(rep["rows"])
df["regret_stored"] = df["final_best_stored"] - df["f_opt"]; df["regret_rerun"] = df["final_best_rerun"] - df["f_opt"]
df["rel_diff_final"] = (df["final_best_rerun"] - df["final_best_stored"]).abs() / df["final_best_stored"].abs()
df[["arm", "problem", "seed", "first_divergence_eval", "max_abs_dx_prefix", "regret_stored", "regret_rerun", "rel_diff_final"]]'''),
    code('''summary = df.groupby("arm").agg(n=("seed", "size"), median_first_divergence=("first_divergence_eval", "median"),
                                max_rel_diff_final=("rel_diff_final", "max"))
summary.to_csv(PROC / "legacy_reproduction_summary.csv"); summary'''),
    md("""**Reading.** Initial designs are bit-exact (asserted in `tests/regression`).  GA-BO-TR trajectories agree to
<1e-8 for many iterations and then drift through float noise (CPU vs CUDA linear algebra over repeated GP fits);
TuRBO-1 diverges immediately because its Thompson samples come from device-specific RNG streams (D-L2)."""),
]

NOTEBOOKS["02_acquisition_landscapes"] = [
    md("""# 02 · Acquisition landscapes
2-D slices of EI and LogEI through the trust-region centre of frozen problems: exact-zero EI plateaus,
peakedness and multimodality as the solvers see them.  **Prerequisite:** `pilot_capture_bbob_v1`."""),
    code(SETUP),
    code('''from lira.datasets.frozen_problem import FrozenProblem
from lira.surrogate.acquisitions import posterior_terms
files = sorted(need(RAW / "pilot_capture_bbob_v1/frozen").glob("fp-*.json"))
fps = [FrozenProblem.load(f) for f in files[:: max(1, len(files) // 400)]]
print(len(files), "frozen problems;", len(fps), "loaded for browsing")'''),
    code('''def slice2d(fp, n=120):
    g = fp.rebuild(); ell = np.asarray(fp.hyperparameters["lengthscale"]); i, j = np.argsort(ell)[:2]
    a = np.linspace(fp.tr_lower[i], fp.tr_upper[i], n); b = np.linspace(fp.tr_lower[j], fp.tr_upper[j], n)
    A, B = np.meshgrid(a, b); X = np.tile(fp.center, (n * n, 1)); X[:, i] = A.ravel(); X[:, j] = B.ravel()
    t = posterior_terms(g, X)
    return A, B, t.ei.reshape(n, n), t.logei.reshape(n, n), (i, j)

def pick(pred):
    return next(fp for fp in fps if pred(fp))
examples = {"small TR (late)": pick(lambda f: f.tr_length < 0.05),
            "large TR (early)": pick(lambda f: f.tr_length >= 0.8 and f.outer_iteration < 20)}
fig, axes = plt.subplots(len(examples), 2, figsize=(7.5, 3.2 * len(examples)))
for row, (name, fp) in zip(np.atleast_2d(axes), examples.items()):
    A, B, E, Lg, (i, j) = slice2d(fp)
    im0 = row[0].pcolormesh(A, B, np.where(E > 0, E, np.nan), shading="auto", cmap="Blues"); fig.colorbar(im0, ax=row[0])
    row[0].contour(A, B, (E == 0).astype(float), levels=[0.5], colors="#191919", linewidths=0.8)
    im1 = row[1].pcolormesh(A, B, Lg, shading="auto", cmap="Blues"); fig.colorbar(im1, ax=row[1])
    row[0].set_title(f"EI ({name}); white = exactly 0"); row[1].set_title("LogEI")
    for ax in row:
        ax.set_xlabel(f"x{i}"); ax.set_ylabel(f"x{j}"); ax.grid(False)
    print(name, fp.problem_spec, "t =", fp.outer_iteration, "L =", fp.tr_length, "EI==0 fraction:", float((E == 0).mean()))
fig.tight_layout(); fig.savefig(FIG / "acq_landscape_slices.pdf")'''),
    md("Note: the slices span the two shortest-lengthscale dimensions; other coordinates are fixed at the TR centre."),
]

NOTEBOOKS["03_frozen_inner_problems"] = [
    md("""# 03 · Frozen inner problems (Milestone 2)
Composition of the frozen-problem dataset and validation of exact replay.
**Prerequisites:** `pilot_capture_bbob_v1` (and optionally `pilot_capture_mabbob_v1`)."""),
    code(SETUP),
    code('''from lira.datasets.frozen_problem import FrozenProblem
rows = []
for exp in ["pilot_capture_bbob_v1", "pilot_capture_mabbob_v1"]:
    d = RAW / exp / "frozen"
    if not d.exists():
        print("not available:", exp); continue
    for f in sorted(d.glob("fp-*.json")):
        fp = FrozenProblem.load(f)
        rows.append({"experiment": exp, "problem_id": fp.problem_id, "generator": fp.generator,
                     "function_group": fp.function_group, "dim": fp.dim, "driver": fp.driver,
                     "outer_iteration": fp.outer_iteration, "n_train": fp.n_objective_evals,
                     "tr_length": fp.tr_length, "gp_fit_status": fp.gp_fit_status, "n_seed_points": len(fp.seed_points)})
ds = pd.DataFrame(rows); ds.to_csv(PROC / "frozen_dataset_index.csv", index=False)
ds.groupby(["experiment", "dim"]).agg(n=("problem_id", "size"), functions=("function_group", "nunique"),
                                     median_tr_length=("tr_length", "median"), gp_fit_ok=("gp_fit_status", lambda s: (s == "ok").mean()))'''),
    code('''pd.crosstab(ds["function_group"], ds["driver"]).head(30)'''),
    md("## Replay validation on a random sample (exactness of the rebuilt landscape)"),
    code('''rng = np.random.default_rng(0)
sample = ds.sample(min(60, len(ds)), random_state=0)
val = []
for _, r in sample.iterrows():
    fp = FrozenProblem.load(RAW / r["experiment"] / "frozen" / f"{r['problem_id']}.json")
    val.append({"problem_id": r["problem_id"], **fp.validate()})
val = pd.DataFrame(val)
print("all ok:", bool(val["ok"].all()), "| max |dLogEI|:", val["logei_max_abs_err"].max(), "| max |dmean|:", val["mean_max_abs_err"].max())
val.describe().T[["mean", "max"]]'''),
    code('''fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.8))
for d, g in ds[ds["generator"] == "bbob"].groupby("dim"):
    ax[0].hist(np.log2(g["tr_length"]), bins=20, alpha=0.6, label=f"d={d}")
    ax[1].hist(g["outer_iteration"], bins=20, alpha=0.6, label=f"d={d}")
ax[0].set_xlabel("log2 TR length"); ax[1].set_xlabel("outer iteration"); ax[0].legend(); ax[0].set_ylabel("frozen problems")
fig.tight_layout(); fig.savefig(FIG / "frozen_dataset_composition.pdf")'''),
]

NOTEBOOKS["04_solver_comparison"] = [
    md("""# 04 · Solver comparison: inner gap (G1) and solver dependence (G2)
All solvers, both acquisitions, identical frozen problems, identical shared seed/probe evaluations, B = 2000.
Losses are **reference-normalised empirical gaps** (D-14): `M̂` is the best LogEI found by any run, not a global optimum.
**Prerequisite:** `pilot_solve_bbob_v1`."""),
    code(SETUP),
    code('''SOLVE = "pilot_solve_bbob_v1"
S = studies.load_solve(need(RAW / SOLVE))
print(len(S.results), "problems;", len(S.runs), "solver runs;", len(S.failures), "failed tasks")
print("solver errors:", int((S.runs["status"] == "error").sum()), "| validation ok:", all(r["validation"]["ok"] for r in S.results))'''),
    md("## G1 — inner suboptimality"),
    code('''g1 = studies.g1_gap_summary(S.runs); g1.to_csv(PROC / f"{SOLVE}_g1_summary.csv", index=False); g1'''),
    code('''studies.g1_gap_summary(S.runs, by=("dim", "acquisition", "solver_key"))'''),
    code('''fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for ax, acq in zip(axes, ["ei", "logei"]):
    r = S.runs[S.runs["acquisition"] == acq]
    viz.ecdf(ax, {s: r[r["solver_key"] == s]["rel_ei_loss"].to_numpy() for s in studies.SOLVERS},
             "relative EI loss vs. M̂ (log scale)", logx=True)
    ax.set_title(f"solver optimising {acq.upper()}")
fig.tight_layout(); fig.savefig(FIG / "g1_loss_ecdf.pdf")'''),
    md("### Reference sensitivity: how stable is `M̂`?"),
    code('''rs = agg.reference_sensitivity(S.runs, S.refs)
rs.groupby("variant")["shortfall"].describe(percentiles=[0.5, 0.9, 0.99])'''),
    md("## G2 — does the best solver depend on the problem?"),
    code('''inst = studies.instance_table(S.runs); inst.to_csv(PROC / f"{SOLVE}_instances.csv", index=False)
studies.g2_sbs_vbs(inst)'''),
    code('''studies.g2_winner_shares(inst).pivot_table(index=["acquisition", "dim"], columns="winner", values="share").fillna(0)'''),
    code('''studies.g2_winner_stability(inst)'''),
    code('''fl = studies.g1_function_level(S.runs)
tab = fl[fl["acquisition"] == "logei"].pivot_table(index="function_group", columns=["dim", "solver_key"], values="rel_ei_loss")
tab.to_csv(PROC / f"{SOLVE}_function_table_logei.csv"); tab.round(3)'''),
    md("## Cost: runtime per solver (wall clock, single thread)"),
    code('''S.runs.groupby(["dim", "solver_key"])[["runtime_s", "n_acq_evals", "n_grad_evals"]].median()'''),
]

NOTEBOOKS["05_ei_logei_identification"] = [
    md("""# 05 · EI versus LogEI identification (G3)
Tests — rather than assumes — whether rank-based solvers make identical decisions on EI and LogEI.
Paired runs share every seed; divergence is the first query that differs.  **Prerequisite:** `pilot_solve_bbob_v1`."""),
    code(SETUP),
    code('''S = studies.load_solve(need(RAW / "pilot_solve_bbob_v1"))
paired = studies.g3_paired_quality(S.runs)
summ = studies.g3_summary(S.divergence, paired, S.probe_order)
print(summ.attrs); summ'''),
    md("## Probe level: computed orderings of EI vs LogEI (P = 1024 probe)"),
    code('''o = S.probe_order
print("problems with ≥1 strict inversion:", (o["strict_inversions"] > 0).mean(),
      "| with EI ties resolved by LogEI:", (o["ei_ties_resolved_by_logei"] > 0).mean(),
      "| argmax differs:", (~o["argmax_argmax_equal"]).mean(), "| EI max is exactly 0:", o["argmax_ei_max_is_zero"].mean())
o[["strict_inversions", "ei_ties_resolved_by_logei", "ties_both", "ei_frac_zero"]].describe()'''),
    md("## Identity rate vs. presence of an EI exact-zero plateau"),
    code('''studies.g3_by_plateau(S.divergence, S.probe_order)'''),
    md("## Mechanisms: termination reasons (CMA-ES) and L-BFGS-B messages"),
    code('''def reasons(df):
    out = {}
    for d in df["stop_reasons"].dropna():
        for k, v in d.items():
            out[k] = out.get(k, 0) + v
    return pd.Series(out).sort_values(ascending=False)
for s in ["cmaes", "lbfgsb"]:
    for acq in ["ei", "logei"]:
        r = S.runs[(S.runs["solver_key"] == s) & (S.runs["acquisition"] == acq)]
        print(f"--- {s} / {acq}"); print(reasons(r).head(8).to_string())'''),
    code('''S.runs.groupby(["solver_key", "acquisition"])["n_restarts"].median().unstack()'''),
    code('''fig, ax = plt.subplots(figsize=(5, 3))
for s in studies.SOLVERS:
    p = paired[paired["solver_key"] == s]["delta_ei_minus_logei"]
    ax.hist(np.sign(p) * np.log10(1 + np.abs(p)), bins=40, histtype="step", color=viz.color(s), label=viz.label(s), lw=1.5)
ax.set_xlabel("sign · log10(1 + |LogEI(x_EI) − LogEI(x_LogEI)|)"); ax.set_ylabel("paired runs"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "g3_paired_delta.pdf")'''),
]

NOTEBOOKS["06_ela_analysis"] = [
    md("""# 06 · Landscape features: stability, reproducibility, probe size (G4)
Feature definitions: `docs/landscape_features.md`.  **Prerequisite:** `pilot_solve_bbob_v1`."""),
    code(SETUP),
    code('''S = studies.load_solve(need(RAW / "pilot_solve_bbob_v1"))
nan = studies.g4_nan_rates(S.feats); nan[nan > 0]'''),
    code('''rep = studies.g4_reproducibility(S.feats); rep.to_csv(PROC / "g4_feature_icc.csv", index=False); rep'''),
    code('''ps = studies.g4_probe_size_sensitivity(S.feats)
piv = ps.pivot_table(index="feature", columns="probe_size", values="spearman_vs_ref"); piv.to_csv(PROC / "g4_probe_size.csv")
piv.sort_values(piv.columns[0]).round(3)'''),
    code('''fig, ax = plt.subplots(figsize=(5, 3))
med = ps.groupby("probe_size")["spearman_vs_ref"].median(); q = ps.groupby("probe_size")["spearman_vs_ref"].quantile(0.1)
ax.plot(med.index, med.values, "o-", color=viz.CATEGORICAL[0], label="median over features")
ax.plot(q.index, q.values, "s--", color=viz.CATEGORICAL[1], label="10th percentile")
ax.set_xscale("log", base=2); ax.set_xlabel("probe size P"); ax.set_ylabel("Spearman vs. P = 1024"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "g4_probe_size.pdf")'''),
    md("## Do features differ between instances won by different solvers?"),
    code('''inst = studies.instance_table(S.runs)
f = S.feats[S.feats["probe_size"] == 256].rename(columns={"probe_seed_index": "rep"})
m = inst.merge(f, on=["problem_id", "rep"], suffixes=("", "_f"))
m = m[~m["winner"].str.startswith("tie")]
m.groupby("winner")[["ei_frac_zero", "lei_std", "n_top_clusters", "nn_autocorr", "fdc", "u_max", "best_on_boundary"]].median()'''),
]

NOTEBOOKS["07_lira_selector"] = [
    md("""# 07 · LIRA selector (G5)
Leakage-free evaluation: folds are BBOB functions; hyper-parameters are tuned by nested grouped CV inside training
functions only.  Compares SBS, a-priori rule, depth-2 tree, logistic regression, RF, GBT, RF regression with
context-only / landscape-only / context+landscape features.  VBS is an oracle bound, not a method.
**Prerequisites:** `pilot_solve_bbob_v1`; cross-generator part also `pilot_solve_mabbob_v1`."""),
    code(SETUP),
    code('''from lira.selection.features import FEATURE_SETS, BASE_SOLVERS, build_selection_table
from lira.selection import evaluation as ev
from lira.analysis.statistics import compare_to_control, paired_test, holm
from lira.bo.benchmark import BBOB_GROUPS
S = studies.load_solve(need(RAW / "pilot_solve_bbob_v1"))
table = build_selection_table(S.runs, S.feats, S.ctx, budget=2000, probe_size=256)
print(table.shape, table.attrs, table["function_group"].nunique(), "functions")
FAMILIES = ["sbs", "rule_apriori", "tree2", "logreg", "rf", "gbt", "rf_reg"]'''),
    md("## Leave-one-function-out (nested tuning)"),
    code('''lofo = ev.leave_one_group_out(table, FAMILIES, FEATURE_SETS, list(BASE_SOLVERS), tune=True)
lofo.to_parquet(PROC / "g5_lofo_predictions.parquet")
summ = ev.summarise(lofo); summ.to_csv(PROC / "g5_lofo_summary.csv", index=False); summ'''),
    md("### Paired tests vs. the training-SBS, unit = BBOB function (Holm across selectors × feature sets)"),
    code('''pu = ev.per_unit_losses(lofo)
rows = []
for (sel, fs), g in pu.groupby(["selector", "feature_set"]):
    rows.append({"selector": sel, "feature_set": fs, **paired_test(g["sel_loss"].to_numpy(), g["sbs_loss"].to_numpy())})
tests = pd.DataFrame(rows); tests["p_wilcoxon_holm"] = holm(tests["p_wilcoxon"]); tests["p_sign_holm"] = holm(tests["p_sign"])
tests.to_csv(PROC / "g5_lofo_tests_vs_sbs.csv", index=False)
tests[["selector", "feature_set", "n_units", "wins", "losses", "ties", "mean_diff", "mean_diff_ci_low", "mean_diff_ci_high",
       "rank_biserial", "p_wilcoxon_holm", "p_sign_holm"]].sort_values("mean_diff")'''),
    md("### Landscape vs. context: paired per function (same selector family)"),
    code('''rows = []
for sel in ["rf", "gbt", "logreg", "rf_reg"]:
    w = pu[pu["selector"] == sel].pivot_table(index="function_group", columns="feature_set", values="sel_loss")
    for a in ["landscape", "context+landscape"]:
        rows.append({"selector": sel, "comparison": f"{a} vs context", **paired_test(w[a].to_numpy(), w["context"].to_numpy())})
lc = pd.DataFrame(rows); lc["p_wilcoxon_holm"] = holm(lc["p_wilcoxon"]); lc'''),
    md("## Repeated held-out splits (one function per BBOB class held out)"),
    code('''ho = ev.holdout_splits(table, ["rf", "gbt", "logreg"], FEATURE_SETS, list(BASE_SOLVERS), strata=BBOB_GROUPS, n_repeats=5, tune=True)
ev.summarise(ho)'''),
    md("## Choices made by the selectors"),
    code('''ev.describe_choices(lofo[lofo["feature_set"] == "context+landscape"]).pivot_table(index="selector", columns="choice", values="share").fillna(0).round(3)'''),
    md("## Feature importance (grouped-CV permutation importance, RF, context+landscape)"),
    code('''imp = ev.feature_importance(table, list(FEATURE_SETS["context+landscape"]), list(BASE_SOLVERS), n_repeats=5)
imp.to_csv(PROC / "g5_feature_importance.csv", index=False); imp.head(15)'''),
    md("## Cross-generator: train on all BBOB, test on MA-BBOB"),
    code('''mab = RAW / "pilot_solve_mabbob_v1"
if (mab / "results").exists() and any((mab / "results").glob("*.json")):
    SM = studies.load_solve(mab)
    t2 = build_selection_table(SM.runs, SM.feats, SM.ctx, budget=2000, probe_size=256)
    cg = ev.cross_generator(table, t2, ["sbs", "rule_apriori", "rf", "gbt", "logreg"], FEATURE_SETS, list(BASE_SOLVERS), tune=True)
    cg.to_parquet(PROC / "g5_cross_generator_predictions.parquet")
    display(ev.summarise(cg))
else:
    print("MA-BBOB solve results not available yet")'''),
]

NOTEBOOKS["08_closed_loop_evaluation"] = [
    md("""# 08 · Closed-loop evaluation (G6)
TR-BO with fixed solvers, hybrids, the training-data best fixed solver (SBS) and LIRA (one selector per held-out
function).  Unit = BBOB function; seeds are averaged within a function.  **Prerequisite:** `pilot_closed_loop_bbob_v1`."""),
    code(SETUP),
    code('''from lira.analysis.statistics import compare_to_control
CL = "pilot_closed_loop_bbob_v1"
res = agg.load_results(need(RAW / CL))
runs = agg.closed_loop_frame(res); curves = agg.closed_loop_curves(res)
print(len(runs), "runs;", runs["policy_key"].value_counts().to_dict()); print("failures:", len(agg.load_failures(RAW / CL)))
runs.groupby("policy_key")[["final_regret", "auc_log_regret", "mean_inner_runtime_s", "n_solver_errors"]].median()'''),
    code('''runs["log10_final_regret"] = np.log10(np.maximum(runs["final_regret"], 1e-8))
unit = runs.groupby(["function_group", "dim", "policy_key"], as_index=False)[["log10_final_regret", "auc_log_regret"]].mean()
unit["unit"] = unit["function_group"] + "-d" + unit["dim"].astype(str)
ranks = unit.pivot_table(index="unit", columns="policy_key", values="log10_final_regret").rank(axis=1)
ranks.mean().sort_values()'''),
    md("Control = the strongest *non-LIRA* method by mean rank (reported; the protocol fixes it on training data in the full study)."),
    code('''non_lira = [c for c in ranks.columns if not c.startswith("lira")]
control = ranks[non_lira].mean().idxmin(); print("control:", control)
for metric in ["log10_final_regret", "auc_log_regret"]:
    print(metric); display(compare_to_control(unit, "unit", "policy_key", metric, control))'''),
    code('''fig, ax = plt.subplots(figsize=(5.5, 3.5))
sel = curves[curves["problem_name"].str.contains("-d5")]
viz.convergence(ax, sel)
ax.set_title("BBOB d=5, median and IQR over functions × seeds")
fig.tight_layout(); fig.savefig(FIG / "g6_convergence.pdf")'''),
    md("## What did LIRA choose?"),
    code('''lira_runs = [r for r in res if r.get("policy_key", "").startswith("lira")]
ch = pd.DataFrame([{"function_group": r["function_group"], "solver": it["solver"], "t": it["t"]} for r in lira_runs for it in r["iterations"]])
ch.groupby("function_group")["solver"].value_counts(normalize=True).unstack().fillna(0).round(2) if len(ch) else "no LIRA runs"'''),
]

NOTEBOOKS["09_paper_results"] = [
    md("""# 09 · Paper results
Collects the tables produced by notebooks 04–08 into LaTeX and copies figures.  Re-run 04–08 first; this notebook
only formats what exists in `experiments/processed` (missing pieces are listed, not invented)."""),
    code(SETUP),
    code('''PAPER = REP / "paper"; PAPER.mkdir(exist_ok=True)
wanted = {"g1_summary": "pilot_solve_bbob_v1_g1_summary.csv", "g5_lofo_summary": "g5_lofo_summary.csv",
          "g5_tests": "g5_lofo_tests_vs_sbs.csv", "g4_icc": "g4_feature_icc.csv", "legacy": "legacy_reproduction_summary.csv"}
for key, fn in wanted.items():
    p = PROC / fn
    if not p.exists():
        print("MISSING:", fn); continue
    df = pd.read_csv(p)
    (PAPER / f"{key}.tex").write_text(df.to_latex(index=False, float_format=lambda x: f"{x:.3g}"))
    print("wrote", key, df.shape)
print(sorted(p.name for p in FIG.glob("*.pdf")))'''),
]


def build(execute: bool = False) -> None:
    NB.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        path = NB / f"{name}.ipynb"
        if execute:
            from nbclient import NotebookClient

            try:
                NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
                print("executed", name)
            except Exception as e:  # keep partial outputs; report
                print("FAILED", name, type(e).__name__, str(e).splitlines()[-1] if str(e) else "")
        nbf.write(nb, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.only:
        NOTEBOOKS = {k: v for k, v in NOTEBOOKS.items() if k in a.only}
    build(a.execute)
