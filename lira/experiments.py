"""Experiment plan and runner.

Stages, in order (each one resumes: finished files are never recomputed):

  plan      print the blocks and their run counts
  price     core-hours of the full plan from the measured runs of `--scale pricing`
  run       closed-loop runs of one block
  freeze    sample frozen inner problems from stored runs
  study     atlas, reference, 2x2 design, census, features of frozen problems
  pilot     room table and G1's power from frozen problems; run it before the stake block
  train     selectors: one per held-out function, and one on all functions
  analyse   tables, gates and figures (lira.analysis)

`--scale smoke` is a small end-to-end check.  `--scale full` is the protocol of
the proposal and starts only with --confirm-full.
"""
import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from typing import Dict, List

import lira  # noqa: F401  (sets one BLAS thread before numpy loads)
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SOLVER_ARMS = ["lira", "lbfgsb", "ga", "cmaes", "sobol", "memetic", "split"]
DRIVERS = ["lbfgsb", "ga", "cmaes", "sobol"]
D10_ARMS = ["vbs", "lbfgsb_4c", "hedge", "lbfgsb_coupled", "per_run", "lira_gamma", "lbfgsb_gamma", "lira_tree",
            "vanilla_lira", "turbo1", "gabotr", "hebo", "vanilla_bo", "adascale_lbfgsb", "iso_bo"]
G0_ARMS = ["gabotr", "qlogei_decoupled", "qlogei_coupled"]
EXTRA_D10 = D10_ARMS + ["adascale_vbs", "adascale_lbfgsb_4c", "vanilla_lbfgsb", "cmaes_f", "random"]
HEAVY_ARMS, HEAVY_GB = ("turbo1",), 2.0         # 5,000 joint Thompson candidates: about 1.5 GB per process
PRIMARY = ["lira", "sbs", "lbfgsb"]              # 'sbs' is resolved after training


# ── Plan ────────────────────────────────────────────────────────────────
def bbob(fids, insts, dims):
    return [f"bbob:f={f},i={i},d={d}" for d in dims for f in fids for i in insts]


def blocks(scale: str) -> Dict[str, Dict]:
    """Block -> problems, arms, seeds, outer budget rule.  Counts match the proposal's compute table."""
    if scale == "full":
        F, real = range(1, 25), ["lunar", "push", "rover", "lasso"]
        ma = [f"mabbob:i={i},d={d}" for d in (10, 20) for i in range(1, 25)]
        return {
            # G0: the legacy BBOB setting (48 problems, 5 seeds) with both L-BFGS-B implementations
            "g0": dict(problems=bbob(F, (1,), (5, 10)), arms=G0_ARMS, seeds=range(5), budget="20d"),
            # 72 problems x 3 seeds x 4 solvers: seed 0 on three instances.  A subset of `main`.
            "snapshots": dict(problems=bbob(F, (1, 2, 3), (5, 10, 20)), arms=DRIVERS, seeds=range(1), budget="20d"),
            "stake": dict(problems=bbob(F, (1, 2, 3), (10,)), arms=["lbfgsb", "vbs", "lbfgsb_4c"], seeds=range(5),
                          budget="20d"),
            "g2": dict(problems=bbob(F, (1, 2, 3), (10,)), seeds=range(5), budget="20d",
                       arms=["adascale_lbfgsb", "adascale_vbs", "adascale_lbfgsb_4c", "vanilla_bo", "lbfgsb"]),
            "main": dict(problems=bbob(F, (1, 2, 3), (5, 10, 20)), arms=SOLVER_ARMS, seeds=range(5), budget="20d"),
            "d10": dict(problems=bbob(F, (1, 2, 3), (10,)), arms=D10_ARMS, seeds=range(5), budget="20d"),
            # control the proposal's table lacks: the matched fixed solver for vanilla_lira
            "controls": dict(problems=bbob(F, (1, 2, 3), (10,)), arms=["vanilla_lbfgsb"], seeds=range(5),
                             budget="20d"),
            "reference": dict(problems=bbob(F, (1, 2, 3), (5, 10, 20)), arms=["cmaes_f", "random"], seeds=range(5),
                              budget="20d"),
            "long": dict(problems=bbob(F, (1,), (10,)), arms=PRIMARY, seeds=range(10), budget="500"),
            "mabbob": dict(problems=ma, arms=PRIMARY, seeds=range(10), budget="20d"),
            "real": dict(problems=real, arms=SOLVER_ARMS + ["vanilla_bo"], seeds=range(10), budget="real"),
        }
    if scale == "smoke":
        F = (1, 8, 12, 15, 21, 23)
        return {
            "g0": dict(problems=bbob((1, 15, 21), (1,), (5,)), arms=G0_ARMS, seeds=range(2), budget="8d"),
            "snapshots": dict(problems=bbob(F, (1,), (5,)), arms=DRIVERS, seeds=range(2), budget="8d"),
            "stake": dict(problems=bbob(F, (1,), (5,)), arms=["lbfgsb", "vbs", "lbfgsb_4c"], seeds=range(2),
                          budget="8d"),
            "g2": dict(problems=bbob(F, (1,), (5,)), seeds=range(2), budget="8d",
                       arms=["adascale_lbfgsb", "adascale_vbs", "adascale_lbfgsb_4c", "vanilla_bo", "lbfgsb"]),
            "main": dict(problems=bbob(F, (1,), (5,)), arms=SOLVER_ARMS, seeds=range(2), budget="8d"),
            "d10": dict(problems=bbob(F, (1,), (5,)), arms=D10_ARMS, seeds=range(2), budget="8d"),
            "controls": dict(problems=bbob(F, (1,), (5,)), arms=["vanilla_lbfgsb"], seeds=range(2), budget="8d"),
            "reference": dict(problems=bbob(F, (1,), (5,)), arms=["cmaes_f", "random"], seeds=range(2), budget="8d"),
            "long": dict(problems=bbob((1, 15), (1,), (5,)), arms=PRIMARY, seeds=range(2), budget="60"),
            "mabbob": dict(problems=["mabbob:i=1,d=5", "mabbob:i=2,d=5", "mabbob:i=3,d=5"], arms=PRIMARY,
                           seeds=range(2), budget="8d"),
            "real": dict(problems=["lunar", "push"], arms=["lira", "lbfgsb", "ga", "vanilla_bo"], seeds=range(1),
                         budget="30"),
        }
    if scale == "pricing":                                    # G0: one full-size run per arm, for timing only
        return {f"d{d}": dict(problems=[f"bbob:f=15,i=1,d={d}"], seeds=range(1), budget="20d",
                              arms=SOLVER_ARMS + (EXTRA_D10 if d == 10 else []) + (G0_ARMS if d < 20 else []))
                for d in (5, 10, 20)}
    raise ValueError(scale)


def outer_budget(rule: str, problem_key: str) -> int:
    name, _, arg = problem_key.partition(":")
    if rule == "real":
        return {"lunar": 500, "push": 500, "rover": 1000, "lasso": 1000}[name]
    if rule.endswith("d"):
        return int(rule[:-1]) * int(arg.split("d=")[1])
    return int(rule)


STUDY = {   # frozen-problem settings per scale
    "full": dict(n_snapshots=1200, budget=2000, n_probe=256, n_seeds=5, ref_factor=10, n_census=1000,
                 probe_sizes=(64, 128, 256, 512)),
    "smoke": dict(n_snapshots=48, budget=600, n_probe=128, n_seeds=2, ref_factor=4, n_census=100,
                  probe_sizes=(64, 128)),
}
INNER = {"full": dict(inner_budget=2000, n_probe=256), "pricing": dict(inner_budget=2000, n_probe=256),
         "smoke": dict(inner_budget=600, n_probe=128)}


# ── Files ───────────────────────────────────────────────────────────────
def path(scale: str, *parts) -> str:
    p = os.path.join(ROOT, scale, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def save_run(file: str, run: Dict):
    """Arrays plus one JSON string.  Written to a temporary name first, so a killed job leaves no half file."""
    meta = dict(run["meta"])
    tmp = file + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **{k: v for k, v in run.items() if k != "meta"})
    os.replace(tmp, file)


def load_run(file: str) -> Dict:
    with np.load(file) as z:
        return {**{k: z[k] for k in z.files if k != "meta"}, "meta": json.loads(str(z["meta"]))}


def git_state() -> Dict:
    """Commit of the code and whether the working tree differs from it."""
    import subprocess
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=repo)
    dirty = subprocess.run(["git", "status", "--porcelain", "."], capture_output=True, text=True, cwd=repo)
    return {"git_commit": git.stdout.strip(), "git_dirty": bool(dirty.stdout.strip())}


def environment() -> Dict:
    """Versions that decide the numbers.  SciPy is listed because BoTorch's decoupled
    L-BFGS-B needs SciPy 1.13 to 1.17 and falls back to coupled updates silently."""
    import importlib.metadata as md
    import platform
    v = {p: md.version(p) for p in ("numpy", "scipy", "torch", "gpytorch", "botorch", "cma", "ioh", "pflacco", "hebo",
                                    "pymoo", "scikit-learn", "gymnasium", "box2d")}
    return {"python": platform.python_version(), "platform": platform.platform(), "lira": lira.__version__,
            **git_state(), **v}


def parallel(fn, tasks: List, workers: int, label: str) -> List[Dict]:
    """Run tasks over processes.  Failures are returned and written down, never dropped.

    A worker killed from outside (usually out of memory) breaks the pool.  Finished work is
    kept, and the rest is retried with half the workers.  A task that twice kills a pool
    of one is recorded as a failure and the others go on.  (multiprocessing.Pool would wait forever.)
    """
    failures, t0, left, done, struck = [], time.time(), list(tasks), 0, set()
    if not tasks:
        print(f"[{label}] nothing to do"); return failures
    print(f"[{label}] {len(tasks)} tasks on {workers} workers", flush=True)

    def finish(err):
        nonlocal done
        done += 1
        if err:
            failures.append(err); print(f"  FAILED {err['task']}: {err['error']}", flush=True)
        if done % max(1, len(tasks) // 20) == 0 or done == len(tasks):
            print(f"  {done}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)

    if workers <= 1 and len(tasks) == 1 or workers == 0:      # in this process: for tests and debugging
        for t in tasks:
            finish(fn(t))
        return failures
    while left:
        finished, broken = set(), False
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            jobs = {}
            for i, t in enumerate(left):
                try:
                    jobs[pool.submit(fn, t)] = i
                except BrokenProcessPool:                     # died while tasks were being handed out
                    broken = True
                    break
            for job in as_completed(jobs):                    # results that arrived before a crash count
                try:
                    err = job.result()
                except BrokenProcessPool:
                    broken = True
                    continue
                finished.add(jobs[job]); finish(err)
        if broken:
            if workers == 1:                                  # one worker runs tasks in order
                first = min(set(range(len(left))) - finished)
                if id(left[first]) in struck:
                    finish({"task": str(left[first]), "error": "worker killed twice, probably out of memory"})
                    finished.add(first)
                struck.add(id(left[first]))
            workers = max(1, workers // 2)
            print(f"  a worker was killed; {len(left) - len(finished)} tasks left, now {workers} workers", flush=True)
        left = [t for i, t in enumerate(left) if i not in finished]
    return failures


def _guard(fn, name, *args):
    try:
        fn(*args)
        return None
    except Exception as e:
        return {"task": name, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}


# ── Stage: run ──────────────────────────────────────────────────────────
def selector_file(scale: str, unit: str) -> str:
    """The selector that never saw `unit`.  Units outside BBOB use the one trained on all functions."""
    scale = "smoke" if scale == "pricing" else scale          # timing does not depend on which model routes
    own = path(scale, "selectors", f"without_{unit}.joblib")
    return own if os.path.exists(own) else path(scale, "selectors", "all.joblib")


def _run_task(task: Dict):
    return _guard(_run_one, task["file"], task)


def _run_one(task: Dict):
    import joblib
    from .baselines import OUTER_BASELINES
    from .bo import HARNESS_ARMS, run_bo, time_matched
    from .problems import make_problem
    lira.pin_threads()
    scale, arm, seed, budget = task["scale"], task["arm"], task["seed"], task["budget"]
    problem = make_problem(task["problem"])
    name = arm[:-3] if arm.endswith("_tm") else arm
    if name in OUTER_BASELINES:
        run = OUTER_BASELINES[name](problem, seed, budget)
    else:
        cfg, selector = HARNESS_ARMS[name], None
        if arm.endswith("_tm"):
            with open(path(scale, "sec_per_eval.json")) as fh:
                cfg = time_matched(cfg, json.load(fh)[str(problem.dim)])
        if cfg.selector:
            selector = joblib.load(selector_file(scale, problem.unit))["lira"]
            if cfg.selector == "tree":
                selector = selector.with_options(stage_b="tree")
        run = run_bo(problem, cfg, seed, budget, selector=selector, **INNER[scale])
    run["meta"]["arm"] = arm
    save_run(task["file"], run)


def resolve_arm(scale: str, arm: str, unit: str) -> str:
    """'sbs' -> the best fixed arm on the functions that exclude `unit`."""
    if arm != "sbs":
        return arm
    with open(path(scale, "selectors", "sbs.json")) as fh:
        table = json.load(fh)
    return table.get(unit, table["all"])


def unit_of(problem_key: str) -> str:
    name, _, arg = problem_key.partition(":")
    kw = dict(p.split("=") for p in arg.split(",") if p)
    return f"f{int(kw['f']):02d}" if name == "bbob" else (f"ma{int(kw['i']):02d}-d{kw['d']}" if name == "mabbob" else name)


def run_tasks(scale: str, block: str, suffix: str = "") -> List[Dict]:
    from .bo import run_id
    b, out, seen = blocks(scale)[block], [], set()
    for prob in b["problems"]:
        budget = outer_budget(b["budget"], prob)
        for arm in b["arms"]:
            a = resolve_arm(scale, arm, unit_of(prob)) + suffix
            for seed in b["seeds"]:
                # Blocks share one folder: a run needed by two blocks is computed once.
                f = path(scale, "runs", run_id(a, prob, seed, budget) + ".npz")
                if f not in seen:
                    seen.add(f)
                    out.append(dict(scale=scale, problem=prob, arm=a, seed=int(seed), budget=budget, file=f))
    return out


def stage_run(scale, block, workers, suffix=""):
    todo = [t for t in run_tasks(scale, block, suffix) if not os.path.exists(t["file"])]
    todo.sort(key=lambda t: -t["budget"])                     # long jobs first
    heavy = [t for t in todo if t["arm"] in HEAVY_ARMS]
    fails = parallel(_run_task, [t for t in todo if t["arm"] not in HEAVY_ARMS], workers, f"run {block}{suffix}")
    if heavy:
        import psutil
        fit = int(psutil.virtual_memory().available / 1e9 // HEAVY_GB)
        fails += parallel(_run_task, heavy, max(1, min(workers, fit)), f"run {block}{suffix}, memory-heavy arms")
    _report(scale, f"run_{block}{suffix}", fails)
    return fails


def _report(scale, stage, fails):
    with open(path(scale, "logs", f"{stage}_{time.strftime('%Y%m%d-%H%M%S')}.json"), "w") as fh:
        json.dump({"environment": environment(), "failures": fails}, fh, indent=1)


# ── Stage: freeze and study ─────────────────────────────────────────────
def stage_freeze(scale, round_: int = 1):
    """Round 1 samples the four drivers' runs; round 2 samples LIRA's own runs."""
    from .features import box_over_ls
    from .frozen import freeze_from_run, stratified_choice
    tasks = run_tasks(scale, "snapshots")
    if round_ == 2:
        tasks = [{**t, "file": t["file"].replace("lbfgsb__", "lira__", 1)} for t in tasks if t["arm"] == "lbfgsb"]
    missing = [t["file"] for t in tasks if not os.path.exists(t["file"])]
    if missing:
        sys.exit(f"{len(missing)} runs missing, e.g. {missing[0]}")
    rows = []
    for t in tasks:
        run = load_run(t["file"])
        for i, (L, ls) in enumerate(zip(run["it_length"], run["it_ls"])):
            rows.append((t["file"], i, box_over_ls(float(L), ls), run["meta"]["unit"], run["meta"]["dim"]))
    df = pd.DataFrame(rows, columns=["file", "i", "rel_side", "unit", "dim"])
    dims, total = sorted(df.dim.unique()), STUDY[scale]["n_snapshots"]
    picked = []
    for d in dims:                                            # strata are formed within each dimension
        sub = df[df.dim == d]
        idx, stratum = stratified_choice(sub.rel_side.to_numpy(), sub.unit.to_numpy(), total // len(dims),
                                         seed=1000 * round_ + int(d))
        picked.append(sub.iloc[idx].assign(stratum=stratum[idx]))
    picked = pd.concat(picked)
    for file, g in picked.groupby("file"):
        run = load_run(file)
        for r in g.itertuples():
            fp = freeze_from_run(run, int(r.i))
            fp.meta.update(stratum=int(r.stratum), round=round_)
            out = path(scale, "frozen", fp.id + ".npz")
            if not os.path.exists(out):
                fp.save(out)
    print(f"[freeze] round {round_}: {len(picked)} frozen problems from {len(df)} iterations")
    print(picked.groupby(["dim", "stratum"]).size().unstack(fill_value=0).to_string())


def _study_task(a):
    return _guard(_study_one, a[0], *a)


def _study_one(src, dst, scale):
    from .frozen import FrozenProblem, study
    lira.pin_threads()
    kw = {k: v for k, v in STUDY[scale].items() if k != "n_snapshots"}
    t0 = time.time()
    res = study(FrozenProblem.load(src), **kw)
    res["meta"]["study_seconds"] = time.time() - t0
    with open(dst + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(dst + ".tmp", dst)


def stage_study(scale, workers):
    src = os.path.dirname(path(scale, "frozen", "x"))
    tasks = [(os.path.join(src, f), path(scale, "study", f[:-4] + ".json"), scale) for f in sorted(os.listdir(src))]
    fails = parallel(_study_task, [t for t in tasks if not os.path.exists(t[1])], workers, "study")
    _report(scale, "study", fails)
    return fails


def load_studies(scale) -> Dict[str, pd.DataFrame]:
    """Tables over all studied problems: meta, atlas, quarter, two_by_two, features."""
    folder = os.path.dirname(path(scale, "study", "x"))
    parts: Dict[str, List] = {k: [] for k in ("meta", "atlas", "quarter", "two_by_two", "features")}
    for f in sorted(x for x in os.listdir(folder) if x.endswith(".json")):
        with open(os.path.join(folder, f)) as fh:
            s = json.load(fh)
        m = s["meta"]
        parts["meta"].append({k: v for k, v in m.items() if k != "ref_runs"} | {
            f"ref_{k}": v for k, v in m["ref_runs"].items()})
        tag = {"problem": m["id"], "unit": m["unit"], "group": m["group"], "dim": m["dim"]}
        for k in ("atlas", "quarter", "two_by_two", "features"):
            parts[k] += [{**tag, **r} for r in s[k]]
    return {k: pd.DataFrame(v) for k, v in parts.items()}


def training_table(studies: Dict[str, pd.DataFrame], n_probe: int) -> pd.DataFrame:
    """One row per (problem, probe seed).  Gaps are averaged over solver seeds."""
    g = studies["atlas"].pivot_table(index="problem", columns="solver", values="gap", aggfunc="mean").add_prefix("gap_")
    f = studies["features"].query("n_probe == @n_probe")
    m = studies["meta"].set_index("id")[["v_census", "lbfgsb_cost", "rel_side", "stratum"]]
    return f.merge(g, left_on="problem", right_index=True).merge(m, left_on="problem", right_index=True)


# ── Stage: train ────────────────────────────────────────────────────────
SBS_POOL = ["lbfgsb", "ga", "cmaes", "sobol", "memetic", "split"]


def sbs(table: pd.DataFrame) -> str:
    """Single best solver: smallest mean gap, every function counting equally."""
    per = table.groupby(["unit", "problem"])[[f"gap_{s}" for s in SBS_POOL]].first().groupby("unit").mean().mean()
    return per.idxmin()[len("gap_"):]


def _train_task(a):
    return _guard(_train_one, a[1], *a)


def _train_one(scale, unit):
    import joblib
    from .selectors import FlatSelector, LearnedStageA, LiraSelector
    tab = pd.read_pickle(path(scale, "training.pkl"))
    if unit != "all":
        tab = tab[tab.unit != unit]
    models = {"lira": LiraSelector().fit(tab), "learned_a": LiraSelector(stage_a="learned").fit(tab),
              "context": FlatSelector("context").fit(tab),
              "all_ela": FlatSelector("all_ela", list(tab.columns)).fit(tab),
              # models of the L-BFGS-B minus GA gap difference, for RQ3
              "diff_rank": LearnedStageA(rank_columns()).fit(tab),
              "diff_stage_a": LearnedStageA().fit(tab),
              "diff_context": LearnedStageA(context_columns()).fit(tab),
              "diff_all_ela": LearnedStageA(all_ela_columns(tab)).fit(tab)}
    joblib.dump(models, path(scale, "selectors", "all.joblib" if unit == "all" else f"without_{unit}.joblib"))


def rank_columns():
    from .features import RANK_FEATURES
    return list(RANK_FEATURES)


def context_columns():
    from .features import CONTEXT_FEATURES
    return list(CONTEXT_FEATURES)


def all_ela_columns(tab):
    from .features import feature_names
    return feature_names("all_ela", list(tab.columns))


def stage_train(scale, workers):
    tab = training_table(load_studies(scale), INNER[scale]["n_probe"])
    if not tab.problem.str.contains("bbob").all():
        raise ValueError("training data must be BBOB only")
    tab.to_pickle(path(scale, "training.pkl"))
    units = sorted(tab.unit.unique())
    best = {u: sbs(tab[tab.unit != u]) for u in units} | {"all": sbs(tab)}
    with open(path(scale, "selectors", "sbs.json"), "w") as fh:
        json.dump(best, fh, indent=1)
    fails = parallel(_train_task, [(scale, u) for u in units + ["all"]], workers, "train")
    _report(scale, "train", fails)
    print("[train] single best solver per held-out function:", best)
    return fails


# ── Timing for time-matched reruns and re-pricing ───────────────────────
def stage_timing(scale):
    """Median seconds per inner evaluation of each fixed solver, by dimension (stored runs).

    Memetic and split enter only once the main block has run, so time-matched reruns come after it."""
    rows = []
    for t in run_tasks(scale, "snapshots") + [t for t in run_tasks(scale, "main") if t["arm"] in ("memetic", "split")]:
        if os.path.exists(t["file"]):
            r = load_run(t["file"])
            rows.append((r["meta"]["dim"], t["arm"], float(np.median(r["it_t_solve"] / r["it_evals"]))))
    df = pd.DataFrame(rows, columns=["dim", "arm", "spe"]).groupby(["dim", "arm"]).spe.median().unstack()
    with open(path(scale, "sec_per_eval.json"), "w") as fh:
        json.dump({str(d): r.to_dict() for d, r in df.iterrows()}, fh, indent=1)
    print(df.to_string())


def stage_plan(scale):
    total = 0
    for name, b in blocks(scale).items():
        n = len(b["problems"]) * len(b["arms"]) * len(b["seeds"])
        ev = sum(outer_budget(b["budget"], p) for p in b["problems"]) * len(b["arms"]) * len(b["seeds"])
        sub = " (subset of other blocks)" if name in ("snapshots", "stake") else ""
        total += 0 if sub else n
        print(f"{name:10s} {len(b['problems']):3d} problems x {len(b['arms']):2d} arms x {len(b['seeds']):2d} seeds = "
              f"{n:5d} runs, {ev:8d} evaluations{sub}")
    print(f"total without the subsets: {total} runs")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["plan", "price", "run", "freeze", "study", "pilot", "train", "timing", "analyse",
                                       "env"])
    ap.add_argument("--scale", choices=["smoke", "pricing", "full"], default="smoke")
    ap.add_argument("--block", help="one block of the plan; all blocks when omitted")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--time-matched", action="store_true", help="rerun the block with time-matched inner budgets")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--confirm-full", action="store_true")
    a = ap.parse_args(argv)
    if a.scale == "full" and a.stage in ("run", "study") and not a.confirm_full:
        stage_plan("full")
        sys.exit("Full-scale experiments need --confirm-full.")
    if a.stage == "plan":
        return stage_plan(a.scale)
    if a.stage == "price":
        from .analysis import price_full_plan
        return print(price_full_plan().to_string(index=False))
    if a.stage == "env":
        return print(json.dumps(environment(), indent=1))
    if a.stage == "run" and not a.block:
        fails = [f for b in blocks(a.scale) for f in stage_run(a.scale, b, a.workers)]
    elif a.stage == "run":
        fails = stage_run(a.scale, a.block, a.workers, "_tm" if a.time_matched else "")
    elif a.stage == "freeze":
        fails = stage_freeze(a.scale, a.round)
    elif a.stage == "study":
        fails = stage_study(a.scale, a.workers)
    elif a.stage == "pilot":
        from .analysis import stage_pilot
        stage_pilot(a.scale)
        fails = []
    elif a.stage == "train":
        fails = stage_train(a.scale, a.workers)
    elif a.stage == "timing":
        fails = stage_timing(a.scale)
    else:
        from .analysis import analyse
        fails = analyse(a.scale)
    if fails:
        sys.exit(f"{len(fails)} tasks failed; see results/{a.scale}/logs")


if __name__ == "__main__":
    main()
