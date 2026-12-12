"""Task builders and task functions for the three experiment types.

capture      run the TR-BO outer loop with a driver solver and freeze inner problems
solve        run every (acquisition, solver, budget, probe size, replicate) on each frozen
             problem, plus high-budget reference solvers, landscape features (with a
             probe-size / probe-seed sensitivity grid) and EI/LogEI diagnostics
closed_loop  run the TR-BO outer loop with a given inner policy (fixed / hybrid / LIRA)

Task functions are module-level (picklable under the ``spawn`` start method, which
is what Windows uses) and return JSON-able dicts.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np

from lira.bo.benchmark import function_group, make_problem
from lira.datasets.serialization import content_hash
from lira.experiments.configs import expand_problems, resolve_data_path
from lira.utils.seeds import derive_seed

Task = tuple[str, str, dict[str, Any]]  # (task_id, task_type, payload)


# --------------------------------------------------------------------------- builders
def build_tasks(cfg: dict[str, Any], store_dir: Path) -> list[Task]:
    kind = cfg["type"]
    if kind == "capture":
        tasks = []
        drivers = cfg["drivers"]
        for k, spec in enumerate(expand_problems(cfg["problems"])):
            name = make_problem(spec).name
            for seed in cfg["seeds"]:
                # rotation over (problem index + seed) so that every function sees several drivers
                ds = [drivers[(k + seed) % len(drivers)]] if cfg.get("rotate_drivers", True) else drivers
                for drv in ds:
                    tid = f"{name}-s{seed}-{drv}"
                    tasks.append((tid, "capture", {"spec": spec, "seed": int(seed), "driver": drv,
                                                   "trbo": cfg.get("trbo", {}), "frozen_dir": str(store_dir / "frozen")}))
        return tasks
    if kind == "solve":
        files: list[Path] = []
        for d in cfg["frozen_dirs"]:
            files += sorted(resolve_data_path(d).glob("fp-*.json"))
        if cfg.get("max_problems"):
            rng = np.random.default_rng(int(cfg.get("subsample_seed", 0)))
            idx = np.sort(rng.choice(len(files), size=min(len(files), int(cfg["max_problems"])), replace=False))
            files = [files[i] for i in idx]
        payload = {k: cfg[k] for k in cfg if k not in ("name", "type", "description", "frozen_dirs") and not k.startswith("_")}
        return [(f.stem, "solve", {"path": str(f), **payload}) for f in files]
    if kind == "closed_loop":
        tasks = []
        for spec in expand_problems(cfg["problems"]):
            name = make_problem(spec).name
            for seed in cfg["seeds"]:
                for pkey, pol in cfg["policies"].items():
                    tasks.append((f"{name}-s{seed}-{pkey}", "closed_loop",
                                  {"spec": spec, "seed": int(seed), "policy_key": pkey, "policy": pol,
                                   "trbo": cfg.get("trbo", {}), "allow_group_overlap": bool(cfg.get("allow_group_overlap", False))}))
        return tasks
    raise ValueError(kind)


# --------------------------------------------------------------------------- helpers
def _trbo_config(d: dict[str, Any]):
    from lira.bo.turbo import TRBOConfig

    return TRBOConfig(**d)


def _strip_run(run: dict[str, Any], keep_landscape: bool) -> dict[str, Any]:
    out = dict(run)
    if not keep_landscape:
        out["iterations"] = [{k: v for k, v in it.items() if k != "landscape"} for it in run["iterations"]]
    return out


# --------------------------------------------------------------------------- capture
def run_capture(payload: dict[str, Any]) -> dict[str, Any]:
    from lira.bo.turbo import TRBO, FixedPolicy
    from lira.utils.provenance import package_versions

    problem = make_problem(payload["spec"])
    cfg = _trbo_config(payload["trbo"])
    if cfg.capture_every <= 0:
        raise ValueError("capture experiment needs trbo.capture_every > 0")
    frozen_dir = Path(payload["frozen_dir"])
    saved: list[str] = []

    def sink(fp) -> None:
        path = frozen_dir / f"{fp.problem_id}.json"
        if not path.exists():           # identical content -> identical id; never overwrite
            fp.save(frozen_dir)
        saved.append(fp.problem_id)

    prov = {"packages": package_versions(), "device": cfg.device}
    run = TRBO(problem, FixedPolicy(payload["driver"]), cfg, payload["seed"], capture_sink=sink, provenance=prov).run()
    run = _strip_run(run, keep_landscape=False)
    run["frozen_problem_ids"] = saved
    return run


# --------------------------------------------------------------------------- solve
def _yardstick(fitted, x: np.ndarray | None) -> dict[str, float]:
    from lira.surrogate.acquisitions import posterior_terms

    if x is None:
        return {"logei_at_best": float("-inf"), "ei_at_best": 0.0, "u_at_best": float("nan")}
    t = posterior_terms(fitted, np.asarray(x)[None, :])
    return {"logei_at_best": float(t.logei[0]), "ei_at_best": float(t.ei[0]), "u_at_best": float(t.u[0])}


def _subsample_trace(trace: list[tuple[int, float]], budget: float, fracs=(0.1, 0.25, 0.5, 0.75, 1.0)) -> dict[str, float]:
    out = {}
    for fr in fracs:
        lim = fr * budget
        vals = [v for n, v in trace if n <= lim + 1e-9]
        out[f"{fr:g}"] = float(vals[-1]) if vals else float("-inf")
    return out


def run_solve(payload: dict[str, Any]) -> dict[str, Any]:
    from lira.datasets.frozen_problem import FrozenProblem
    from lira.landscape.diagnostics import (
        argmax_agreement,
        paired_trajectory_divergence,
        pairwise_order_stats,
    )
    from lira.landscape.features import compute_features
    from lira.landscape.probing import run_probe
    from lira.solvers import make_solver

    fp = FrozenProblem.load(payload["path"])
    device = payload.get("device", "cpu")
    val = fp.validate(device)
    if not val["ok"]:
        raise RuntimeError(f"frozen problem {fp.problem_id} failed validation: {val}")
    fitted = fp.rebuild(device)
    ystd = float(np.std(fp.y_train))
    base = int(payload.get("base_seed", 0))
    acqs = payload.get("acquisitions", ["ei", "logei"])
    solvers: dict[str, dict[str, Any]] = payload["solvers"]
    grad_cost = float(payload.get("grad_cost", 0.0))
    reps = int(payload.get("replicates", 3))
    out: dict[str, Any] = {
        "problem_id": fp.problem_id, "problem_spec": fp.problem_spec, "generator": fp.generator,
        "function_group": fp.function_group, "dim": fp.dim, "outer_seed": fp.outer_seed,
        "outer_iteration": fp.outer_iteration, "n_train": fp.n_objective_evals, "driver": fp.driver,
        "tr_length": fp.tr_length, "gp_fit_status": fp.gp_fit_status, "validation": val,
        "hyperparameters": fp.hyperparameters, "turbo_state": fp.turbo_state, "n_seed_points": int(len(fp.seed_points)),
        "context": fp.context,
    }

    # ---- landscape features: probe-size x probe-seed grid (features only, no solver runs)
    feats = []
    for P in payload.get("feature_probe_sizes", [256]):
        for ps in payload.get("feature_probe_seeds", [0]):
            o = fp.make_oracle("logei", 10**9, fitted=fitted)
            pr = run_probe(o, int(P), derive_seed(base, fp.problem_id, "probe", ps), center=fp.center)
            rec = {"probe_size": int(P), "probe_seed_index": int(ps), "features": compute_features(pr, ystd)}
            if P == max(payload.get("feature_probe_sizes", [256])) and ps == 0:
                rec["ei_logei_pairs"] = pairwise_order_stats(pr.terms.ei, pr.terms.logei)
                rec["argmax"] = argmax_agreement(pr.terms.ei, pr.terms.logei)
            feats.append(rec)
    out["features"] = feats

    # ---- main solver grid
    runs, divergences = [], []
    for B in payload.get("budgets", [2000]):
        for P in payload.get("probe_sizes", [256]):
            for rep in range(reps):
                probe_seed = derive_seed(base, fp.problem_id, "probe", rep)
                hist: dict[tuple[str, str], np.ndarray] = {}
                for skey, sdef in solvers.items():
                    for acq in acqs:
                        o = fp.make_oracle(acq, B, grad_cost=grad_cost, fitted=fitted)
                        if P > 0:
                            run_probe(o, int(P), probe_seed, center=fp.center)
                        s_seed = derive_seed(base, fp.problem_id, skey, rep)
                        res = make_solver(sdef["name"], **sdef.get("params", {})).optimize(o, seed=s_seed)
                        r = res.to_dict(include_trace=False)
                        r.pop("x_best", None)
                        r.update(solver_key=skey, budget=B, probe_size=int(P), rep=rep,
                                 anytime=_subsample_trace(res.trace, B), x_best=None if res.x_best is None else res.x_best.tolist(),
                                 **_yardstick(fitted, res.x_best))
                        r["convergence"] = _compact_convergence(r["convergence"])
                        runs.append(r)
                        hist[(skey, acq)] = o.history()[0]
                    if "ei" in acqs and "logei" in acqs:
                        dv = paired_trajectory_divergence(hist[(skey, "ei")], hist[(skey, "logei")])
                        divergences.append({"solver_key": skey, "budget": B, "probe_size": int(P), "rep": rep, **dv})
    out["runs"] = runs
    out["ei_logei_divergence"] = divergences

    # ---- reference solvers (high budget, LogEI) for the empirical reference maximum
    refs = []
    for ref in payload.get("reference", []):
        o = fp.make_oracle(ref.get("acquisition", "logei"), int(ref["budget"]), fitted=fitted)
        res = make_solver(ref["name"], **ref.get("params", {})).optimize(o, seed=derive_seed(base, fp.problem_id, "ref", ref["key"]))
        refs.append({"key": ref["key"], "name": ref["name"], "budget": int(ref["budget"]), "status": res.status,
                     "runtime_s": res.runtime_s, "n_acq_evals": res.n_acq_evals, "error": res.error,
                     "anytime": _subsample_trace(res.trace, int(ref["budget"])), **_yardstick(fitted, res.x_best)})
    out["reference"] = refs
    return out


def _compact_convergence(conv: dict[str, Any]) -> dict[str, Any]:
    """Keep convergence info small: per-restart summaries are reduced to counts of stop reasons."""
    c = dict(conv)
    rs = c.pop("restarts", None)
    if rs is not None:
        reasons: dict[str, int] = {}
        for r in rs:
            if "stop" in r:
                for k in r["stop"]:
                    reasons[k] = reasons.get(k, 0) + 1
            elif "message" in r:
                reasons[str(r["message"])] = reasons.get(str(r["message"]), 0) + 1
        c["n_restarts"] = len(rs)
        c["stop_reasons"] = reasons
        if rs and "nit" in rs[0]:
            c["first_restart_nit"] = rs[0].get("nit")
            c["first_restart_message"] = rs[0].get("message")
        if rs and "iterations" in rs[0]:
            c["first_restart_iterations"] = rs[0].get("iterations")
    return c


# --------------------------------------------------------------------------- closed loop
def make_policy(policy: dict[str, Any], problem_group: str, allow_overlap: bool):
    from lira.bo.turbo import FixedPolicy

    kind = policy["type"]
    if kind == "fixed":
        return FixedPolicy(policy["solver"], policy.get("params", {}), name=policy.get("name", ""))
    if kind == "split":
        return FixedPolicy("split", {"components": policy["components"]}, name=policy.get("name", "split"))
    if kind == "portfolio":
        return FixedPolicy("portfolio", {}, name="portfolio")
    if kind == "lira":
        from lira.selection.routing import RouterPolicy
        from lira.selection.selector import load_selector

        # "{group}" selects a leave-one-function-out artifact trained without this function
        path = str(policy["selector"]).replace("{group}", problem_group)
        art = load_selector(resolve_data_path(path))
        if problem_group in art.train_groups and not allow_overlap:
            raise RuntimeError(f"leakage guard: function group {problem_group} was used to train selector "
                               f"{path}")
        return RouterPolicy(art, solver_params=policy.get("solver_params", {}), name=policy.get("name", "lira"))
    raise ValueError(f"unknown policy type {kind!r}")


def run_closed_loop(payload: dict[str, Any]) -> dict[str, Any]:
    from lira.bo.turbo import TRBO

    problem = make_problem(payload["spec"])
    pol = make_policy(payload["policy"], function_group(payload["spec"]), payload["allow_group_overlap"])
    cfg = _trbo_config(payload["trbo"])
    run = TRBO(problem, pol, cfg, payload["seed"]).run()
    run = _strip_run(run, keep_landscape=payload["policy"]["type"] == "lira")
    run["policy_key"] = payload["policy_key"]
    run["policy_def"] = payload["policy"]
    return run


TASK_FUNCTIONS = {"capture": run_capture, "solve": run_solve, "closed_loop": run_closed_loop}


def execute(task: Task) -> dict[str, Any]:
    """Entry point used by worker processes."""
    from lira.experiments.tracking import track

    tid, kind, payload = task
    rec: dict[str, Any] = {"task_id": tid, "task_type": kind, "payload_hash": content_hash(payload)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with track(rec):
            rec["result"] = TASK_FUNCTIONS[kind](payload)
    return rec
