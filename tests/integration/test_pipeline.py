"""End-to-end: capture -> solve -> selector -> closed loop, through the real runner (tiny sizes)."""
from __future__ import annotations

import pytest
import yaml

from lira.analysis import aggregation as agg
from lira.experiments.runner import run_experiment
from lira.selection.features import BASE_SOLVERS, FEATURE_SETS, build_selection_table
from lira.selection.selector import SelectorArtifact, table_matrices, tune_and_fit

TRBO = {"budget_multiplier": 5, "inner_budget": 150, "probe_size": 32, "capture_every": 3, "n_seed_points": 3}


def _write(tmp_path, name, cfg):
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory, monkeypatch_module):
    tmp = tmp_path_factory.mktemp("lira")
    monkeypatch_module.setenv("LIRA_DATA_ROOT", str(tmp))
    cap = _write(tmp, "cap", {"name": "cap", "type": "capture", "problems": {"generator": "bbob", "f": [1, 15, 21], "d": [2]},
                              "seeds": [0, 1], "drivers": ["ga", "sobol"], "trbo": TRBO})
    r1 = run_experiment(cap, workers=1)
    solve = _write(tmp, "solve", {"name": "solve", "type": "solve", "frozen_dirs": ["raw/cap/frozen"],
                                  "acquisitions": ["ei", "logei"], "budgets": [120], "probe_sizes": [32],
                                  "replicates": 1, "feature_probe_sizes": [32], "feature_probe_seeds": [0],
                                  "max_problems": 9, "solvers": {s: {"name": s} for s in BASE_SOLVERS},
                                  "reference": [{"key": "cma_big", "name": "cmaes", "budget": 400}]})
    r2 = run_experiment(solve, workers=2)
    return tmp, cap, solve, r1, r2


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_capture_and_resume(pipeline):
    tmp, cap, _, r1, _ = pipeline
    assert r1["n_failed"] == 0 and r1["n_ok"] == 6
    frozen = list((tmp / "raw" / "cap" / "frozen").glob("fp-*.json"))
    assert len(frozen) >= 6
    again = run_experiment(cap, workers=1)       # resume: nothing left to do
    assert again["n_ok"] == 0 and again["n_failed"] == 0


def test_config_change_refused(pipeline, tmp_path):
    tmp, cap, *_ = pipeline
    cfg = yaml.safe_load(open(cap))
    cfg["seeds"] = [0, 1, 2]
    with pytest.raises(RuntimeError, match="never overwritten"):
        run_experiment(_write(tmp_path, "cap2", cfg), workers=1)


def test_solve_results_are_fair_and_complete(pipeline):
    tmp, *_ , r2 = pipeline
    assert r2["n_failed"] == 0 and r2["n_ok"] == 9
    res = agg.load_results(tmp / "raw" / "solve")
    runs = agg.solve_runs_frame(res)
    assert (runs["n_acq_evals"] <= 120).all()
    # identical shared protocol for every solver: same seed+probe evaluations
    shared = runs.groupby("problem_id")[["seed_evals", "probe_evals"]].nunique()
    assert (shared == 1).all().all()
    assert all(r["validation"]["ok"] for r in res)
    m = agg.reference_max(runs, agg.reference_frame(res))
    g = agg.add_gaps(runs, m)
    assert (g["log_gap"] >= 0).all() and g["rel_ei_loss"].between(0, 1).all()
    assert len(agg.divergence_frame(res)) == 9 * 4


def test_selector_and_closed_loop_with_leakage_guard(pipeline):
    tmp, *_ = pipeline
    res = agg.load_results(tmp / "raw" / "solve")
    runs = agg.add_gaps(agg.solve_runs_frame(res), agg.reference_max(agg.solve_runs_frame(res), agg.reference_frame(res)))
    table = build_selection_table(runs, agg.features_frame(res), agg.context_frame(res), budget=120, probe_size=32)
    train = table[table["function_group"] != "bbob-f21"]
    fn = list(FEATURE_SETS["context+landscape"])
    X, L = table_matrices(train, fn, list(BASE_SOLVERS))
    sel, _ = tune_and_fit("rf", X, L, train["function_group"].to_numpy(), list(BASE_SOLVERS), fn)
    SelectorArtifact(sel, fn, list(BASE_SOLVERS), sorted(train["function_group"].unique())).save(tmp / "sel.joblib")
    cl = {"name": "cl", "type": "closed_loop", "problems": ["bbob:f=21,i=1,d=2"], "seeds": [0],
          "policies": {"lira": {"type": "lira", "selector": str(tmp / "sel.joblib")},
                       "ga": {"type": "fixed", "solver": "ga"},
                       "split": {"type": "split", "components": [["sobol", 0.5, {}], ["lbfgsb", 0.5, {}]]}},
          "trbo": {**TRBO, "capture_every": 0}}
    out = run_experiment(_write(tmp, "cl", cl), workers=1)
    assert out["n_failed"] == 0 and out["n_ok"] == 3
    runs_cl = agg.closed_loop_frame(agg.load_results(tmp / "raw" / "cl"))
    assert (runs_cl["n_evals"] == 10).all() and (runs_cl["n_solver_errors"] == 0).all()
    # leakage guard: a training function must be refused
    cl_bad = {**cl, "name": "cl_bad", "problems": ["bbob:f=1,i=1,d=2"], "policies": {"lira": cl["policies"]["lira"]}}
    bad = run_experiment(_write(tmp, "cl_bad", cl_bad), workers=1)
    assert bad["n_failed"] == 1
    fails = agg.load_failures(tmp / "raw" / "cl_bad")
    assert "leakage guard" in fails["error"].iloc[0]
