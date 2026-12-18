"""Frozen problems and the stored pipeline, at toy size."""
import json

import numpy as np
import pandas as pd
import pytest

from lira import analysis, experiments as ex
from lira.acquisition import Acquisition
from lira.bo import HARNESS_ARMS, run_bo
from lira.frozen import ATLAS_SOLVERS, FrozenProblem, freeze_from_run, gap, stratified_choice, study
from lira.problems import make_problem


@pytest.fixture(scope="module")
def run():
    return run_bo(make_problem("bbob:f=21,i=1,d=3"), HARNESS_ARMS["lbfgsb"], 0, 20, inner_budget=300, n_probe=64)


def test_frozen_problem_is_the_one_bo_saw(run, tmp_path):
    ex.save_run(str(tmp_path / "r.npz"), run)
    back = ex.load_run(str(tmp_path / "r.npz"))
    assert np.array_equal(back["Z"], run["Z"]) and back["meta"]["run_id"] == run["meta"]["run_id"]
    for i in (0, 7, 14):
        fp = freeze_from_run(back, i)
        fp.save(str(tmp_path / "f.npz"))
        fp = FrozenProblem.load(str(tmp_path / "f.npz"))
        x = run["Z"][run["it_n"][i]]                          # the point BO chose, and the LogEI it logged
        assert Acquisition(fp.gp).value(x)[0] == pytest.approx(run["it_logei"][i], abs=1e-6)
    assert not [p for p in tmp_path.iterdir() if ".tmp" in p.name]


def test_study_identities(run):
    s = study(freeze_from_run(run, 10), budget=300, n_probe=64, n_seeds=2, ref_factor=3, n_census=40,
              probe_sizes=(32, 64), with_ela=False)
    a = pd.DataFrame(s["atlas"])
    assert set(ATLAS_SOLVERS) <= set(a.solver) and a.gap.between(0, 1).all()
    ok = a.dropna(subset=["gap_C4"])
    assert (ok.gap_C4 >= ok.gap_C2 - 1e-12).all() and (ok.gap_C2 >= ok.gap - 1e-12).all()
    t = pd.DataFrame(s["two_by_two"])
    c = t[t.solver == "check"]
    assert c.ga_identical[c.pair_disagree == 0].all()         # negative control of RQ2
    assert 0 < s["meta"]["v_census"] <= 1 and len(s["features"]) == 4
    json.dumps(s)


def test_gap_definition():
    assert gap(-2.0, -2.0) == 0 and gap(np.log(0.5), 0.0) == pytest.approx(0.5) and gap(-1e6, 0.0) == 1.0


def test_stratified_choice_is_balanced():
    rng = np.random.RandomState(0)
    x = np.exp(np.concatenate([rng.uniform(0, 0.1, 900), rng.uniform(0.1, 5, 300)]))
    units = rng.choice(["a", "b", "c"], 1200, p=[0.8, 0.1, 0.1])
    idx, s = stratified_choice(x, units, 120, 0)
    assert len(set(idx)) == 120 and np.all(np.bincount(s[idx], minlength=6) == 20)
    for k in range(6):                                        # functions take turns inside a stratum
        have, got = (pd.Series(units[q]).value_counts() for q in (np.flatnonzero(s == k), idx[s[idx] == k]))
        for u in have.index:
            assert got.get(u, 0) >= min(have[u], 20 // 3)


def test_full_plan_matches_the_proposal():
    b = ex.blocks("full")
    n = {k: len(v["problems"]) * len(v["arms"]) * len(v["seeds"]) for k, v in b.items()}
    assert (n["main"], n["d10"], n["long"], n["mabbob"], n["real"], n["snapshots"]) == (7560, 5400, 720, 1440, 320, 864)
    assert ex.outer_budget("20d", "bbob:f=1,i=1,d=10") == 200 and ex.outer_budget("real", "rover") == 1000
    with pytest.raises(SystemExit):
        ex.main(["run", "--scale", "full", "--block", "main"])
    with pytest.raises(SystemExit):
        ex.main(["study", "--scale", "full"])


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    """freeze -> study -> train -> routed run -> tables, on four functions."""
    monkeypatch.setattr(ex, "ROOT", str(tmp_path))
    F = (1, 8, 15, 21)
    tiny = dict(problems=ex.bbob(F, (1,), (2,)), seeds=range(1), budget="12")
    plan = {"snapshots": dict(tiny, arms=ex.DRIVERS), "main": dict(tiny, arms=ex.SOLVER_ARMS),
            "stake": dict(tiny, arms=["lbfgsb", "vbs", "lbfgsb_4c"])}
    monkeypatch.setattr(ex, "blocks", lambda scale: plan)
    monkeypatch.setitem(ex.STUDY, "smoke", dict(n_snapshots=24, budget=200, n_probe=32, n_seeds=2, ref_factor=2,
                                                n_census=20, probe_sizes=(32, 64)))
    monkeypatch.setitem(ex.INNER, "smoke", dict(inner_budget=200, n_probe=32))
    assert ex.stage_run("smoke", "snapshots", 0) == []
    ex.stage_freeze("smoke")
    assert ex.stage_study("smoke", 0) == []
    pilot = analysis.stage_pilot("smoke")
    assert pilot["stake_runs_present"] == 0 and 0 <= pilot["pass_probability"] <= 1
    assert pilot["functions_with_room_needed"] is None and not pilot["go"]    # 4 functions can never pass
    assert (tmp_path / "smoke" / "tables" / "room.csv").exists()
    assert ex.stage_train("smoke", 0) == [] and ex.stage_run("smoke", "stake", 0) == []
    # G1 is decided from the stake block alone, before any LIRA run exists (protocol step 3)
    missing = {p["task"] for p in analysis.analyse("smoke")}
    assert "primary" in missing and "G1" not in missing
    g1 = json.loads((tmp_path / "smoke" / "gates" / "G1.json").read_text())
    assert g1["passed"] is False and g1["pilot_go"] is False
    assert g1["holm_p_bound"] == pytest.approx(min(1.0, 3 * g1["vbs_vs_lbfgsb"]["p_wilcoxon"]))
    assert analysis.stage_pilot("smoke")["set_at"] == pilot["set_at"]          # the power is never reset
    assert ex.stage_run("smoke", "main", 0) == []
    ex.stage_timing("smoke")
    missing = {p["task"] for p in analysis.analyse("smoke")}
    assert json.loads((tmp_path / "smoke" / "gates" / "G1.json").read_text()) == g1   # frozen once decided
    assert not missing & {"selectors", "stage_a_confusion", "signal", "decomposition", "routing_vs_splitting",
                          "rubber_ruler", "primary", "G1", "G3", "G4", "ecdf"}
    assert {"secondary", "G2", "mabbob"} <= missing           # absent blocks are reported, not invented
    r = pd.read_csv(tmp_path / "smoke" / "tables" / "rubber_ruler.csv")
    assert not r[r.order_kept].lira_changed.any()
    for i in range(1, 8):
        assert list((tmp_path / "smoke" / "figures").glob(f"fig{i}_*.pdf"))
    # a second call finds nothing to do
    assert all(ex.os.path.exists(t["file"]) for t in ex.run_tasks("smoke", "main"))


def test_failed_tasks_are_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "ROOT", str(tmp_path))
    f = ex.parallel(ex._run_task, [dict(scale="smoke", problem="bbob:f=1,i=1,d=2", arm="no_such_arm", seed=0, budget=8,
                                        file=str(tmp_path / "x.npz"))], 1, "t")
    assert len(f) == 1 and "KeyError" in f[0]["error"]


def _die_or_work(task):
    """Module level, so spawned workers can import it."""
    import os
    import signal
    from pathlib import Path
    name, folder = task
    kill = getattr(signal, "SIGKILL", signal.SIGTERM)          # Windows has no SIGKILL; SIGTERM there is TerminateProcess
    if name == "killer":
        os.kill(os.getpid(), kill)                            # what the kernel does when memory runs out
    if name == "once" and not (Path(folder) / "died").exists():
        (Path(folder) / "died").touch(); os.kill(os.getpid(), kill)
    (Path(folder) / name).touch()


def test_killed_workers_are_retried_then_reported(tmp_path):
    tasks = [(n, str(tmp_path)) for n in ("once", "a", "b", "killer", "c")]   # order fixes who dies first
    fails = ex.parallel(_die_or_work, tasks, 2, "t")
    assert len(fails) == 1 and "killer" in fails[0]["task"] and "killed" in fails[0]["error"]
    assert all((tmp_path / n).exists() for n in ("a", "b", "c", "once"))
