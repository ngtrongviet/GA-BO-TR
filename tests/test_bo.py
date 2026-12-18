"""Trust region, loop, arms, leakage guard, baselines."""
import numpy as np
import pandas as pd
import pytest

from lira.baselines import OUTER_BASELINES
from lira.bo import HARNESS_ARMS, TurboState, initial_design, run_bo, time_matched, trust_region
from lira.problems import make_problem
from lira.selectors import LiraSelector
from test_features_selectors import toy_table

SMALL = dict(inner_budget=300, n_probe=64)


@pytest.fixture(scope="module")
def selector():
    return LiraSelector().fit(toy_table())                   # units f00..f07


def test_turbo_state_machine():
    s = TurboState(5)
    assert s.failure_tolerance == 5 and TurboState(2).failure_tolerance == 4
    for _ in range(3):
        s.update(1.0, 2.0)
    assert s.length == 1.6 and s.successes == 0
    for _ in range(3):
        s.update(1.0, 2.0)
    assert s.length == 1.6                                    # capped
    for _ in range(5):
        s.update(2.0, 2.0)
    assert s.length == 0.8 and s.failures == 0
    s.update(1.9999, 2.0)                                     # below the 1e-3 relative threshold: a failure
    assert s.failures == 1
    t = TurboState(5)
    n = 0
    while not t.restart:
        t.update(1.0, 1.0); n += 1
    assert n == 5 * 7                                         # 0.8 / 2^7 is the first length below 2^-7


def test_trust_region_shape():
    c, ls = np.full(3, 0.5), np.array([0.5, 1.0, 2.0])
    lo, hi = trust_region(c, 0.1, ls)
    assert np.allclose((hi - lo) / ls, 0.1) and np.prod(hi - lo) == pytest.approx(0.1 ** 3)
    lo, hi = trust_region(np.zeros(3), 1.6, ls)
    assert np.all(lo == 0) and np.all(hi <= 1)


@pytest.mark.parametrize("arm", list(HARNESS_ARMS))
def test_every_harness_arm_spends_both_budgets(arm, selector):
    p, cfg = make_problem("sphere:d=3"), HARNESS_ARMS[arm]
    r = run_bo(p, cfg, 0, 12, selector=selector, **SMALL)
    assert r["Z"].shape == (12, 3) and len(r["y"]) == 12
    C = 300 * cfg.budget_factor
    want = 64 + 4 * (C - 64) if cfg.policy == "vbs" else C
    assert set(r["it_evals"]) == {want}
    assert np.array_equal(r["Z"][:5], initial_design(p, 0))   # every arm starts from the same design
    assert np.array_equal(r["y"], [p(z) for z in r["Z"]])
    assert np.all(r["it_logei"] >= r["it_logei_probe"])
    if cfg.use_tr:
        assert np.all(r["Z"][5:] >= r["it_lo"] - 1e-12) and np.all(r["Z"][5:] <= r["it_hi"] + 1e-12)


def test_runs_are_reproducible_and_seeds_differ(selector):
    p = make_problem("bbob:f=15,i=1,d=3")
    a, b, c = (run_bo(p, HARNESS_ARMS["lira"], s, 14, selector=selector, **SMALL) for s in (0, 0, 1))
    assert np.array_equal(a["Z"], b["Z"]) and not np.array_equal(a["Z"], c["Z"])


def test_arms_share_the_first_inner_problem():
    """Same design, GP, box and probe; only the solver differs."""
    p = make_problem("bbob:f=15,i=1,d=3")
    a, b = (run_bo(p, HARNESS_ARMS[m], 0, 6, **SMALL) for m in ("lbfgsb", "ga"))
    for k in ("it_lo", "it_hi", "it_ls", "it_logei_probe"):
        assert np.array_equal(a[k][0], b[k][0])


def test_leakage_guard(selector):
    with pytest.raises(ValueError, match="leakage"):
        run_bo(make_problem("bbob:f=3,i=1,d=3"), HARNESS_ARMS["lira"], 0, 8, selector=selector, **SMALL)
    with pytest.raises(ValueError, match="trained selector"):
        run_bo(make_problem("sphere:d=3"), HARNESS_ARMS["lira"], 0, 8, **SMALL)


def test_restart_forgets_old_data_and_counts_the_new_design():
    p = make_problem("sphere:d=2")
    p.func = lambda x: 1.0                                    # never a success: shrink until restart
    r = run_bo(p, HARNESS_ARMS["sobol"], 0, 60, **SMALL)
    t = np.flatnonzero(r["it_restart"])
    assert len(t) >= 1 and len(r["y"]) == 60
    i = t[0]
    assert r["it_start"][i + 1] == r["it_n"][i] + 1 and r["it_n"][i + 1] == r["it_start"][i + 1] + 5
    assert r["it_length"][i + 1] == 0.8


def test_per_run_selector_never_switches(selector):
    r = run_bo(make_problem("sphere:d=3"), HARNESS_ARMS["per_run"], 0, 15, selector=selector, **SMALL)
    assert len(set(r["it_choice"])) == 1


def test_time_matching_scales_budgets():
    arm = time_matched(HARNESS_ARMS["ga"], {"lbfgsb": 2e-4, "ga": 1e-4})
    r = run_bo(make_problem("sphere:d=3"), arm, 0, 7, **SMALL)
    assert set(r["it_evals"]) == {600}


@pytest.mark.parametrize("name", list(OUTER_BASELINES))
def test_outer_baselines_run_reproducibly(name):
    p = make_problem("sphere:d=2")
    a, b = (OUTER_BASELINES[name](p, 0, 8) for _ in range(2))
    assert a["Z"].shape == (8, 2) and len(a["y"]) == 8
    assert np.all((a["Z"] >= 0) & (a["Z"] <= 1))
    assert np.allclose(a["y"], [p(z) for z in a["Z"]])
    assert np.allclose(a["Z"], b["Z"], atol=1e-6)


def test_problem_optima():
    """No random point beats a BBOB optimum, and keys rebuild the same problem."""
    rng = np.random.RandomState(0)
    for f in (1, 8, 15, 24):
        p, q = (make_problem(f"bbob:f={f},i=2,d=5") for _ in range(2))
        z = rng.rand(5)
        assert p(z) == q(z) and min(p(x) for x in rng.rand(200, 5)) > p.f_opt


def test_threads_are_pinned_even_when_preset():
    """B13: a preset OMP_NUM_THREADS and torch imported before lira must not leave more than one thread."""
    import json
    import os
    import subprocess
    import sys
    code = ("import torch, lira, json; lira.pin_threads(); s = lira.thread_state(); "
            "print(json.dumps(s))")
    env = {**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=root, capture_output=True, text=True, check=True)
    s = json.loads(out.stdout.strip().splitlines()[-1])
    assert set(s["env"].values()) == {"1"} and s["torch"] == 1 and all(n == 1 for _, n in s["pools"])
