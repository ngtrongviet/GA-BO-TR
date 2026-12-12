import numpy as np

from lira.bo.benchmark import make_problem
from lira.bo.turbo import TRBO, FixedPolicy, TRBOConfig
from lira.legacy import phase3 as L


def test_budget_determinism_and_legacy_initial_design():
    cfg = TRBOConfig(budget_multiplier=6, inner_budget=200, probe_size=32)
    runs = [TRBO(make_problem("bbob:f=8,i=1,d=2"), FixedPolicy("cmaes"), cfg, seed=3).run() for _ in range(2)]
    assert len(runs[0]["y_history"]) == 12 and len(runs[0]["best_values"]) == 12 - 5 + 1
    assert np.array_equal(runs[0]["y_history"], runs[1]["y_history"])
    tf = L.make_bbob(8, 1, 2)
    X_leg = L.lhs_sample(5, tf.bounds, np.random.RandomState(3))
    p = make_problem("bbob:f=8,i=1,d=2")
    assert np.array_equal(p.to_native(runs[0]["x_history"][:5]), X_leg)
    for it in runs[0]["iterations"]:
        assert it["n_acq_evals"] <= 200 and it["evals_by_tag"].get("probe", 0) == 32
