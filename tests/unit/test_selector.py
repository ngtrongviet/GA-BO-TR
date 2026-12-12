import numpy as np
import pandas as pd
import pytest

from lira.selection.evaluation import leave_one_group_out, summarise
from lira.selection.selector import SelectorArtifact, labels_and_weights, make_selector


def test_labels_tie_break_towards_sbs():
    L = np.array([[0.0, 0.0, 0.5], [0.2, 0.1, 0.1], [0.3, 0.9, 0.9]])
    y, w, prio = labels_and_weights(L, ["a", "b", "c"], tie_tol=1e-9)
    assert prio[0] == "a" and list(y) == ["a", "b", "a"] and np.allclose(w, [0.5, 0.1, 0.6])


def _synthetic_table(n_groups=8, n=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        for _ in range(n):
            f = rng.random()
            rows.append({"problem_id": f"p{g}", "acquisition": "logei", "rep": 0, "function_group": f"g{g}",
                         "generator": "bbob", "dim": 5, "feat": f,
                         "loss_lbfgsb": 0.0 if f < 0.5 else 0.8, "loss_ga": 0.8 if f < 0.5 else 0.0,
                         "loss_cmaes": 0.3, "loss_sobol": 0.9})
    return pd.DataFrame(rows)


def test_learned_selector_beats_sbs_on_learnable_rule():
    t = _synthetic_table()
    preds = leave_one_group_out(t, ["tree2", "rf"], {"x": ["feat"]}, ["lbfgsb", "ga", "cmaes", "sobol"], tune=False)
    s = summarise(preds)
    assert (s["sel_loss"] < 0.05).all() and (s["sbs_loss"] > 0.2).all()


def test_artifact_refuses_overwrite(tmp_path):
    sel = make_selector("sbs", ["a", "b"], []).fit(np.zeros((2, 0)), np.array([[0.0, 1.0], [0.0, 1.0]]))
    art = SelectorArtifact(sel, [], ["a", "b"], ["g1"])
    art.save(tmp_path / "s.joblib")
    with pytest.raises(FileExistsError):
        art.save(tmp_path / "s.joblib")
