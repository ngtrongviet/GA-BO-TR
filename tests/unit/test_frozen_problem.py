import numpy as np

from lira.datasets.frozen_problem import FrozenProblem, load_dataset
from lira.landscape.probing import run_probe
from lira.solvers import make_solver


def test_roundtrip_validate_and_identical_replay(small_frozen, tmp_path):
    small_frozen.save(tmp_path)
    (fp,) = load_dataset(tmp_path)
    rep = fp.validate()
    # checksum was computed on the *fitted* model; the rebuilt model differs by the softplus
    # round trip of the raw parameters (~1 ulp), hence a tolerance rather than bitwise equality ...
    assert rep["ok"] and rep["logei_max_abs_err"] < 1e-9 and rep["ei_zero_pattern_equal"]
    # ... whereas two rebuilds from the stored file are bitwise identical:
    from lira.surrogate.acquisitions import posterior_terms
    Xq = np.random.default_rng(0).random((50, 3))
    assert np.array_equal(posterior_terms(fp.rebuild(), Xq).logei, posterior_terms(small_frozen.rebuild(), Xq).logei)

    def solve(problem):
        o = problem.make_oracle("logei", 400)
        run_probe(o, 64, 11, center=problem.center)
        return make_solver("cmaes").optimize(o, seed=2), o.history()[0]

    (r1, X1), (r2, X2) = solve(small_frozen), solve(fp)
    assert np.array_equal(X1, X2) and r1.value_best == r2.value_best


def test_save_refuses_overwrite(small_frozen, tmp_path):
    small_frozen.save(tmp_path)
    try:
        small_frozen.save(tmp_path)
        raise AssertionError("expected FileExistsError")
    except FileExistsError:
        pass


def test_tampering_is_detected(small_frozen):
    d = small_frozen.to_dict()
    d["hyperparameters"] = {**d["hyperparameters"], "outputscale": d["hyperparameters"]["outputscale"] * 1.01}
    fp = FrozenProblem(**d)
    assert not fp.validate()["ok"]


def test_seed_points_charged_to_budget(small_frozen):
    o = small_frozen.make_oracle("ei", 50)
    assert o.counter.by_tag == {"seed": 1} and o.remaining == 49
