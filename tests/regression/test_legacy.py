"""Regression against the legacy GA-BO-TR implementation and its stored Phase-3 results.

Stored results were produced on Windows/CUDA (RTX 3060 Ti, torch 2.3.1); we run on
CPU.  Tolerances: initial designs must match bit-exactly in x (objective values to
1e-9 relative: platform libm); the first BO point of GA-BO-TR(no diversity) to 1e-10;
full-trajectory agreement is checked by scripts/legacy_regression.py (reported, not
asserted here, because float noise legitimately accumulates over 95 GP refits).
"""
import json
from pathlib import Path

import numpy as np
import pytest

from lira.legacy import phase3 as L

STORED = Path(__file__).resolve().parents[2] / "Phase 3" / "results_gabotr" / "bbob_sweep.json"
pytestmark = pytest.mark.regression


@pytest.fixture(scope="module")
def stored():
    if not STORED.exists():
        pytest.skip("legacy results not available")
    return json.load(open(STORED))


@pytest.mark.parametrize("name", ["BBOB-f01-i1-d5", "BBOB-f15-i1-d10", "BBOB-f24-i1-d10"])
def test_initial_design_bit_exact(stored, name):
    fid, dim = int(name[6:8]), int(name.split("-d")[1])
    tf = L.make_bbob(fid, 1, dim)
    for run in stored["GA-BO-TR (no diversity)"][name]:
        n_init = max(5, dim)
        X0 = L.lhs_sample(n_init, tf.bounds, np.random.RandomState(run["seed"]))
        assert np.array_equal(X0, np.asarray(run["x_history"][:n_init]))
        assert np.allclose(tf.batch(X0), run["y_history"][:n_init], rtol=1e-9, atol=0)


def test_first_bo_point_reproduces(stored):
    tf = L.make_bbob(8, 1, 5)
    algo = L.GA_BO_TR(bounds=tf.bounds, n_init=5, n_iter=1, acq_type="da_ei", gamma_init=0.0, gamma_final=0.0, seed=1)
    r = algo.run(tf, tf.name)
    ref = np.asarray(stored["GA-BO-TR (no diversity)"][tf.name][1]["x_history"][5])
    assert np.max(np.abs(r.x_history[-1] - ref)) < 1e-10


def test_legacy_ga_defect_is_reproduced():
    """Documents defect D-L1: with gamma = 0 the legacy GA returns its initial-population best."""
    tf = L.make_bbob(1, 1, 5)
    X0 = L.lhs_sample(5, tf.bounds, np.random.RandomState(0))
    y0 = tf.batch(X0)
    gp = L.build_gp(X0, y0, tf.bounds)
    calls = []

    def acq(X):
        calls.append(X.copy())
        return L.qlogei_div_values(gp, y0, X, X0, 0.0)

    x_best, _ = L.GAOptimizer(tf.bounds, pop_size_init=80, pop_size_final=20, n_generations=40, seed=3).optimise(
        acq, warm_start=X0[np.argsort(y0)[:5]])
    raw0 = L.qlogei_values(gp, y0, calls[0])
    assert np.allclose(x_best, calls[0][np.argmax(raw0)])


def test_lira_gp_matches_legacy_gp():
    """M-GP-1: unit-cube inputs == legacy Normalize(bounds) transform (same hyper-parameters / posterior)."""
    from lira.bo.benchmark import make_problem
    from lira.surrogate.acquisitions import posterior_terms
    from lira.surrogate.gp import fit_gp

    tf = L.make_bbob(15, 1, 5)
    p = make_problem("bbob:f=15,i=1,d=5")
    X01 = L.lhs_sample(30, np.array([[0.0, 1.0]] * 5), np.random.RandomState(0))
    y = p.batch(X01)
    gl = L.build_gp(p.to_native(X01), y, tf.bounds)
    gn = fit_gp(X01, y)
    ell_l = gl.covar_module.base_kernel.lengthscale.detach().numpy().ravel()
    assert np.allclose(ell_l, gn.lengthscales(), rtol=1e-4)
    Xq = np.random.default_rng(1).random((50, 5))
    mu_l, _ = L.gp_posterior(gl, p.to_native(Xq))
    assert np.allclose(-posterior_terms(gn, Xq).mean, mu_l, rtol=1e-5, atol=1e-6)
