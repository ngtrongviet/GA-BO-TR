import numpy as np

from lira.analysis.statistics import holm, paired_test, rank_biserial_paired, win_loss_tie
from lira.landscape.diagnostics import paired_trajectory_divergence, pairwise_order_stats
from lira.utils.seeds import derive_seed


def test_holm_known_values():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.isnan(holm([np.nan, 0.5])[0])


def test_paired_test_and_ties():
    a = np.array([1, 2, 3, 4, 5, 6, 7, 8.0])
    b = a + np.array([1, 1, 1, 1, 1, 1, 0, 1.0])
    r = paired_test(a, b, tie_tol=0.0)
    assert r["wins"] == 7 and r["ties"] == 1 and r["losses"] == 0 and r["n_untied"] == 7
    assert r["p_sign"] < 0.05 and r["rank_biserial"] == -1.0
    assert win_loss_tie(a, b, tie_tol=2.0)["ties"] == 8


def test_rank_biserial_symmetry():
    rng = np.random.default_rng(0)
    a, b = rng.random(20), rng.random(20)
    assert np.isclose(rank_biserial_paired(a, b), -rank_biserial_paired(b, a))


def test_pairwise_order_stats():
    ei = np.array([0.0, 0.0, 1e-5, 2e-5])
    lg = np.array([-900.0, -800.0, np.log(1e-5), np.log(2e-5)])
    s = pairwise_order_stats(ei, lg)
    assert s["strict_inversions"] == 0 and s["ei_ties_resolved_by_logei"] == 1 and s["n_pairs"] == 6


def test_trajectory_divergence():
    X = np.arange(12.0).reshape(6, 2)
    Y = X.copy()
    Y[4] += 1
    assert paired_trajectory_divergence(X, Y)["first_divergence"] == 4
    assert paired_trajectory_divergence(X, X)["identical"]


def test_derive_seed_stable():
    assert derive_seed(0, "gp", 3) == derive_seed(0, "gp", 3)
    assert derive_seed(0, "gp", 3) != derive_seed(0, "gp", 4) != derive_seed(1, "gp", 3)
    assert derive_seed(42, "probe", 0) == 1939606156  # golden value: must never change across versions
