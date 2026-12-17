"""Feature identities, invariance and its negative control, routing rule, EXP3, distillation."""
import numpy as np
import pandas as pd
import pytest

from lira.acquisition import Acquisition
from lira.features import (RANK_FEATURES, chain_ends, ela_features, information_content, lira_features,
                           nearest_better, quad_r2, rank_features)
from lira.selectors import DerivedStageA, Exp3, LiraSelector, StageB, StartCounts, closed_gap
from lira.solvers import make_probe
from lira.utils import sobol_in_box
from scipy.spatial.distance import cdist


def bumps(n=600, seed=0):
    """Two Gaussian bumps in the unit square; the global one drains about 70 % of it."""
    Z = np.random.RandomState(seed).rand(n, 2)
    v = np.exp(-20 * ((Z - [0.35, 0.5]) ** 2).sum(1)) + 0.8 * np.exp(-60 * ((Z - [0.9, 0.5]) ** 2).sum(1))
    return Z, v


def test_nearest_better_against_brute_force():
    Z, v = bumps(80)
    D = cdist(Z, Z)
    nb, dist = nearest_better(D, np.argsort(-v, kind="stable"))
    for i in range(80):
        better = np.flatnonzero(v > v[i])
        if len(better) == 0:
            assert nb[i] == -1 and np.isnan(dist[i])
        else:
            assert nb[i] == better[np.argmin(D[i, better])] and dist[i] == D[i, better].min()


def test_chain_ends_need_a_cut():
    """Uncut chains all reach the best point, so the literal basin share would always be 1."""
    Z, v = bumps()
    D, order = cdist(Z, Z), np.argsort(-v, kind="stable")
    nb, dist = nearest_better(D, order)
    assert np.all(chain_ends(D, order, nb, dist, phi=1e9) == order[0])
    assert len(np.unique(chain_ends(D, order, nb, dist))) >= 2


@pytest.mark.parametrize("seed", range(3))
def test_basin_share_and_modes_on_known_landscapes(seed):
    """One bump and two separated bumps in d = 10, at LIRA's probe size.
    The best of 256 points is not at the peak, so the distance correlation stays well below 1."""
    Z = sobol_in_box(256, np.zeros(10), np.ones(10), seed)
    one = rank_features(Z, -((Z - 0.5) ** 2).sum(1))
    two = rank_features(Z, np.logaddexp(-8 * ((Z - 0.3) ** 2).sum(1), -8 * ((Z - 0.8) ** 2).sum(1) - 0.2))
    assert one["mode_count"] == 1 and one["basin_share"] == 1.0 and one["rank_dist_cor"] > 0.4
    assert two["mode_count"] == 2 and two["basin_share"] < 0.9
    assert one["dispersion"] < two["dispersion"]


@pytest.mark.parametrize("cut", ["nbc", "knn"])
def test_rubber_ruler_rank_features_do_not_move(cut):
    Z, v = bumps(256)
    base = rank_features(Z, v, cut=cut)
    for g in (np.exp, np.cbrt, lambda x: 1e5 * x - 3, lambda x: x ** 3):
        assert rank_features(Z, g(v), cut=cut) == base


def test_rubber_ruler_value_features_do_move():
    """Negative control: the ELA features must fail the same test."""
    Z, v = bumps(256)
    a, b = ela_features(Z, v), ela_features(Z, np.exp(5 * v))
    moved = [k for k in a if np.isfinite(a[k]) and abs(a[k] - b[k]) > 0.05 * max(abs(a[k]), 1e-3)]
    assert len(moved) >= 10 and "ela_distr.skewness" in moved
    assert not any(k.startswith("failed") for k in a)


def test_nbc_features_agree_with_pflacco():
    """Our five nbc features are pflacco's, computed on ranks."""
    from pflacco.classical_ela_features import calculate_nbc
    Z, v = bumps(256)
    f, r = rank_features(Z, v), 1.0 + np.argsort(np.argsort(-v))
    ref = calculate_nbc(pd.DataFrame(Z), pd.Series(r))
    for ours, theirs in (("nbc_mean_ratio", "nn_nb.mean_ratio"), ("nbc_sd_ratio", "nn_nb.sd_ratio"),
                         ("nbc_cor", "nn_nb.cor"), ("nbc_coeff_var", "dist_ratio.coeff_var"),
                         ("nbc_indegree_cor", "nb_fitness.cor")):
        assert f[ours] == pytest.approx(ref["nbc." + theirs], rel=1e-9)


def test_information_content_orders_smooth_below_rugged():
    Z = np.random.RandomState(0).rand(300, 2)
    smooth, rough = np.argsort(np.argsort(Z[:, 0])) / 300, np.random.RandomState(1).permutation(300) / 300
    assert information_content(Z, smooth, 0)[1] <= information_content(Z, rough, 0)[1]
    assert 0 <= information_content(Z, rough, 0)[0] <= 1


def test_quad_r2_is_one_for_a_quadratic_and_zero_for_noise():
    Z = np.random.RandomState(0).rand(256, 20)
    assert quad_r2(Z, ((Z - 0.3) ** 2).sum(1)) == pytest.approx(1)
    assert abs(quad_r2(Z, np.random.RandomState(1).randn(256))) < 0.2
    assert np.isnan(quad_r2(Z[:40], Z[:40, 0]))


def test_lira_features_complete(frozen):
    _, acq, lo, hi = frozen
    f = lira_features(acq, make_probe(acq, lo, hi, 128, 0), lo, hi)
    assert set(RANK_FEATURES) <= set(f) and all(np.isfinite(list(f.values())))


# ── Selectors ───────────────────────────────────────────────────────────
def toy_table(n=120, seed=0):
    """Problems where a large basin share means L-BFGS-B wins and dispersion picks GA or CMA-ES."""
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({c: rng.rand(n) for c in RANK_FEATURES})
    for c in ("tie_share", "grad_q25", "grad_q50", "grad_q75", "quad_r2"):
        df[c] = rng.rand(n)
    df["v_census"] = df.basin_share ** 2                      # the probe overstates the basin
    df["gap_lbfgsb"] = (1 - df.v_census) ** 10
    df["gap_ga"] = np.where(df.dispersion < 0.5, 0.05, 0.3)
    df["gap_cmaes"] = np.where(df.dispersion < 0.5, 0.3, 0.05)
    df["gap_sobol"] = 0.6
    return df.assign(problem=[f"p{i}" for i in range(n)], unit=[f"f{i % 8:02d}" for i in range(n)], dim=10,
                     lbfgsb_cost=170.0)


def test_derived_rule_is_the_formula_and_calibration_removes_bias():
    df = toy_table()
    A = DerivedStageA(0.05).fit(df)
    assert A.counts.k(10, 1734) == 10
    f = {"basin_share": 0.5}
    assert A.basin(f) == pytest.approx(0.25, abs=0.06)
    assert A.miss(f, 10, 1734) == pytest.approx(0.75 ** 10, abs=0.03)       # v = share^2 exactly in the toy
    assert A.use_gradient(f, 10, 1734) == (A.miss(f, 10, 1734) <= 0.05)
    # monotone in the basin share, and looser delta never removes L-BFGS-B
    grid = [A.use_gradient({"basin_share": b}, 10, 1734) for b in np.linspace(0, 1, 50)]
    assert grid == sorted(grid)
    assert A.use_gradient({"basin_share": 1.0}, 10, 1734) and not A.use_gradient({"basin_share": 0.0}, 10, 1734)


def test_derived_rule_at_protocol_k_sees_mixed_basins():
    """At k near 100, a feature value shared by problems with v* = 0 and v* = 0.9 misses half the time.
    The plug-in rule (1 - E[v*])^k would put that at 0.55^100 and always keep L-BFGS-B."""
    rng = np.random.RandomState(1)
    phi = rng.rand(400)
    v = np.where(phi < 0.6, np.where(rng.rand(400) < 0.5, 0.0, 0.9), 0.9)
    df = pd.DataFrame({"basin_share": phi, "v_census": v, "problem": [f"p{i}" for i in range(400)], "dim": 10,
                       "lbfgsb_cost": 17.0})
    A = DerivedStageA(0.05).fit(df)
    assert A.counts.k(10, 1734) == 102
    low, high = {"basin_share": 0.3}, {"basin_share": 0.9}
    assert (1 - A.basin(low)) ** 102 < 1e-20                  # the plug-in miss probability
    assert A.miss(low, 10, 1734) == pytest.approx(0.5, abs=0.1) and not A.use_gradient(low, 10, 1734)
    assert A.miss(high, 10, 1734) < 1e-6 and A.use_gradient(high, 10, 1734)
    assert DerivedStageA(0.05, calibrate=False).fit(df).miss(low, 10, 1734) == pytest.approx(0.7 ** 102)


def test_start_counts_interpolate_and_never_drop_below_one():
    c = StartCounts({5: 10.0, 20: 40.0})
    assert c.k(5, 1000) == 100 and c.k(20, 1000) == 25 and 25 < c.k(10, 1000) < 100
    assert c.k(60, 1000) == 25 and c.k(20, 5) == 1


def test_router_learns_the_toy_rule_and_tree_agrees():
    df, test = toy_table(), toy_table(60, seed=9)
    sel = LiraSelector().fit(df)
    tree = sel.with_options(stage_b="tree")
    for f in test.to_dict("records"):
        want = "ga" if f["dispersion"] < 0.5 else "cmaes"
        if abs(f["dispersion"] - 0.5) > 0.05:
            assert sel.B.choose(f) == want and sel.B.choose(f, use_tree=True) == want
            assert tree.route(f, 10, 1734) in ("lbfgsb", want)
    assert sel.B.tree.get_depth() <= 2


def test_stage_b_reads_rank_features_only():
    assert StageB().features == RANK_FEATURES
    assert not any(c.startswith(("ctx", "grad", "tie", "quad")) for c in StageB().features)


def test_exp3_finds_the_rewarding_arm_and_keeps_exploring():
    h = Exp3(3000, seed=0)
    for _ in range(3000):
        s = h.choose()
        r = h.update(-3.0, -0.5 if s == "cmaes" else -3.0)
        assert 0 <= r <= 1
    p = dict(zip(h.arms, h.probs()))
    assert p["cmaes"] > 0.7 and min(p.values()) >= h.gamma / 4 - 1e-12 and sum(p.values()) == pytest.approx(1)


def test_closed_gap():
    assert closed_gap([0.4, 0.2], [0.2, 0.1], [0.0, 0.0]) == pytest.approx(0.5)
    assert np.isnan(closed_gap([0.1], [0.1], [0.1])) and np.isnan(closed_gap([3e-13], [1e-13], [0.0]))


def test_proposition_3_bound_and_proposition_4_identity():
    rng = np.random.RandomState(0)
    v, k = 0.3, 4
    miss = np.mean((rng.rand(200000, k) > v).all(axis=1))
    assert miss == pytest.approx((1 - v) ** k, abs=5e-3)
    C, Q = np.sort(rng.rand(50, 4)), rng.rand(50, 4)
    pick = C[np.arange(50), rng.randint(4, size=50)]
    lhs = pick.mean() - Q.min(1).mean()
    rhs = (pick.mean() - C.min(1).mean()) - (Q.min(1).mean() - C.min(1).mean())
    assert lhs == pytest.approx(rhs)
