"""Statistics against SciPy, brute force and hand-computed cases."""
import numpy as np
import pandas as pd
import pytest

from lira.stats import (TARGETS, a12, compare_family, ecdf, holm, icc, paired_test, power_by_resampling,
                        regret_curve, sign_test_wins_needed, unit_scores)


def test_a12_against_brute_force():
    rng = np.random.RandomState(0)
    a, b = rng.randint(0, 6, 15), rng.randint(0, 6, 12)
    assert a12(a, b) == pytest.approx(np.mean([(x < y) + 0.5 * (x == y) for x in a for y in b]))
    assert a12([1, 2], [3, 4]) == 1.0 and a12([1, 1], [1, 1]) == 0.5
    assert a12(a, b) + a12(b, a) == pytest.approx(1)


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.9, 0.8]), [1.0, 1.0])


def test_nineteen_wins_of_24_as_in_the_protocol():
    assert sign_test_wins_needed(24) == 19


def test_paired_test_null_is_calibrated_and_ties_are_counted():
    assert paired_test(np.full(24, 0.5))["p_wilcoxon"] == 1.0
    r = paired_test(np.array([0.5, 0.7, 0.9, 0.2]))
    assert (r["wins"], r["losses"], r["ties"]) == (2, 1, 1)
    rng = np.random.RandomState(0)
    p = [paired_test(0.5 + rng.randn(24) * 0.1)["p_wilcoxon"] for _ in range(1000)]
    assert 0.03 < np.mean(np.array(p) < 0.05) < 0.07


def runs(effect):
    rng, rows = np.random.RandomState(0), []
    for u in range(12):
        for inst in (1, 2):
            for s in range(5):
                base = 10.0 ** rng.uniform(-2, 1)
                rows += [dict(arm="a", unit=f"f{u}", dim=5, instance=inst, seed=s, budget=100, f_opt=0.0,
                              best=base * effect),
                         dict(arm="b", unit=f"f{u}", dim=5, instance=inst, seed=s, budget=100, f_opt=0.0, best=base)]
    return pd.DataFrame(rows)


def test_function_is_the_unit():
    df = runs(1e-4)
    assert len(unit_scores(df, "a", "b")) == 12
    r = compare_family(df, [("a", "b"), ("b", "a")])
    assert r.wins[0] == 12 and r.losses[1] == 12 and r.a12[0] > 0.9 and r.holm_wilcoxon[0] < 0.01
    with pytest.raises(ValueError):                           # a missing cell is an error, not a smaller sample
        unit_scores(df[~((df.arm == "a") & (df.unit == "f3"))], "a", "b")


def test_regret_floor_makes_solved_runs_tie():
    df = runs(1.0)
    df["best"] = np.where(df.arm == "a", 1e-12, 1e-10)
    assert np.allclose(unit_scores(df, "a", "b"), 0.5)


def test_power_grows_with_the_effect():
    rng = np.random.RandomState(0)
    e = rng.randn(24) * 0.1
    e -= e.mean()                                            # no effect in the pilot sample itself
    weak, strong = 0.5 + e, 0.62 + e
    assert power_by_resampling(weak, n_boot=300) < 0.3 < 0.95 < power_by_resampling(strong, n_boot=300)


def test_ecdf_and_icc():
    assert len(TARGETS) == 51
    c = regret_curve(np.array([100.0, 1.0, 5.0, 0.0]), 0.0)
    assert np.allclose(c, [100, 1, 1, 1e-8])
    e = ecdf([c])
    assert e[0] == pytest.approx(1 / 51) and e[-1] == 1.0 and np.all(np.diff(e) >= 0)
    rng = np.random.RandomState(0)
    s = rng.randn(400, 1)
    assert icc(s + 0.1 * rng.randn(400, 5)) > 0.95 and abs(icc(rng.randn(400, 5))) < 0.1
    assert icc(s + rng.randn(400, 5)) == pytest.approx(0.5, abs=0.06)
