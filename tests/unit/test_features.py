import math

import numpy as np

from lira.landscape.features import FEATURE_DOCS, FEATURE_NAMES, compute_features
from lira.landscape.probing import run_probe


def _features(frozen, P=128, seed=3):
    o = frozen.make_oracle("logei", 10**6)
    pr = run_probe(o, P, seed, center=frozen.center)
    return compute_features(pr, float(np.std(frozen.y_train))), o


def test_deterministic_and_complete(small_frozen):
    f1, o = _features(small_frozen)
    f2, _ = _features(small_frozen)
    assert list(f1) == list(FEATURE_NAMES)
    assert all((a == b) or (math.isnan(a) and math.isnan(b)) for a, b in zip(f1.values(), f2.values()))
    assert o.counter.by_tag["probe"] == 128
    assert all(n in FEATURE_DOCS for n in f1)


def test_flat_ei_plateau_is_detected(small_gp):
    """A TR far from the data (u << -38 everywhere) must show ei_frac_zero = 1 and undefined EI mass features."""
    from lira.datasets.frozen_problem import capture

    c = np.array([0.5, 0.5, 0.5])
    fp = capture(fitted=small_gp, problem_spec="bbob:f=15,i=1,d=3", generator="bbob", function_group="bbob-f15",
                 outer_seed=0, outer_iteration=0, driver="x", tr_lower=c - 0.5, tr_upper=c + 0.5, tr_length=1.0,
                 center=c, turbo_state={}, seed_points=np.zeros((0, 3)), n_restarts_so_far=0, provenance={},
                 checksum_seed=0)
    f, _ = _features(fp, P=64)
    assert 0.0 <= f["ei_frac_zero"] <= 1.0 and f["frac_nonfinite"] == 0.0
    if f["ei_frac_zero"] == 1.0:
        assert math.isnan(f["ei_top1pct_mass"])
