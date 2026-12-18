"""Pilot, room table and gate rules on hand-made tables."""
import numpy as np
import pandas as pd
import pytest

from lira import analysis
from lira.solvers import PORTFOLIO


def atlas(room: dict, base: float = 1e-9, n_problems: int = 3, n_seeds: int = 2, dim: int = 10):
    """Gaps per cell: L-BFGS-B at `base` plus the function's room, the best other solver at `base`."""
    rows = []
    for u, r in room.items():
        for p in range(n_problems):
            for s in range(n_seeds):
                for m in PORTFOLIO:
                    g = base + r if m == "lbfgsb" else (base if m == "ga" else 0.5)
                    rows.append({"unit": u, "problem": f"{u}-p{p}", "seed": s, "solver": m, "gap": g, "dim": dim,
                                 "group": "multimodal"})
    return pd.DataFrame(rows)


def test_rounding_is_not_room():
    """B3b: VBS@C 'wins' by 1e-9 everywhere, as with real boxes where L-BFGS-B already solves the problem."""
    s = analysis.pilot_effects(atlas({f"f{i:02d}": 1e-9 for i in range(12)}), [10])
    assert (s == 0.5).all()
    from lira.stats import power_by_resampling
    assert power_by_resampling(s.to_numpy(), n_units=24, alpha=analysis.G1_ALPHA) == 0


def test_a_shared_stuck_mode_is_not_room():
    """All solvers 0.05 above the reference: a floor on gaps would see a win, a room threshold does not."""
    a = atlas({f"f{i:02d}": 0.0 for i in range(6)}, base=0.05)
    a.loc[a.solver == "ga", "gap"] = 0.05 - 1e-9
    assert (analysis.pilot_effects(a, [10]) == 0.5).all()


def test_room_on_most_functions_gives_a_go():
    room = {f"f{i:02d}": (0.1 if i < 17 else 0.0) for i in range(24)}
    s = analysis.pilot_effects(atlas(room), [10])
    assert (s[s.index < "f17"] == 1.0).all() and (s[s.index >= "f17"] == 0.5).all()
    from lira.stats import power_by_resampling
    assert power_by_resampling(s.to_numpy(), n_units=24, alpha=analysis.G1_ALPHA) > analysis.GO_LEVEL
    with pytest.raises(ValueError):
        analysis.pilot_effects(atlas(room), [20])                      # no problems at that dimension


def test_functions_needed_is_the_exact_wilcoxon_bound():
    assert analysis.functions_needed(24) == 7                         # 2 / 2^7 = 0.0156 < 0.05 / 3 < 2 / 2^6
    assert analysis.functions_needed(6) is None                       # smoke: 2 / 2^6 = 0.031, never enough


def test_room_table():
    a = atlas({"f01": 0.2, "f02": 0.0})
    meta = pd.DataFrame({"id": sorted(a.problem.unique()), "dim": 10, "stratum": [0, 0, 0, 1, 1, 1], "rel_side": 0.1})
    t = analysis.room_table(a, meta).set_index("stratum")
    assert t.room[0] == pytest.approx(0.2) and t.share_with_room[0] == 1 and t.share_lbfgsb_fails[0] == 1
    assert t.room[1] == 0 and t.share_with_room[1] == 0 and t.problems[1] == 3


def test_late_pilot_leaves_g1_undecided():
    with pytest.raises(ValueError, match="before the stake"):
        analysis.gate_g1(pd.DataFrame(), pd.DataFrame(), {"stake_runs_present": 4})
