import numpy as np
import pandas as pd

from lira.analysis import studies


def _runs(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(6):
        for rep in range(3):
            for s in studies.SOLVERS:
                loss = 0.0 if s == ("lbfgsb" if p < 3 else "cmaes") else rng.uniform(0.1, 0.5)
                rows.append({"problem_id": f"p{p}", "function_group": f"f{p % 3}", "dim": 5, "acquisition": "logei",
                             "rep": rep, "solver_key": s, "budget": 2000, "probe_size": 256, "rel_ei_loss": loss})
    return pd.DataFrame(rows)


def test_instance_table_and_vbs():
    inst = studies.instance_table(_runs())
    assert len(inst) == 18 and (inst["vbs_loss"] == 0).all()
    assert set(inst["winner"]) == {"lbfgsb", "cmaes"}
    t = studies.g2_sbs_vbs(inst)
    assert t.loc[0, "mean_vbs"] == 0 and t.loc[0, "sbs_minus_vbs"] > 0


def test_ties_are_labelled():
    r = _runs()
    r.loc[(r["problem_id"] == "p0") & (r["solver_key"] == "ga"), "rel_ei_loss"] = 0.0
    inst = studies.instance_table(r)
    assert inst.loc[inst["problem_id"] == "p0", "winner"].str.startswith("tie:").all()


def test_winner_stability_perfect():
    st = studies.g2_winner_stability(studies.instance_table(_runs()))
    assert st.loc[0, "pairwise_agreement"] == 1.0 and st.loc[0, "frac_problems_all_reps_same"] == 1.0
    assert st.loc[0, "chance_agreement"] == 0.5


def test_icc_extremes():
    g = np.repeat(np.arange(20), 3)
    perfect = pd.DataFrame({"g": g, "v": g.astype(float)})
    assert studies.icc1(perfect, "g", "v") > 0.99
    noise = pd.DataFrame({"g": g, "v": np.random.default_rng(0).normal(size=len(g))})
    assert studies.icc1(noise, "g", "v") < 0.3
