"""Which rule should cut nearest-better chains?  (docs/scientific_decisions.md, S-07)

Pilot on real trust-region boxes: short L-BFGS-B and GA runs on ten BBOB
functions, 8 iterations frozen per run.  Every candidate basin share is compared
with the share of 1,000 uniform L-BFGS-B starts that reach the best basin.
Uses inner problems only; no outer regret enters the choice.

  python studies/cut_rule_pilot.py            about 5 minutes on 10 cores
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lira  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

FUNCS, N_FROZEN = (1, 3, 7, 8, 12, 15, 17, 20, 21, 23), 8
RULES = [("nbc", p) for p in (1.25, 1.5, 2.0, 3.0)] + [("knn", k) for k in (5, 10, 20, 40)] + [("nbc2", 2.0)]


OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "pilot_cut_rule")


def shares(Z, v):
    from lira.features import chain_ends, nearest_better
    D, order, n, d = cdist(Z, Z), np.argsort(-v, kind="stable"), len(v), Z.shape[1]
    nb, dist = nearest_better(D, order)
    out = {}
    for rule, par in RULES:
        if rule == "nbc2":                                   # Preuss (2012): phi rule plus the indegree rule
            b = ((-4.69e-4 * d**2 + 0.0263 * d + 3.66 / d - 0.457) * np.log10(n)
                 + 7.51e-4 * d**2 - 0.0421 * d - 2.26 / d + 1.83)
            dd = dist.copy()
            for i in range(n):
                inc = dist[nb == i]
                if len(inc) >= 3 and nb[i] >= 0 and dist[i] / np.median(inc) > b:
                    dd[i] = np.inf
            keep = dd <= par * np.nanmean(dist)
            end = np.arange(n)
            for i in order[1:]:
                if keep[i]:
                    end[i] = end[nb[i]]
        else:
            end = chain_ends(D, order, nb, dist, cut=rule, **({"phi": par} if rule == "nbc" else {"k": par}))
        out[f"{rule}_{par:g}"] = float(np.mean(end == order[0]))
        out[f"modes_{rule}_{par:g}"] = int(np.sum(np.isin(np.unique(end), order[:n // 4])))
    return out


def one(task):
    import json
    import time
    f, d, arm = task
    part = os.path.join(OUT, f"f{f}_d{d}_{arm}.json")
    if os.path.exists(part):
        return
    t0 = time.time()
    from lira.acquisition import Acquisition, Oracle
    from lira.bo import HARNESS_ARMS, run_bo
    from lira.frozen import freeze_from_run
    from lira.problems import make_problem
    from lira.solvers import climb, make_probe
    from lira.utils import box_coords
    run = run_bo(make_problem(f"bbob:f={f},i=1,d={d}"), HARNESS_ARMS[arm], 0, min(20 * d, 150))
    t_run = time.time() - t0
    rows, T = [], len(run["it_n"])
    for i in np.unique(np.linspace(0, T - 1, N_FROZEN).astype(int)):
        fp = freeze_from_run(run, int(i))
        acq, rng = Acquisition(fp.gp, "logei"), np.random.RandomState(i)
        o = Oracle(acq, fp.lo, fp.hi, 10**9)
        t1 = time.time()
        e = np.array([climb(o, rng.uniform(fp.lo, fp.hi))[1] for _ in range(1000)])
        row = {"f": f, "d": d, "arm": arm, "i": int(i), "rel_side": fp.rel_side, "cost": np.median(o.run_costs),
               "max_cost": max(o.run_costs), "t_run": t_run, "t_census": time.time() - t1,
               "census": float(np.mean(1 - np.exp(e - e.max()) < 0.01))}
        acc = [shares(box_coords(p.X, fp.lo, fp.hi), p.logei) for p in (make_probe(acq, fp.lo, fp.hi, 256, s) for s in range(3))]
        rows.append({**row, **pd.DataFrame(acc).mean().to_dict()})
    with open(part, "w") as fh:
        json.dump(rows, fh)
    print(f"f{f} d{d} {arm}: run {t_run:.0f}s, total {time.time() - t0:.0f}s, "
          f"longest climb {max(r['max_cost'] for r in rows)}", flush=True)


if __name__ == "__main__":
    import json
    os.makedirs(OUT, exist_ok=True)
    tasks = [(f, d, a) for d in (5, 10, 20) for f in FUNCS for a in ("lbfgsb", "ga")]
    with get_context("spawn").Pool(9) as pool:
        list(pool.imap_unordered(one, tasks))
    df = pd.DataFrame([r for t in sorted(os.listdir(OUT)) for r in json.load(open(os.path.join(OUT, t)))])
    from sklearn.isotonic import IsotonicRegression
    cols, rows = [c for c in df if c.startswith(("nbc_", "knn_", "nbc2_"))], []
    for c in cols:
        pred = np.empty(len(df))
        for f in df.f.unique():                              # calibrated on the other functions
            tr = df.f != f
            pred[~tr] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(df[c][tr], df.census[tr]).predict(df[c][~tr])
        rows.append({"rule": c, "rho": df[c].corr(df.census, "spearman"),
                     **{f"rho_d{d}": g[c].corr(g.census, "spearman") for d, g in df.groupby("d")},
                     "bias": (df[c] - df.census).mean(), "calibrated_mae": np.abs(pred - df.census).mean(),
                     "share_equal_1": (df[c] == 1).mean(), "mean_modes": df["modes_" + c].mean()})
    print(f"{len(df)} frozen problems; census by dimension:")
    print(df.groupby("d").agg(median=("census", "median"), q10=("census", lambda x: x.quantile(.1)),
                              below_half=("census", lambda x: (x < .5).mean()), cost=("cost", "median")).round(3))
    print("MAE of a constant:", round(float(np.abs(df.census - df.census.median()).mean()), 3))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
