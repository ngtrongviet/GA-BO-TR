"""Frozen inner problems: save a posterior and its box, then study it offline.

A frozen problem stores standardised data, fitted hyperparameters and the box.
Nothing is refitted on reload, so every solver faces bitwise the same problem.
"""
import json
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .acquisition import Acquisition, Oracle
from .features import (box_over_ls, context_features, ela_features, lira_features, order_disagreement,
                       rank_features)
from .gp import GP
from .solvers import PORTFOLIO, Probe, climb, make_probe, run_solver, start_order
from .utils import box_coords, derive_seed, in_box

ATLAS_SOLVERS = PORTFOLIO + ("memetic", "split", "de", "pso")
SUCCESS_GAP = 0.01                                           # success: gap below 1 %
STUDY_VERSION = 2                                            # 2: CMA-ES with BoundTransform and restarts (S-25, S-26)


@dataclass
class FrozenProblem:
    gp: GP
    lo: np.ndarray
    hi: np.ndarray
    length: float                                            # base side L_t
    meta: Dict = field(default_factory=dict)                 # id, unit, dim, instance, iteration, ...

    @property
    def id(self) -> str:
        return self.meta["id"]

    @property
    def rel_side(self) -> float:
        return box_over_ls(self.length, self.gp.ls)

    def save(self, path: str):
        g = self.gp
        np.savez_compressed(path, X=g.X, t=g.t, ls=g.ls, scalars=np.array([g.os, g.noise, g.mean, self.length]),
                            lo=self.lo, hi=self.hi, meta=np.array(json.dumps(self.meta)))

    @classmethod
    def load(cls, path: str) -> "FrozenProblem":
        with np.load(path) as z:
            os_, noise, mean, length = z["scalars"]
            gp = GP(z["X"], z["t"], z["ls"], float(os_), float(noise), float(mean))
            return cls(gp, z["lo"], z["hi"], float(length), json.loads(str(z["meta"])))


def freeze_from_run(run: Dict, i: int) -> FrozenProblem:
    """Rebuild iteration i of a stored BO run as a frozen problem."""
    from .gp import standardise
    m, a, n = run["meta"], int(run["it_start"][i]), int(run["it_n"][i])
    X, y = run["Z"][a:n], run["y"][a:n]
    gp = GP(X, standardise(y), run["it_ls"][i], 1.0, float(run["it_noise"][i]), float(run["it_mean"][i]))
    meta = {"id": f"{m['run_id']}__t{i:04d}", "problem_key": m["problem"], "unit": m["unit"], "group": m["group"],
            "dim": m["dim"], "driver": m["arm"], "seed": m["seed"], "iteration": i,
            "iter_share": float(n / m["budget"])}
    return FrozenProblem(gp, run["it_lo"][i], run["it_hi"][i], float(run["it_length"][i]), meta)


def stratified_choice(rel_side: np.ndarray, units: np.ndarray, n: int, seed: int, n_strata: int = 6):
    """Choose n iterations evenly over log-spaced strata of box side / lengthscale.

    Inside a stratum the functions take turns, so no function dominates.
    Returns chosen indices and the stratum of every candidate.
    """
    rng = np.random.RandomState(seed)
    x = np.log(rel_side)
    edges = np.linspace(*np.quantile(x, [0.01, 0.99]), n_strata + 1)
    stratum = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_strata - 1)
    queues = []
    for s in range(n_strata):
        idx = rng.permutation(np.flatnonzero(stratum == s))
        turn = np.zeros(len(idx), int)
        seen: Dict = {}
        for j, i in enumerate(idx):
            turn[j] = seen.get(units[i], 0); seen[units[i]] = turn[j] + 1
        queues.append(list(idx[np.argsort(turn, kind="stable")]))
    chosen: List[int] = []
    while len(chosen) < n and any(queues):
        for q in queues:
            if q and len(chosen) < n:
                chosen.append(int(q.pop(0)))
    return np.array(chosen, int), stratum


# ── The study of one frozen problem ─────────────────────────────────────
def gap(logei: float, ref: float) -> float:
    """Inner gap 1 - EI(x)/EI_max in log space."""
    return float(-np.expm1(min(0.0, logei - ref)))


def study(fp: FrozenProblem, budget: int = 2000, n_probe: int = 256, n_seeds: int = 5, ref_factor: int = 10,
          n_census: int = 1000, probe_sizes=(64, 128, 256, 512), with_ela: bool = True) -> Dict:
    """Atlas, reference, 2x2 design, census and features.  Gaps are filled in at the end,
    because the reference is the best LogEI seen by any run."""
    lo, hi, d = fp.lo, fp.hi, len(fp.lo)
    acq, acq_ei = Acquisition(fp.gp, "logei"), Acquisition(fp.gp, "ei")
    marks = [budget // 4, budget // 2, budget]
    seen: List[float] = []                                   # every LogEI that may set the reference
    atlas, quarter, two, feats = [], [], [], []

    # 1. High-budget reference, one run per portfolio solver.
    s = derive_seed(fp.id, "reference")
    probe = make_probe(acq, lo, hi, n_probe, derive_seed(s, "probe"))
    ref_runs = {m: run_solver(m, acq, lo, hi, probe, ref_factor * budget, s).best()[1] for m in PORTFOLIO}
    seen += ref_runs.values()

    # 2. Census of uniform L-BFGS-B starts, each run to convergence.
    rng = np.random.RandomState(derive_seed(fp.id, "census"))
    o = Oracle(acq, lo, hi, 10**9)
    ends = np.array([climb(o, rng.uniform(lo, hi))[1] for _ in range(n_census)])
    costs = np.array(o.run_costs)
    seen.append(float(ends.max()))

    for r in range(n_seeds):
        seed = derive_seed(fp.id, "replicate", r)
        probe = make_probe(acq, lo, hi, n_probe, derive_seed(seed, "probe"))

        # 3. Atlas: every solver at C on LogEI, same probe.
        for m in ATLAS_SOLVERS:
            run = run_solver(m, acq, lo, hi, probe, budget, seed)
            a = run.anytime(marks)
            atlas.append({"seed": r, "solver": m, "logei_C4": a[0], "logei_C2": a[1], "logei": a[2],
                          "restarts": run.restarts, "max_step": run.max_step})
        # L-BFGS-B without probe reuse: the probe is paid for, then ignored.
        cold = Probe(probe.X[:n_probe], probe.ei[:n_probe], probe.logei[:n_probe], n_probe)
        crng = np.random.RandomState(derive_seed(seed, "cold"))
        cold.X = crng.uniform(lo, hi, cold.X.shape)
        cold.ei, cold.logei = acq.both(cold.X)
        for m in PORTFOLIO:
            run = run_solver(m, acq, lo, hi, cold, budget - n_probe, seed)
            atlas.append({"seed": r, "solver": f"{m}_cold", "logei_C4": np.nan, "logei_C2": np.nan,
                          "logei": run.best()[1]})
        # 4. Each solver at C/K from the shared probe (Proposition 4).
        share = n_probe + (budget - n_probe) // len(PORTFOLIO)
        for m in PORTFOLIO:
            quarter.append({"seed": r, "solver": m, "logei": run_solver(m, acq, lo, hi, probe, share, seed).best()[1]})

        # 5. 2x2 design.  Both L-BFGS-B arms start from the same rank-chosen points.
        pts = {}
        for a_name, a in (("ei", acq_ei), ("logei", acq)):
            for m, kw in (("lbfgsb", {"rule": "rank"}), ("ga", {})):
                x, _ = run_solver(m, a, lo, hi, probe, budget, seed, **kw).best()
                pts[m, a_name] = x
                two.append({"seed": r, "solver": m, "acq": a_name, "logei": float(acq.value(x[None])[0])})
        n = probe.n_sobol
        two.append({"seed": r, "solver": "check", "acq": "both", "logei": np.nan,
                    "ga_identical": bool(np.array_equal(pts["ga", "ei"], pts["ga", "logei"])),
                    "tie_share": float(np.mean(probe.ei[:n] == 0)),
                    **order_disagreement(probe.ei[:n], probe.logei[:n])})

        # 6. Features at every probe size (nested seeds, one probe per replicate).
        inside = int(in_box(fp.gp.X, lo, hi).sum())
        for size in sorted(set(probe_sizes) | {n_probe}):
            p = probe if size == n_probe else make_probe(acq, lo, hi, size, derive_seed(seed, "probe", size))
            f = lira_features(acq, p, lo, hi, seed=r)
            f["basin_share_knn"] = rank_features(box_coords(p.X, lo, hi), p.logei, r, cut="knn")["basin_share"]
            f.update(context_features(lo, hi, fp.gp.ls, fp.length, inside, d, fp.meta.get("iter_share", np.nan)))
            if with_ela and size == n_probe:
                f.update(ela_features(box_coords(p.X[:size], lo, hi), p.logei[:size], seed=r))
            feats.append({"seed": r, "n_probe": size, **f})

    seen += [a["logei"] for a in atlas] + [t["logei"] for t in two if np.isfinite(t["logei"])]
    ref = float(np.max(seen))
    for rows, keys in ((atlas, ("logei_C4", "logei_C2", "logei")), (quarter, ("logei",)), (two, ("logei",))):
        for row in rows:
            for k in keys:
                row[k.replace("logei", "gap")] = gap(row[k], ref) if np.isfinite(row[k]) else np.nan
    ok = np.array([gap(e, ref) < SUCCESS_GAP for e in ends])
    v_census = float(ok.mean())

    # 7. Miss rates of k starts: uniform (Proposition 3) against Boltzmann and rank choice.
    probe = make_probe(acq, lo, hi, n_probe, derive_seed(fp.id, "replicate", 0, "start-rule"))
    miss = {}
    hit = np.array([gap(climb(o, x)[1], ref) < SUCCESS_GAP for x in probe.X[:n_probe]])
    for k in (1, 2, 5, 10):
        miss[f"miss_pred_{k}"] = (1 - v_census) ** k
        miss[f"miss_uniform_{k}"] = float(np.mean([not ok[rng.randint(n_census, size=k)].any() for _ in range(500)]))
        miss[f"miss_boltz_{k}"] = float(np.mean(
            [not hit[start_order(probe.logei[:n_probe], rng, k, "boltzmann")[:k]].any() for _ in range(500)]))
        miss[f"miss_rank_{k}"] = float(not hit[start_order(probe.logei[:n_probe], rng, k, "rank")[:k]].any())
    n_modes = len(np.unique(np.round(ends, 4)))
    return {"meta": {**fp.meta, "study_version": STUDY_VERSION, "rel_side": fp.rel_side, "n_data": len(fp.gp.X),
                     "n_in_box": int(in_box(fp.gp.X, lo, hi).sum()), "budget": budget, "n_probe": n_probe,
                     "ref_logei": ref, "ref_runs": ref_runs, "v_census": v_census, "n_end_values": n_modes,
                     "lbfgsb_cost": float(np.median(costs)), **miss},
            "atlas": atlas, "quarter": quarter, "two_by_two": two, "features": feats}
