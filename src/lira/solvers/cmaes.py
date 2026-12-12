"""CMA-ES acquisition solver (pycma 3.2.2, ask/tell with explicit budget control).

Protocol (docs D-06):
* Search space: TR-normalised coordinates z in [0,1]^d, x = lower + z * width.
* Initial mean: best point in the oracle history (shared seed/probe points),
  else the first provided initial point, else the TR centre.
* sigma0 = 0.2 (in TR-normalised units; legacy CMAESBaseline used 0.2 of the box).
* Default population size 4 + floor(3 ln d) (pycma default); IPOP restarts with
  population doubling (``incpopsize``) until the budget is spent.  Restart
  means are uniform in the TR.
* Bound handling: pycma ``BoundTransform`` (all evaluated points are feasible);
  a defensive clip is applied and counted in diagnostics.
* pycma's *default* termination criteria are kept on purpose.  Several of them
  (``tolfun``, ``tolfunhist``, ``tolflatfitness``) look at raw f-values, not
  ranks, so CMA-ES is *not* exactly invariant to monotone transforms of the
  acquisition.  This is one of the mechanisms studied in the EI/LogEI
  experiment; every termination reason is recorded per restart.
* Ties: pycma ranks by ``np.argsort`` of f-values; exact ties (EI underflow to 0)
  are therefore broken by sample order.
"""
from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np

from lira.solvers.base import AcquisitionOracle, AcquisitionSolver, register


@register
class CMAESSolver(AcquisitionSolver):
    name = "cmaes"

    def _run(self, oracle: AcquisitionOracle, initial_points, rng, seed, conv, diag) -> str:
        import cma

        p = self.params
        d = oracle.dim
        lo, hi = oracle.lower, oracle.upper
        span = np.maximum(hi - lo, 1e-300)
        sigma0 = float(p.get("sigma0", 0.2))
        popsize0 = int(p.get("popsize") or (4 + int(3 * math.log(d))))
        incpopsize = float(p.get("incpopsize", 2.0))
        max_restarts = p.get("max_restarts")
        extra_opts: dict[str, Any] = dict(p.get("cma_options", {}))

        Xh, vh, _ = oracle.history()
        if len(vh):
            x0 = Xh[int(np.argmax(np.where(np.isfinite(vh), vh, -np.inf)))]
        elif initial_points is not None and len(initial_points):
            x0 = np.asarray(initial_points, dtype=float)[0]
        else:
            x0 = 0.5 * (lo + hi)
        z0 = np.clip((x0 - lo) / span, 1e-9, 1 - 1e-9)

        restarts: list[dict[str, Any]] = []
        conv["restarts"] = restarts
        n_clipped = 0
        popsize = popsize0
        r = 0
        while oracle.affordable() > 0:
            if max_restarts is not None and r > int(max_restarts):
                return "converged"
            opts = {"bounds": [[0.0] * d, [1.0] * d], "popsize": popsize, "verbose": -9, "verb_disp": 0,
                    "verb_log": 0, "seed": int(rng.integers(1, 2**31 - 1)), **extra_opts}
            start = z0 if r == 0 else rng.random(d)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                es = cma.CMAEvolutionStrategy(start.tolist(), sigma0, opts)
            n_before = oracle.counter.n_value
            it = 0
            stop: dict[str, Any] = {}
            while True:
                stop = dict(es.stop())
                if stop:
                    break
                k = oracle.affordable()
                if k <= 0:
                    stop = {"budget": True}
                    break
                Z = np.asarray(es.ask(), dtype=float)
                Zc = np.clip(Z, 0.0, 1.0)
                n_clipped += int(np.any(Zc != Z, axis=1).sum())
                if k < len(Zc):  # cannot afford a full generation: evaluate what we can, stop
                    oracle.evaluate(lo + Zc[:k] * span)
                    stop = {"budget": True, "partial_generation": k}
                    break
                vals = oracle.evaluate(lo + Zc * span)
                f = np.where(np.isfinite(vals), -vals, np.inf)  # cma minimises
                es.tell(Z.tolist(), f.tolist())
                it += 1
            restarts.append({"restart": r, "popsize": popsize, "iterations": it,
                             "n_evals": oracle.counter.n_value - n_before,
                             "stop": {k_: (v if isinstance(v, (int, float, bool, str)) else str(v)) for k_, v in stop.items()},
                             "final_sigma": float(es.sigma)})
            if "budget" in stop:
                break
            r += 1
            popsize = int(round(popsize * incpopsize))
        diag.update(n_clipped=n_clipped, popsize0=popsize0, sigma0=sigma0, n_restarts=len(restarts))
        return "budget_exhausted"
