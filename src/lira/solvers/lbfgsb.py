"""Multi-start L-BFGS-B on the acquisition (gradient-based, box-constrained).

Protocol (docs D-05):
1. Candidate starts.  If the oracle history (shared seed/probe evaluations)
   holds at least ``raw_samples`` points they are reused; otherwise
   ``raw_samples`` scrambled-Sobol points are evaluated (value only), mirroring
   BoTorch's ``optimize_acqf(raw_samples=...)`` heuristic.
   ``raw_samples`` defaults to ``raw_frac * budget`` (0.25).
2. Start selection: ``topk`` (default; greedy, de-duplicated by
   ``min_start_dist`` in TR-normalised units) or ``boltzmann`` (BoTorch-style
   ``initialize_q_batch``: sampling with weights exp(eta * z-score)).
3. Each start runs an *independent* SciPy L-BFGS-B (``maxiter``=200, SciPy
   default ``ftol``/``gtol`` = BoTorch defaults) on -acq with exact autograd
   gradients.  Every SciPy function call is one value+gradient evaluation.
4. Restarts continue (next best candidates, then uniform random points) until
   the budget is exhausted or ``max_restarts`` is reached.

Difference from BoTorch (documented): ``gen_candidates_scipy`` optimises all
restarts *jointly* as one (r*d)-dimensional problem with a shared stopping rule;
here each restart has its own L-BFGS-B state and termination, so per-restart
diagnostics are well defined and the evaluation count is exact.
Optimisation runs in TR-normalised coordinates z in [0,1]^d so that SciPy's
tolerances do not depend on the (possibly tiny) trust-region width.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize

from lira.solvers.base import AcquisitionOracle, AcquisitionSolver, BudgetExhausted, register
from lira.solvers.sobol import sobol_points


def boltzmann_select(values: np.ndarray, n: int, rng: np.random.Generator, eta: float = 2.0) -> np.ndarray:
    """Indices chosen like BoTorch ``initialize_q_batch`` (max always included)."""
    v = np.where(np.isfinite(values), values, -np.inf)
    finite = np.isfinite(v)
    if finite.sum() == 0:
        return rng.choice(len(v), size=min(n, len(v)), replace=False)
    std = v[finite].std()
    if std == 0:
        return rng.choice(len(v), size=min(n, len(v)), replace=False)
    z = np.where(finite, (v - v[finite].mean()) / std, -np.inf)
    w = np.exp(eta * (z - z[finite].max()))
    w = w / w.sum()
    k = min(n, int((w > 0).sum()))
    idx = rng.choice(len(v), size=k, replace=False, p=w)
    best = int(np.argmax(v))
    if best not in idx:
        idx[0] = best
    return idx


@register
class LBFGSBSolver(AcquisitionSolver):
    name = "lbfgsb"

    def _run(self, oracle: AcquisitionOracle, initial_points, rng, seed, conv, diag) -> str:
        p = self.params
        budget_total = oracle.remaining
        raw_samples = int(p.get("raw_samples", max(16, int(p.get("raw_frac", 0.25) * budget_total))))
        n_starts_pool = int(p.get("num_restarts", 10))
        max_restarts = p.get("max_restarts")            # None -> until budget is spent
        maxiter = int(p.get("maxiter", 200))
        ftol = float(p.get("ftol", 2.220446049250313e-09))  # SciPy default
        gtol = float(p.get("gtol", 1e-5))                  # SciPy default
        selection = p.get("start_selection", "topk")
        min_dist = float(p.get("min_start_dist", 1e-3))
        lo, hi = oracle.lower, oracle.upper
        span = np.maximum(hi - lo, 1e-300)

        X_hist, v_hist, _ = oracle.history()
        if initial_points is not None and len(initial_points):
            k = min(len(initial_points), oracle.affordable())
            oracle.evaluate(np.asarray(initial_points)[:k])
        if len(v_hist) < raw_samples:
            n_raw = min(raw_samples - len(v_hist), oracle.affordable())
            Xr = sobol_points(n_raw, lo, hi, int(rng.integers(2**31 - 1)))
            for s in range(0, n_raw, 1024):
                oracle.evaluate(Xr[s : s + 1024])
        X_pool, v_pool, _ = oracle.history()
        if selection == "boltzmann":
            order = list(boltzmann_select(v_pool, n_starts_pool, rng, float(p.get("eta", 2.0))))
            starts = X_pool[order]
        else:
            starts, _ = oracle.top_k(n_starts_pool, min_dist=min_dist)
        starts = list(np.asarray(starts))
        diag.update(raw_samples=raw_samples, n_pool=len(v_pool), start_selection=selection)
        restarts: list[dict[str, Any]] = []
        conv["restarts"] = restarts

        def fun(z: np.ndarray) -> tuple[float, np.ndarray]:
            x = lo + np.clip(z, 0.0, 1.0) * span
            v, g = oracle.evaluate_with_grad(x[None, :])
            val = float(v[0])
            if not np.isfinite(val):
                # signal a bad point to the line search instead of crashing it
                return 1e300, np.zeros_like(z)
            return -val, -(g[0] * span)

        r = 0
        while oracle.affordable(with_grad=True) > 0:
            if max_restarts is not None and r >= int(max_restarts):
                return "converged"
            if starts:
                x0 = starts.pop(0)
            else:
                x0 = lo + rng.random(oracle.dim) * span
            z0 = np.clip((x0 - lo) / span, 0.0, 1.0)
            n_before = oracle.counter.n_grad
            rec: dict[str, Any] = {"restart": r}
            try:
                res = minimize(fun, z0, jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)] * oracle.dim,
                               options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol,
                                        "maxfun": max(1, oracle.affordable(with_grad=True))})
                rec.update(status=int(res.status), message=str(res.message), nit=int(res.nit),
                           f_final=float(-res.fun) if np.isfinite(res.fun) else None,
                           projected_grad_norm=float(np.max(np.abs(res.jac))) if res.jac is not None else None)
            except BudgetExhausted:
                rec.update(status=-1, message="budget exhausted")
                restarts.append({**rec, "n_evals": oracle.counter.n_grad - n_before})
                raise
            rec["n_evals"] = oracle.counter.n_grad - n_before
            rec["start_value_rank"] = r
            restarts.append(rec)
            r += 1
        return "budget_exhausted"
