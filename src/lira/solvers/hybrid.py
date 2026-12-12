"""Budget-split hybrid solvers.

``split`` runs component solvers *sequentially on the same oracle*, giving
component i a sub-budget of ``fractions[i]`` of the budget remaining when the
hybrid starts.  Later components see (and may warm-start from) all earlier
evaluations; the incumbent is the best point ever evaluated.  Examples:

* ``{"name": "split", "components": [["sobol", 0.5, {}], ["lbfgsb", 0.5, {}]]}``
  -- explore-then-refine;
* ``portfolio`` -- equal split over the four base solvers (a strong, selector-free
  competitor that every routing method must beat).
"""
from __future__ import annotations

from typing import Any

from lira.solvers.base import AcquisitionOracle, AcquisitionSolver, make_solver, register

DEFAULT_PORTFOLIO = [["sobol", 0.25, {}], ["ga", 0.25, {}], ["cmaes", 0.25, {}], ["lbfgsb", 0.25, {}]]


@register
class BudgetSplitSolver(AcquisitionSolver):
    name = "split"

    def _components(self) -> list[list[Any]]:
        comps = self.params.get("components")
        if not comps:
            raise ValueError("split solver needs 'components'")
        return comps

    def _run(self, oracle: AcquisitionOracle, initial_points, rng, seed, conv, diag) -> str:
        comps = self._components()
        total = oracle.remaining
        fr_sum = sum(float(c[1]) for c in comps)
        parts: list[dict[str, Any]] = []
        conv["components"] = parts
        for i, (name, frac, params) in enumerate(comps):
            amount = total * float(frac) / fr_sum if i < len(comps) - 1 else oracle.remaining
            sub_seed = None if seed is None else int(seed) * 7919 + i
            with oracle.sub_budget(amount):
                res = make_solver(name, **(params or {})).optimize(oracle, initial_points if i == 0 else None, sub_seed)
            parts.append({"solver": name, "sub_budget": amount, "n_acq_evals": res.n_acq_evals,
                          "status": res.status, "value_after": res.value_best, "error": res.error})
        return "budget_exhausted"


@register
class PortfolioSolver(BudgetSplitSolver):
    name = "portfolio"

    def _components(self) -> list[list[Any]]:
        return self.params.get("components") or DEFAULT_PORTFOLIO
