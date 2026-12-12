"""LIRA router: the closed-loop inner policy.

At each TR-BO iteration the outer loop has already evaluated the shared seed
points and the Sobol probe (charged to the inner budget).  The router turns the
probe into landscape features (:func:`lira.landscape.features.compute_features`,
identical code to the offline dataset), appends the context features, asks the
trained selector, and returns the chosen solver.  The chosen solver reuses the
probe evaluations, so routing costs no extra acquisition evaluations; feature
computation and prediction time are logged.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from lira.bo.turbo import Decision, InnerContext
from lira.selection.selector import SelectorArtifact


@dataclass
class RouterPolicy:
    artifact: SelectorArtifact
    solver_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    name: str = "lira"
    needs_features: bool = True

    def choose(self, ctx: InnerContext) -> Decision:
        t0 = time.perf_counter()
        x = {**(ctx.landscape or {}), **ctx.context}
        missing = [n for n in self.artifact.feature_names if n not in x]
        solver, info = self.artifact.selector.predict_one(x)
        info.update(route_time_s=time.perf_counter() - t0, n_missing_features=len(missing))
        return Decision(solver, dict(self.solver_params.get(solver, {})), info)
