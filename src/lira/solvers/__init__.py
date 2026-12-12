"""Acquisition solvers.  Importing this package registers all solvers."""
from lira.solvers import cmaes, genetic, hybrid, lbfgsb, sobol  # noqa: F401,E402
from lira.solvers.base import (  # noqa: F401
    SOLVER_REGISTRY,
    AcquisitionOracle,
    AcquisitionSolver,
    BudgetExhausted,
    SolverResult,
    make_solver,
)

BASE_SOLVERS = ("lbfgsb", "ga", "cmaes", "sobol")
