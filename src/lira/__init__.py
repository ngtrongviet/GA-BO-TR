"""LIRA: Landscape-Informed Routing of Acquisition maximisation for TR-BO.

Package layout (see docs/architecture.md):
    lira.bo          benchmark problems, TuRBO state machine, TR-BO outer loop
    lira.surrogate   GP construction/reconstruction, EI / LogEI acquisitions
    lira.solvers     budgeted acquisition oracle + L-BFGS-B, GA, CMA-ES, Sobol solvers
    lira.landscape   Sobol probing, acquisition-landscape features, EI/LogEI diagnostics
    lira.datasets    frozen inner-optimisation problems (capture / save / load / replay)
    lira.selection   context + landscape features, selectors, routing, validation
    lira.experiments config-driven task runner with checkpointing and provenance
    lira.analysis    paired statistics, aggregation, plotting
    lira.legacy      verbatim module port of the GA-BO-TR Phase-3 notebooks
"""
__version__ = "0.1.0"
