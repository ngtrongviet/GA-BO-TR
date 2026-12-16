"""Outer baselines that do not share the harness.

turbo1, vanilla_bo   BO-Arena 1.0.0 agents, unmodified (third_party/bo_arena)
iso_bo               the same agent machinery with one shared lengthscale and LogEI (Tang et al., 2026)
qlogei_*             the legacy prototype's Standard-BO arm with decoupled or coupled L-BFGS-B (gate G0)
gabotr               the legacy prototype (cosine gamma), executed from its notebooks at commit 218b3f8
hebo                 HEBO 0.3.6 with its torch GP
cmaes_f, random      CMA-ES and random search on f itself
AdaScale-TuRBO is a harness arm (bo.py, adascale_lbfgsb).

All start from the shared initial design, except HEBO (own Sobol design),
the legacy prototype (own LHS, drawn with the same rule) and random search.
"""
import ast
import contextlib
import io
import json
import math
import os
import sys
import time
from typing import Dict

import numpy as np

from .bo import initial_design, n_init, run_meta
from .problems import THIRD_PARTY, Problem
from .utils import derive_seed

# The legacy prototype's notebooks were removed from the working tree; they are read from git.
LEGACY_COMMIT, LEGACY_PATH = "218b3f8", "GA-BO-TR"
REPO = os.path.dirname(THIRD_PARTY)


def legacy_notebook(name: str) -> Dict:
    import subprocess
    out = subprocess.run(["git", "show", f"{LEGACY_COMMIT}:{LEGACY_PATH}/{name}"], cwd=REPO, capture_output=True,
                         text=True, encoding="utf-8")
    if out.returncode:
        raise FileNotFoundError(f"Legacy notebook {name} not found at commit {LEGACY_COMMIT}: {out.stderr.strip()}")
    return json.loads(out.stdout)


# ── BO-Arena agents ─────────────────────────────────────────────────────
def _arena():
    if THIRD_PARTY not in sys.path:
        sys.path.insert(0, THIRD_PARTY)
    from bo_arena.agents.turbo import TuRBO
    from bo_arena.agents.vanilla_bo import VanillaBO
    from bo_arena.utils.dataset import Dataset
    return TuRBO, VanillaBO, Dataset


def _iso_agent():
    """Iso-BO: one shared lengthscale with the ambient-dimension prior; LogEI; RAASP starts."""
    from botorch.acquisition import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.optim import optimize_acqf
    from gpytorch.constraints import GreaterThan
    from gpytorch.kernels import RBFKernel
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from gpytorch.priors import LogNormalPrior
    _, VanillaBO, _ = _arena()

    class IsoBO(VanillaBO):
        def _fit_model(self):
            prior = LogNormalPrior(math.sqrt(2) + 0.5 * math.log(self.input_dim), math.sqrt(3))
            kernel = RBFKernel(lengthscale_prior=prior, lengthscale_constraint=GreaterThan(
                2.5e-2, transform=None, initial_value=prior.mode))
            self.model = SingleTaskGP(self.train_X, self.train_y, covar_module=kernel)
            fit_gpytorch_mll(ExactMarginalLogLikelihood(self.model.likelihood, self.model))

        def ask(self, n, seed):
            acq = LogExpectedImprovement(self.model, best_f=self.train_y.max())
            x, _ = optimize_acqf(acq, bounds=self.bounds, q=n, **self.opt_kwargs)
            return x.detach().cpu().numpy()

    return IsoBO


def run_arena(problem: Problem, name: str, seed: int, budget: int) -> Dict:
    import warnings
    import torch
    TuRBO, VanillaBO, Dataset = _arena()
    cls = {"turbo1": TuRBO, "vanilla_bo": VanillaBO, "iso_bo": None}[name] or _iso_agent()
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        agent = cls(input_dim=problem.dim)
        Z = initial_design(problem, seed)[:budget]
        y = np.array([problem(z) for z in Z])
        torch.manual_seed(derive_seed(problem.key, seed, name))
        agent.tell_initial_data(Dataset(X=Z, objectives=-y[:, None]), seed=derive_seed(problem.key, seed, "init"))
        while len(y) < budget:
            s = derive_seed(problem.key, seed, name, len(y))
            x = np.clip(agent.ask(1, seed=s), 0, 1)
            y_next = np.array([problem(x[0])])
            Z, y = np.vstack([Z, x]), np.append(y, y_next)
            agent.tell(Dataset(X=x, objectives=-y_next[:, None]), seed=s)
    return {"Z": Z, "y": y, "meta": run_meta(problem, name, seed, budget, time.time() - t0)}


# ── Legacy prototype ────────────────────────────────────────────────────
_LEGACY = None


def legacy_namespace() -> Dict:
    """Imports, classes, functions and constants of the legacy notebooks.

    Only definitions are executed, so nothing is installed, trained or written,
    and the notebooks stay the single source of the prototype.
    """
    global _LEGACY
    if _LEGACY is None:
        ns: Dict = {"__name__": "ga_bo_tr_legacy"}
        constants = {"DTYPE", "GAMMA_POLICIES", "_GP_FIT_FAIL_COUNT", "_PFLACCO_OK"}
        ns["_GP_FIT_FAIL_COUNT"] = 0
        for part in ("GA_BO_TR_Part1.ipynb", "GA_BO_TR_Part2.ipynb"):
            cells = legacy_notebook(part)["cells"]
            for cell in cells:
                src = "".join(cell["source"])
                if cell["cell_type"] != "code" or src.lstrip().startswith(("%", "#")) and "%run" in src:
                    continue
                keep = []
                for node in ast.parse(src).body:
                    targets = [getattr(t, "id", "") for t in getattr(node, "targets", [])] or [
                        getattr(getattr(node, "target", None), "id", "")]
                    if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
                        keep.append(node)
                    elif isinstance(node, (ast.Assign, ast.AnnAssign)) and set(targets) & constants:
                        keep.append(node)
                exec(compile(ast.Module(body=keep, type_ignores=[]), part, "exec"), ns)
                if "torch" in ns and "DEVICE" not in ns:
                    ns["DEVICE"] = ns["torch"].device("cpu")
        _LEGACY = ns
    return _LEGACY


@contextlib.contextmanager
def _double_default():
    """The notebooks set float64 as torch's global default; scope that to the legacy run."""
    import torch
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.double)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def run_gabotr(problem: Problem, seed: int, budget: int) -> Dict:
    import warnings
    ns = legacy_namespace()
    t0 = time.time()
    ni = n_init(problem.dim)
    with _double_default(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fails = ns["_GP_FIT_FAIL_COUNT"]
        # the cosine-gamma arm: the control of the published tables
        algo = ns["GA_BO_TR"](bounds=np.tile([0.0, 1.0], (problem.dim, 1)), n_init=ni, n_iter=budget - ni, seed=seed,
                              acq_type="da_ei", optimizer_type="ga", gamma_controller=None, gamma_init=1.0,
                              gamma_final=0.05, gamma_decay="cosine", use_trust_region=True)
        res = algo.run(problem, func_name=problem.key)
        fails = ns["_GP_FIT_FAIL_COUNT"] - fails
    # The prototype can overshoot by one restart design; the extra points are cut.
    return {"Z": np.asarray(res.x_history)[:budget], "y": np.asarray(res.y_history)[:budget],
            "meta": run_meta(problem, "gabotr", seed, budget, time.time() - t0, gp_fit_failures=fails)}


def run_qlogei(problem: Problem, seed: int, budget: int, decoupled: bool) -> Dict:
    """Gate G0: the legacy prototype's Standard-BO (qLogEI), once per L-BFGS-B implementation.

    The prototype's runs used coupled updates without saying so: BoTorch 0.17.2 falls
    back to them, with a debug message only, unless SciPy is 1.13 to 1.17.  Here the
    implementation is forced, and forcing the decoupled one fails if it is unavailable.
    """
    import functools
    import warnings
    from unittest import mock
    import botorch.optim
    from botorch.generation.gen import gen_candidates_scipy
    ns = legacy_namespace()
    gen = functools.partial(gen_candidates_scipy, use_parallel_mode=decoupled)
    patched = functools.partial(botorch.optim.optimize_acqf, gen_candidates=gen)
    t0, ni = time.time(), n_init(problem.dim)
    with _double_default(), warnings.catch_warnings(), mock.patch.object(botorch.optim, "optimize_acqf", patched):
        warnings.simplefilter("ignore")
        algo = ns["StandardBO"](bounds=np.tile([0.0, 1.0], (problem.dim, 1)), n_init=ni, n_iter=budget - ni, seed=seed)
        res = algo.run(problem, func_name=problem.key)
    name = "qlogei_decoupled" if decoupled else "qlogei_coupled"
    return {"Z": np.asarray(res.x_history), "y": np.asarray(res.y_history),
            "meta": run_meta(problem, name, seed, budget, time.time() - t0)}


# ── HEBO, CMA-ES, random ────────────────────────────────────────────────
def run_hebo(problem: Problem, seed: int, budget: int) -> Dict:
    """No silent fallback: a failed suggestion is an error, not a random point."""
    import warnings
    import pandas as pd
    import torch
    from hebo.design_space.design_space import DesignSpace
    from hebo.optimizers.hebo import HEBO
    t0, d = time.time(), problem.dim
    s = derive_seed(problem.key, seed, "hebo")
    np.random.seed(s); torch.manual_seed(s)
    space = DesignSpace().parse([{"name": f"x{i}", "type": "num", "lb": 0.0, "ub": 1.0} for i in range(d)])
    Z, y = np.empty((0, d)), np.empty(0)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        opt = HEBO(space, model_name="gp", rand_sample=n_init(d), scramble_seed=s)
        while len(y) < budget:
            rec = opt.suggest(n_suggestions=1)
            x = rec[[f"x{i}" for i in range(d)]].iloc[0].to_numpy(float)
            v = problem(x)
            opt.observe(rec, np.array([[v]]))
            Z, y = np.vstack([Z, x]), np.append(y, v)
    return {"Z": Z, "y": y, "meta": run_meta(problem, "hebo", seed, budget, time.time() - t0)}


def run_cmaes_f(problem: Problem, seed: int, budget: int) -> Dict:
    """CMA-ES on f from the best point of the shared design, sigma 0.2, restarts (as in the legacy prototype)."""
    import cma
    t0, d = time.time(), problem.dim
    Z = list(initial_design(problem, seed)[:budget])
    y = [problem(z) for z in Z]
    rng = np.random.RandomState(derive_seed(problem.key, seed, "cmaes_f"))
    mean = Z[int(np.argmin(y))]
    while len(y) < budget:
        es = cma.CMAEvolutionStrategy(np.clip(mean, 1e-6, 1 - 1e-6), 0.2, {
            "bounds": [[0.0] * d, [1.0] * d], "seed": int(rng.randint(1, 2**31 - 1)), "verbose": -9, "verb_log": 0})
        while not es.stop() and len(y) < budget:
            X = es.ask()
            f = []
            for x in X:
                if len(y) == budget:
                    break
                f.append(problem(x)); Z.append(np.asarray(x)); y.append(f[-1])
            if len(f) == len(X):
                es.tell(X, f)
        mean = rng.rand(d)
    return {"Z": np.array(Z), "y": np.array(y), "meta": run_meta(problem, "cmaes_f", seed, budget, time.time() - t0)}


def run_random(problem: Problem, seed: int, budget: int) -> Dict:
    t0 = time.time()
    Z = np.random.RandomState(derive_seed(problem.key, seed, "random")).rand(budget, problem.dim)
    y = np.array([problem(z) for z in Z])
    return {"Z": Z, "y": y, "meta": run_meta(problem, "random", seed, budget, time.time() - t0)}


OUTER_BASELINES = {
    "turbo1": lambda p, s, b: run_arena(p, "turbo1", s, b),
    "vanilla_bo": lambda p, s, b: run_arena(p, "vanilla_bo", s, b),
    "iso_bo": lambda p, s, b: run_arena(p, "iso_bo", s, b),
    "qlogei_decoupled": lambda p, s, b: run_qlogei(p, s, b, True),
    "qlogei_coupled": lambda p, s, b: run_qlogei(p, s, b, False),
    "gabotr": run_gabotr, "hebo": run_hebo, "cmaes_f": run_cmaes_f, "random": run_random,
}
