"""Faithful module port of the legacy GA-BO-TR Phase-3 implementation.

Source notebooks (unchanged, kept as the historical reference):
    Phase 3/GA_BO_TR_Part1.ipynb  cells 3, 5, 7, 9, 11, 13, 19, 21
    Phase 3/GA_BO_TR_Part2.ipynb  cells 5, 7
    Phase 3/GA_BO_TR_Part3.ipynb  cell 4 (TuRBO1Baseline)

Rules for this file
-------------------
* Function bodies are copied VERBATIM from the notebooks.  Do not "fix" bugs
  here: this module exists so that the legacy baseline can be re-run and
  regression-tested without executing notebooks via ``%run``.
* The only changes are module glue, all marked ``# [port]``:
    - the notebooks' global ``torch.set_default_dtype(torch.double)`` is applied
      *scoped* to each legacy entry point (decorator ``_legacy_dtype``);
    - imports gathered at the top;
    - ``DEVICE`` defaults to CPU and can be changed with :func:`set_device`
      (the notebook auto-selected CUDA; the legacy results were produced on
      an RTX 3060 Ti, see docs/architecture.md);
    - the ELA-gamma controller (pflacco dependent) is not ported; GA_BO_TR
      accepts ``gamma_controller=None`` only.  The pflacco-based controller
      was shown by the legacy study itself to be non-load-bearing.
    - plotting / smoke-test cells are omitted.
* Known legacy issues are documented in docs/scientific_decisions.md (D-L1..)
  and are deliberately preserved here.
"""
# [port] imports gathered from Part1 cell 3 / cell 9 / cell 11
from __future__ import annotations

import math
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.spatial.distance import cdist

from botorch.models import SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from botorch.fit import fit_gpytorch_mll
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
from gpytorch.priors import GammaPrior, LogNormalPrior
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.constraints import GreaterThan, Interval
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler

DTYPE = torch.double
DEVICE = torch.device("cpu")  # [port] notebook: cuda if available
_GP_FIT_FAIL_COUNT = 0


def set_device(device: str | torch.device) -> None:  # [port]
    global DEVICE
    DEVICE = torch.device(device)


def _legacy_dtype(fn):  # [port]
    """The notebooks call torch.set_default_dtype(torch.double) globally (Part1 cell 3).
    Several BoTorch objects (e.g. best_f given as a Python float) depend on it.  The port
    applies it for the duration of each legacy entry point and restores it afterwards."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        old = torch.get_default_dtype()
        torch.set_default_dtype(torch.double)
        try:
            return fn(*args, **kwargs)
        finally:
            torch.set_default_dtype(old)
    return wrapper


# ----------------------------------------------------------------------------
# Part1 cell 5 — TestFunction
# ----------------------------------------------------------------------------
@dataclass
class TestFunction:
    """Unified container for any black-box minimisation problem."""
    name: str
    func: Callable[[np.ndarray], float]
    bounds: np.ndarray            # shape (d, 2)
    global_optimum: float         # known f*
    dim: int
    optimal_x: Optional[np.ndarray] = None
    problem_class: str = "synthetic"  # "synthetic" | "bbob" | "engineering" | "hpo"
    meta: dict = field(default_factory=dict)

    __test__ = False  # [port] keep pytest from collecting this dataclass

    def __call__(self, x: np.ndarray) -> float:
        return float(self.func(np.asarray(x, dtype=float)))

    def batch(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return np.asarray([self.func(row) for row in X], dtype=float)


# ----------------------------------------------------------------------------
# Part1 cell 7 — BBOB via ioh
# ----------------------------------------------------------------------------
def make_bbob(fid: int, instance: int, dim: int) -> TestFunction:
    """Return a TestFunction wrapping one BBOB noiseless problem via ioh."""
    import ioh
    prob = ioh.get_problem(fid, instance=instance, dimension=dim,
                           problem_class=ioh.ProblemClass.BBOB)
    lb = np.asarray(prob.bounds.lb, dtype=float)
    ub = np.asarray(prob.bounds.ub, dtype=float)
    bounds = np.column_stack([lb, ub])
    y_star = float(prob.optimum.y)

    def _call(x, _p=prob):
        return float(_p(np.asarray(x, dtype=float).tolist()))

    return TestFunction(
        name=f"BBOB-f{fid:02d}-i{instance}-d{dim}",
        func=_call, bounds=bounds, global_optimum=y_star,
        dim=dim, optimal_x=np.asarray(prob.optimum.x, dtype=float),
        problem_class="bbob",
        meta={"fid": fid, "instance": instance, "dim": dim, "_prob": prob},
    )


def reset_bbob(tf: TestFunction) -> None:
    """Reset an ioh BBOB problem's internal state between seeds."""
    p = tf.meta.get("_prob", None)
    if p is not None:
        p.reset()


# ----------------------------------------------------------------------------
# Part1 cell 9 — GP surrogate
# ----------------------------------------------------------------------------
def _to_torch(X, Y):
    Xt = torch.as_tensor(np.atleast_2d(X), dtype=DTYPE, device=DEVICE)
    Yt = torch.as_tensor(np.asarray(Y).reshape(-1, 1), dtype=DTYPE, device=DEVICE)
    return Xt, Yt


@_legacy_dtype  # [port]
def build_gp(X: np.ndarray, Y: np.ndarray, bounds: np.ndarray,
             kernel: str = "matern52", noise_floor: float = 1e-6,
             lengthscale_bounds: Tuple[float, float] = (0.005, 4.0),
             maximize: bool = False) -> SingleTaskGP:
    Xt, Yt = _to_torch(X, Y)
    if not maximize:
        Yt = -Yt                                    # flip to max problem

    d = Xt.shape[-1]
    bounds_t = torch.as_tensor(bounds.T, dtype=DTYPE, device=DEVICE)  # (2, d)

    if kernel == "matern52":
        base = MaternKernel(nu=2.5, ard_num_dims=d,
                            lengthscale_prior=GammaPrior(3.0, 6.0),
                            lengthscale_constraint=Interval(*lengthscale_bounds))
    elif kernel == "rbf_lognormal":
        mu_prior = math.sqrt(2.0) + 0.5 * math.log(d)
        base = RBFKernel(ard_num_dims=d,
                         lengthscale_prior=LogNormalPrior(loc=mu_prior, scale=math.sqrt(3.0)),
                         lengthscale_constraint=Interval(*lengthscale_bounds))
    else:
        raise ValueError(f"Unknown kernel {kernel!r}")

    covar = ScaleKernel(base, outputscale_prior=GammaPrior(2.0, 0.15))
    lik = GaussianLikelihood(noise_prior=GammaPrior(1.1, 0.05),
                             noise_constraint=GreaterThan(noise_floor))

    gp = SingleTaskGP(
        Xt, Yt,
        covar_module=covar, likelihood=lik,
        input_transform=Normalize(d=d, bounds=bounds_t),
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    try:
        fit_gpytorch_mll(mll, max_attempts=3)
        gp._fit_status = "ok"
    except Exception as _e:
        global _GP_FIT_FAIL_COUNT
        try:
            _GP_FIT_FAIL_COUNT += 1
        except NameError:
            _GP_FIT_FAIL_COUNT = 1
        if _GP_FIT_FAIL_COUNT <= 5:
            print(f"[build_gp] WARN fit_gpytorch_mll failed (#{_GP_FIT_FAIL_COUNT}): "
                  f"{type(_e).__name__}: {_e}")
        gp._fit_status = "fallback_priors"
    gp._maximize_flag = maximize   # stash for acquisition helpers
    return gp


@_legacy_dtype  # [port]
def gp_posterior(gp: SingleTaskGP, X: np.ndarray):
    """Return (mu, sigma) in the ORIGINAL (minimisation) scale."""
    Xt = torch.as_tensor(np.atleast_2d(X), dtype=DTYPE, device=DEVICE)
    with torch.no_grad():
        post = gp.posterior(Xt)
    mu  = post.mean.detach().cpu().numpy().ravel()
    std = post.variance.sqrt().detach().cpu().numpy().ravel()
    if not getattr(gp, "_maximize_flag", False):
        mu = -mu                   # undo internal flip
    return mu, std


# ----------------------------------------------------------------------------
# Part1 cell 11 — acquisitions
# ----------------------------------------------------------------------------
@_legacy_dtype  # [port]
def _build_qlogei(gp, train_Y_np: np.ndarray, mc_samples: int = 256, seed: int = 0):
    """Construct qLogEI bound to the CURRENT GP (maximisation internally)."""
    if getattr(gp, "_maximize_flag", False):
        best_f = float(np.max(train_Y_np))
    else:
        best_f = float(-np.min(train_Y_np))
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([mc_samples]), seed=seed)
    return qLogExpectedImprovement(
        model=gp, best_f=best_f, sampler=sampler,
        fat=True, tau_max=1e-2, tau_relu=1e-6,
    )


@_legacy_dtype  # [port]
def qlogei_values(gp, train_Y_np: np.ndarray, X: np.ndarray,
                  mc_samples: int = 256, seed: int = 0) -> np.ndarray:
    """Vectorised qLogEI evaluation for a batch of candidate rows (N, d)."""
    acq = _build_qlogei(gp, train_Y_np, mc_samples=mc_samples, seed=seed)
    Xt = torch.as_tensor(np.atleast_2d(X), dtype=DTYPE, device=DEVICE).unsqueeze(1)  # (N, 1, d)
    with torch.no_grad():
        vals = acq(Xt).detach().cpu().numpy().ravel()
    return vals   # log-acquisition (can be negative); higher is better.


def lengthscale_weights(gp) -> np.ndarray:
    """Extract ARD lengthscales as a per-dimension weight vector; TuRBO-style normalisation."""
    try:
        ell = gp.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel()
    except AttributeError:
        ell = gp.covar_module.lengthscale.detach().cpu().numpy().ravel()
    w = ell / max(ell.mean(), 1e-9)
    w = w / np.prod(np.power(w, 1.0/len(w)))
    return w


def _weighted_distance(X: np.ndarray, P: np.ndarray, w: Optional[np.ndarray]) -> np.ndarray:
    if w is None:
        D = cdist(X, P, metric="euclidean")
    else:
        Xs = X / np.maximum(w, 1e-9)
        Ps = P / np.maximum(w, 1e-9)
        D = cdist(Xs, Ps, metric="euclidean")
    return D.min(axis=1)


def diversity_score(X: np.ndarray, P: np.ndarray,
                    weights: Optional[np.ndarray] = None) -> np.ndarray:
    X = np.atleast_2d(X)
    if P is None or len(P) == 0:
        return np.ones(len(X))
    dmin = _weighted_distance(X, P, weights)
    denom = dmin.max() + 1e-12
    return dmin / denom


@_legacy_dtype  # [port]
def qlogei_div_values(gp, train_Y_np: np.ndarray, X: np.ndarray,
                      archive: np.ndarray, gamma: float,
                      mc_samples: int = 256, seed: int = 0,
                      lengthscale_normalize: bool = True) -> np.ndarray:
    log_ei = qlogei_values(gp, train_Y_np, X, mc_samples=mc_samples, seed=seed)
    lo, hi = log_ei.min(), log_ei.max()
    ei_n = (log_ei - lo) / max(hi - lo, 1e-12)
    w = lengthscale_weights(gp) if lengthscale_normalize else None
    div = diversity_score(X, archive, weights=w)
    return ei_n + gamma * div


# ----------------------------------------------------------------------------
# Part1 cell 13 — gamma schedules
# ----------------------------------------------------------------------------
def gamma_schedule(t: int, T: int,
                   gamma_init: float = 1.0, gamma_final: float = 0.05,
                   decay: str = "cosine", beta: float = 0.6) -> float:
    progress = min(t / max(T, 1), 1.0)
    if decay == "constant":
        return gamma_init
    if decay == "linear":
        return gamma_init*(1-progress) + gamma_final*progress
    if decay == "cosine":
        return gamma_final + 0.5*(gamma_init - gamma_final)*(1 + np.cos(np.pi*progress))
    if decay == "exp":
        if gamma_init <= 0 or gamma_final <= 0:
            return gamma_init*(1-progress) + gamma_final*progress
        lam = -np.log(gamma_final / gamma_init)
        return gamma_init * np.exp(-lam * progress)
    if decay == "step":
        return gamma_init if t < T // 2 else gamma_final
    if decay == "power":
        return gamma_init * (1 + t) ** (-beta)
    raise ValueError(f"Unknown decay {decay!r}")


# ----------------------------------------------------------------------------
# Part1 cell 19 — GA optimiser
# ----------------------------------------------------------------------------
class GAOptimizer:
    """Real-valued GA: tournament selection, SBX crossover, polynomial mutation, elitism."""
    def __init__(self, bounds: np.ndarray,
                 pop_size_init: int = 100, pop_size_final: int = 20,
                 n_generations: int = 50, crossover_prob: float = 0.9,
                 mutation_prob: Optional[float] = None,
                 eta_c: float = 20.0, eta_m: float = 20.0,
                 tournament_size: int = 3, elitism_frac: float = 0.1, seed: int = 0):
        self.bounds = bounds
        self.d = bounds.shape[0]
        self.pop_size_init = pop_size_init
        self.pop_size_final = pop_size_final
        self.n_generations = n_generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob or 1.0/self.d
        self.eta_c = eta_c; self.eta_m = eta_m
        self.tournament_size = tournament_size
        self.elitism_frac = elitism_frac
        self.rng = np.random.RandomState(seed)

    def _clip(self, x): return np.clip(x, self.bounds[:,0], self.bounds[:,1])

    def _pop_size(self, gen: int) -> int:
        a = gen / max(self.n_generations - 1, 1)
        return max(int((1-a)*self.pop_size_init + a*self.pop_size_final),
                   self.pop_size_final)

    def _lhs(self, n: int) -> np.ndarray:
        cut = np.linspace(0, 1, n+1)
        U = np.zeros((n, self.d))
        for j in range(self.d):
            u = self.rng.uniform(cut[:-1], cut[1:]); self.rng.shuffle(u); U[:, j] = u
        lo, hi = self.bounds[:,0], self.bounds[:,1]
        return lo + U*(hi - lo)

    def _init_population(self, warm: Optional[np.ndarray]) -> np.ndarray:
        P = self._lhs(self.pop_size_init)
        if warm is not None and len(warm):
            n = min(len(warm), self.pop_size_init // 4)
            P[:n] = self._clip(warm[:n])
        return P

    def _tournament(self, fitness: np.ndarray, k: int) -> np.ndarray:
        winners = []
        N = len(fitness)
        for _ in range(k):
            idx = self.rng.choice(N, self.tournament_size, replace=False)
            winners.append(idx[np.argmax(fitness[idx])])
        return np.asarray(winners)

    def _sbx(self, p1, p2):
        c1, c2 = p1.copy(), p2.copy()
        if self.rng.rand() > self.crossover_prob: return c1, c2
        for j in range(self.d):
            if self.rng.rand() > 0.5:      continue
            if abs(p1[j]-p2[j]) < 1e-10:   continue
            y1, y2 = min(p1[j], p2[j]), max(p1[j], p2[j])
            lo, hi = self.bounds[j]; u = self.rng.rand()
            beta = 1 + 2*min(y1 - lo, hi - y2) / (y2 - y1 + 1e-12)
            alpha = 2 - beta**(-(self.eta_c + 1))
            betaq = (u*alpha)**(1/(self.eta_c+1)) if u <= 1/alpha \
                    else (1/(2 - u*alpha))**(1/(self.eta_c+1))
            c1[j] = np.clip(0.5*(y1+y2) - 0.5*betaq*(y2-y1), lo, hi)
            c2[j] = np.clip(0.5*(y1+y2) + 0.5*betaq*(y2-y1), lo, hi)
        return c1, c2

    def _poly_mut(self, x):
        x = x.copy()
        for j in range(self.d):
            if self.rng.rand() > self.mutation_prob: continue
            lo, hi = self.bounds[j]; delta = hi - lo
            if delta < 1e-10: continue
            u = self.rng.rand()
            if u < 0.5:
                dq = (2*u + (1-2*u)*(1-(x[j]-lo)/delta)**(self.eta_m+1))**(1/(self.eta_m+1)) - 1
            else:
                dq = 1 - (2*(1-u) + 2*(u-0.5)*(1-(hi-x[j])/delta)**(self.eta_m+1))**(1/(self.eta_m+1))
            x[j] = np.clip(x[j] + dq*delta, lo, hi)
        return x

    def optimise(self, acq_fn: Callable, warm_start: Optional[np.ndarray] = None
                 ) -> Tuple[np.ndarray, float]:
        pop = self._init_population(warm_start)
        fit = acq_fn(pop)
        bi = int(np.argmax(fit)); x_best, f_best = pop[bi].copy(), float(fit[bi])
        for gen in range(self.n_generations):
            T = self._pop_size(gen)
            n_elite = max(1, int(self.elitism_frac * T))
            elite = pop[np.argsort(fit)[::-1][:n_elite]]
            n_off = T - n_elite
            pidx = self._tournament(fit, n_off)
            offspring = []
            for i in range(0, n_off-1, 2):
                p1 = pop[pidx[i]]; p2 = pop[pidx[i+1] if i+1 < n_off else pidx[0]]
                c1, c2 = self._sbx(p1, p2)
                offspring.append(self._poly_mut(c1)); offspring.append(self._poly_mut(c2))
            if len(offspring) < n_off:
                offspring.append(self._poly_mut(pop[pidx[-1]]))
            pop = np.vstack([elite, np.asarray(offspring[:n_off])])
            fit = acq_fn(pop)
            bi = int(np.argmax(fit))
            if fit[bi] > f_best:
                f_best = float(fit[bi]); x_best = pop[bi].copy()
        return x_best, f_best


# ----------------------------------------------------------------------------
# Part1 cell 21 — BOResult, LHS, diversity bookkeeping
# ----------------------------------------------------------------------------
@dataclass
class BOResult:
    method: str
    func_name: str
    best_values: List[float]
    x_history: np.ndarray
    y_history: np.ndarray
    diversity_hist: List[float] = field(default_factory=list)
    gamma_hist: List[float] = field(default_factory=list)
    policy_hist: List[str] = field(default_factory=list)
    tr_length_hist: List[float] = field(default_factory=list)
    wall_time: float = 0.0
    seed: int = 0
    extras: dict = field(default_factory=dict)

    @property
    def n_evals(self) -> int:
        return len(self.y_history)

    def to_dict(self) -> dict:
        def _arr(a):
            return np.asarray(a).tolist() if a is not None else []
        return {
            "method": self.method, "func_name": self.func_name,
            "best_values":   list(map(float, self.best_values)),
            "x_history":     _arr(self.x_history),
            "y_history":     _arr(self.y_history),
            "diversity_hist":list(map(float, self.diversity_hist)),
            "gamma_hist":    list(map(float, self.gamma_hist)),
            "policy_hist":   list(self.policy_hist),
            "tr_length_hist":list(map(float, self.tr_length_hist)),
            "wall_time":     float(self.wall_time),
            "seed":          int(self.seed),
            "extras":        dict(self.extras),
        }


def lhs_sample(n: int, bounds: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    d = bounds.shape[0]
    cut = np.linspace(0, 1, n+1)
    U = np.zeros((n, d))
    for j in range(d):
        u = rng.uniform(cut[:-1], cut[1:]); rng.shuffle(u); U[:, j] = u
    lo, hi = bounds[:,0], bounds[:,1]
    return lo + U*(hi - lo)


def _update_diversity(div_hist, X_obs):
    if len(X_obs) > 1:
        D = cdist(X_obs, X_obs, "euclidean"); np.fill_diagonal(D, np.inf)
        div_hist.append(float(D.min(axis=1).mean()))
    else:
        div_hist.append(0.0)


# ----------------------------------------------------------------------------
# Part2 cell 5 — TuRBO state machine
# ----------------------------------------------------------------------------
@dataclass
class TurboState:
    dim: int
    batch_size: int = 1
    length: float = 0.8
    length_min: float = 0.5**7          # 0.0078125
    length_max: float = 1.6
    failure_counter: int = 0
    failure_tolerance: int = 0          # set in __post_init__
    success_counter: int = 0
    success_tolerance: int = 10         # BoTorch default (NeurIPS used 3)
    best_value: float = -float("inf")
    restart_triggered: bool = False

    def __post_init__(self):
        self.failure_tolerance = int(math.ceil(
            max(4.0 / self.batch_size, float(self.dim) / self.batch_size)
        ))


def update_turbo_state(state: TurboState, y_next: float, y_best_prev: float) -> TurboState:
    """Minimisation convention: a success is y_next < y_best_prev - 1e-3*|y_best_prev|."""
    tol = 1e-3 * max(abs(y_best_prev), 1.0)
    if y_next < y_best_prev - tol:
        state.success_counter += 1
        state.failure_counter = 0
    else:
        state.success_counter = 0
        state.failure_counter += 1
    if state.success_counter == state.success_tolerance:
        state.length = min(2.0 * state.length, state.length_max)
        state.success_counter = 0
    elif state.failure_counter == state.failure_tolerance:
        state.length /= 2.0
        state.failure_counter = 0
    state.best_value = min(state.best_value, y_next) if math.isfinite(state.best_value) else y_next
    if state.length < state.length_min:
        state.restart_triggered = True
    return state


def trust_region_bounds(gp, x_center: np.ndarray, bounds: np.ndarray,
                        length: float, use_lengthscales: bool = True
                        ) -> np.ndarray:
    d = bounds.shape[0]
    lo, hi = bounds[:,0], bounds[:,1]
    x01 = (x_center - lo) / np.maximum(hi - lo, 1e-12)

    if use_lengthscales:
        w = lengthscale_weights(gp)
    else:
        w = np.ones(d)

    half = 0.5 * length * w
    tr_lo01 = np.clip(x01 - half, 0.0, 1.0)
    tr_hi01 = np.clip(x01 + half, 0.0, 1.0)

    tr_lo = lo + tr_lo01 * (hi - lo)
    tr_hi = lo + tr_hi01 * (hi - lo)
    tr_lo2 = np.minimum(tr_lo, tr_hi)
    tr_hi2 = np.maximum(tr_lo, tr_hi)
    return np.column_stack([tr_lo2, tr_hi2])


# ----------------------------------------------------------------------------
# Part2 cell 7 — GA_BO_TR (gamma_controller must be None in this port)
# ----------------------------------------------------------------------------
class GA_BO_TR:
    def __init__(self, bounds: np.ndarray,
                 n_init: int = 10, n_iter: int = 50,
                 acq_type: str = "da_ei",
                 optimizer_type: str = "ga",
                 gamma_controller=None,
                 gamma_init: float = 1.0, gamma_final: float = 0.05,
                 gamma_decay: str = "cosine",
                 use_trust_region: bool = True,
                 tr_length_init: float = 0.8,
                 tr_length_min: float = 0.5**7,
                 tr_length_max: float = 1.6,
                 tr_success_tol: int = 10,
                 tr_anisotropic: bool = True,
                 kernel: str = "matern52",
                 ga_pop_init: int = 80, ga_pop_final: int = 20,
                 ga_generations: int = 40,
                 n_elite_warm: int = 5,
                 mc_samples: int = 256,
                 seed: int = 42):
        if gamma_controller is not None:  # [port]
            raise NotImplementedError("ELA-gamma controller is not ported (pflacco); see module docstring.")
        if optimizer_type != "ga":  # [port]
            raise NotImplementedError("Only the GA inner optimiser is ported.")
        self.bounds = bounds; self.d = bounds.shape[0]
        self.n_init = n_init; self.n_iter = n_iter
        self.acq_type = acq_type; self.optimizer_type = optimizer_type
        self.gamma_controller = (deepcopy(gamma_controller)
                                 if gamma_controller is not None else None)
        self.gamma_init = gamma_init; self.gamma_final = gamma_final
        self.gamma_decay = gamma_decay
        self.use_trust_region = use_trust_region
        self.tr_length_init = tr_length_init
        self.tr_length_min = tr_length_min
        self.tr_length_max = tr_length_max
        self.tr_success_tol = tr_success_tol
        self.tr_anisotropic = tr_anisotropic
        self.kernel = kernel
        self.ga_pop_init = ga_pop_init; self.ga_pop_final = ga_pop_final
        self.ga_generations = ga_generations
        self.n_elite_warm = n_elite_warm
        self.mc_samples = mc_samples
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def _make_optimiser(self, tr_bounds: np.ndarray, seed_offset: int):
        return GAOptimizer(tr_bounds,
                           pop_size_init=self.ga_pop_init,
                           pop_size_final=self.ga_pop_final,
                           n_generations=self.ga_generations,
                           seed=self.seed + seed_offset)

    def _init_state(self) -> TurboState:
        return TurboState(dim=self.d, batch_size=1,
                          length=self.tr_length_init,
                          length_min=self.tr_length_min,
                          length_max=self.tr_length_max,
                          success_tolerance=self.tr_success_tol)

    @staticmethod
    def _tr_mask(X: np.ndarray, tr_b: np.ndarray) -> np.ndarray:
        return np.all((X >= tr_b[:, 0] - 1e-9) & (X <= tr_b[:, 1] + 1e-9), axis=1)

    @_legacy_dtype  # [port]
    def run(self, objective: Callable, func_name: str = "unknown",
            verbose: bool = False) -> BOResult:
        torch.manual_seed(int(self.seed))
        t0 = time.time()
        X_obs = lhs_sample(self.n_init, self.bounds, self.rng)
        y_obs = np.array([objective(r) for r in X_obs])

        best = [float(y_obs.min())]
        div   : List[float] = [0.0]
        gammas: List[float] = []
        policies: List[str] = []
        tr_hist: List[float] = []

        state = self._init_state() if self.use_trust_region else None
        if state is not None:
            state.best_value = float(y_obs.min())

        budget = self.n_iter

        for t in range(self.n_iter):
            if len(best) - 1 >= budget:
                break

            gp = build_gp(X_obs, y_obs, self.bounds, kernel=self.kernel)
            y_best_prev = float(y_obs.min())

            if self.use_trust_region and state is not None:
                x_center = X_obs[int(np.argmin(y_obs))]
                tr_bounds = trust_region_bounds(gp, x_center, self.bounds,
                                                state.length,
                                                use_lengthscales=self.tr_anisotropic)
                tr_hist.append(float(state.length))
            else:
                tr_bounds = self.bounds
                tr_hist.append(1.0)

            mask_in = self._tr_mask(X_obs, tr_bounds)
            if mask_in.any():
                archive_in = X_obs[mask_in]
                y_in = y_obs[mask_in]
            else:
                archive_in = X_obs
                y_in = y_obs

            gamma = gamma_schedule(t, self.n_iter,
                                   self.gamma_init, self.gamma_final, self.gamma_decay)
            policies.append(self.gamma_decay)
            gammas.append(float(gamma))

            if self.acq_type == "da_ei":
                def acq_fn(X, _gp=gp, _Yo=y_obs, _arch=X_obs, _g=gamma):
                    return qlogei_div_values(_gp, _Yo, X, _arch, _g,
                                             mc_samples=self.mc_samples, seed=self.seed)
            else:
                def acq_fn(X, _gp=gp, _Yo=y_obs):
                    return qlogei_values(_gp, _Yo, X,
                                         mc_samples=self.mc_samples, seed=self.seed)

            elite_idx = np.argsort(y_obs)[:self.n_elite_warm]
            warm = X_obs[elite_idx]
            warm_clipped = np.clip(warm, tr_bounds[:, 0], tr_bounds[:, 1])
            opt = self._make_optimiser(tr_bounds, seed_offset=t)
            x_next, _ = opt.optimise(acq_fn, warm_start=warm_clipped)

            y_next = float(objective(x_next))
            X_obs = np.vstack([X_obs, x_next]); y_obs = np.append(y_obs, y_next)
            best.append(float(y_obs.min()))
            _update_diversity(div, X_obs)

            if self.use_trust_region and state is not None:
                state = update_turbo_state(state, y_next, y_best_prev)
                if state.restart_triggered:
                    remaining = self.n_iter - (len(best) - 1)
                    n_restart = min(self.n_init // 2, remaining)
                    if n_restart > 0:
                        Xr = lhs_sample(n_restart, self.bounds, self.rng)
                        yr = np.array([objective(r) for r in Xr])
                        X_obs = np.vstack([X_obs, Xr]); y_obs = np.append(y_obs, yr)
                        for yy in yr:
                            best.append(float(min(best[-1], yy)))
                            div.append(div[-1])
                            gammas.append(gammas[-1] if gammas else 0.0)
                            policies.append("restart")
                            tr_hist.append(float(self.tr_length_init))
                    state = self._init_state()
                    state.best_value = float(y_obs.min())

        method = "GA-BO-TR" if self.use_trust_region else "GA-BO-noTR"
        if self.acq_type != "da_ei":
            method += "(EI)"
        return BOResult(method=method, func_name=func_name,
                        best_values=best, x_history=X_obs, y_history=y_obs,
                        diversity_hist=div, gamma_hist=gammas,
                        policy_hist=policies, tr_length_hist=tr_hist,
                        wall_time=time.time()-t0, seed=self.seed)


# ----------------------------------------------------------------------------
# Part3 cell 4 — TuRBO-1 baseline
# ----------------------------------------------------------------------------
class TuRBO1Baseline:
    """TuRBO-1 baseline: TuRBO state machine + Thompson sampling inside TR."""
    def __init__(self, bounds, n_init: int = 10, n_iter: int = 50,
                 kernel: str = "matern52", seed: int = 42, **_):
        self.bounds = bounds; self.d = bounds.shape[0]
        self.n_init = n_init; self.n_iter = n_iter
        self.kernel = kernel; self.seed = seed
        self.rng = np.random.RandomState(seed)

    def _ts_inside_tr(self, gp, y_obs_np, tr_bounds, n_cand: int) -> np.ndarray:
        lo, hi = tr_bounds[:,0], tr_bounds[:,1]
        X_cand = lo + self.rng.rand(n_cand, self.d) * (hi - lo)
        Xt = torch.as_tensor(X_cand, dtype=DTYPE, device=DEVICE)
        with torch.no_grad():
            post = gp.posterior(Xt)
            samples = post.rsample(torch.Size([1])).squeeze(0)  # (n_cand, 1)
        samples = samples.detach().cpu().numpy().ravel()
        if getattr(gp, "_maximize_flag", False):
            return X_cand[int(np.argmax(samples))]
        else:
            return X_cand[int(np.argmin(-samples))]

    @_legacy_dtype  # [port]
    def run(self, objective, func_name="unknown", verbose=False) -> BOResult:
        torch.manual_seed(int(self.seed))
        t0 = time.time()
        X_obs = lhs_sample(self.n_init, self.bounds, self.rng)
        y_obs = np.array([objective(r) for r in X_obs])
        best = [float(y_obs.min())]
        tr_hist: List[float] = []

        state = TurboState(dim=self.d, batch_size=1, length=0.8, success_tolerance=10)
        state.best_value = float(y_obs.min())

        for _ in range(self.n_iter):
            gp = build_gp(X_obs, y_obs, self.bounds, kernel=self.kernel)
            y_best_prev = float(y_obs.min())
            x_center = X_obs[int(np.argmin(y_obs))]
            tr_b = trust_region_bounds(gp, x_center, self.bounds, state.length)
            tr_hist.append(float(state.length))
            x_next = self._ts_inside_tr(gp, y_obs, tr_b, n_cand=min(2000, 200*self.d))
            y_next = float(objective(x_next))
            X_obs = np.vstack([X_obs, x_next]); y_obs = np.append(y_obs, y_next)
            best.append(float(y_obs.min()))
            state = update_turbo_state(state, y_next, y_best_prev)
            if state.restart_triggered:
                state = TurboState(dim=self.d, batch_size=1, length=0.8, success_tolerance=10)
                state.best_value = float(y_obs.min())

        return BOResult(method="TuRBO-1", func_name=func_name,
                        best_values=best, x_history=X_obs, y_history=y_obs,
                        tr_length_hist=tr_hist, wall_time=time.time()-t0, seed=self.seed)
