"""Inner solvers.  All maximise the oracle's acquisition inside its box.

Contract: `solver(oracle, probe, rng)` spends evaluations through the oracle
until `BudgetSpent`.  The answer is always the best point the oracle has seen,
so no solver can return a worse point than its own search found (the legacy
prototype's GA could, see docs/scientific_decisions.md, L-1).

GA, CMA-ES, Sobol argmax, DE and PSO are comparison-based: every decision uses
the ranking of acquisition values only (Proposition 1).  L-BFGS-B is not.
"""
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.optimize import minimize

from .acquisition import Acquisition, BudgetSpent, Oracle
from .utils import derive_seed, in_box, sobol_in_box

PORTFOLIO = ("lbfgsb", "ga", "cmaes", "sobol")
RANK_SOLVERS = ("ga", "cmaes", "sobol")


# ── Probe ───────────────────────────────────────────────────────────────
@dataclass
class Probe:
    """N_p Sobol points in the box, then the archive points inside the box.

    Archive values follow from the GP factorisation and cost nothing, which is
    why Algorithm 1 charges N_p and not N_p plus the archive.
    """
    X: np.ndarray
    ei: np.ndarray
    logei: np.ndarray
    n_sobol: int

    def values(self, kind: str) -> np.ndarray:
        return self.ei if kind == "ei" else self.logei


def make_probe(acq: Acquisition, lo, hi, n_probe: int, seed: int) -> Probe:
    X = sobol_in_box(n_probe, lo, hi, seed)
    ei, lei = acq.both(X)
    inside = in_box(acq.gp.X, lo, hi)
    if inside.any():
        a_ei, a_lei = acq.both_at_data()
        X = np.vstack([X, acq.gp.X[inside]])
        ei, lei = np.append(ei, a_ei[inside]), np.append(lei, a_lei[inside])
    return Probe(X, ei, lei, n_probe)


def open_oracle(acq: Acquisition, lo, hi, probe: Probe, budget: int, extra_cost: int = 0) -> Oracle:
    """Oracle with the shared probe already charged (plus e.g. 10 gradient calls)."""
    o = Oracle(acq, lo, hi, budget)
    v, n = probe.values(acq.kind), probe.n_sobol
    o.add_paid(probe.X[:n], v[:n])
    o.add_free(probe.X[n:], v[n:])
    o.used += extra_cost
    return o


# ── Multi-start L-BFGS-B ────────────────────────────────────────────────
def start_order(v: np.ndarray, rng, n_first: int, rule: str) -> np.ndarray:
    """Order in which probe points are used as starts.

    boltzmann  BoTorch's initialize_q_batch: sample without replacement with
               weights exp(z-score), and force the best point into the first
               n_first starts.  Gumbel keys give the whole order at once.
    rank       best first.  Depends on ranks only, so EI and LogEI runs can
               share one set of starts (2x2 design).
    """
    if rule == "rank":
        return np.argsort(-v, kind="stable")
    sd = v.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return rng.permutation(len(v))
    keys = (v - v.mean()) / sd - np.log(-np.log(rng.uniform(1e-300, 1, len(v))))
    order = np.argsort(-keys, kind="stable")
    top = int(np.argmax(v)); pos = int(np.flatnonzero(order == top)[0])
    if pos >= n_first:
        order[[n_first - 1, pos]] = order[[pos, n_first - 1]]
    return order


def climb(oracle: Oracle, x0: np.ndarray):
    """One L-BFGS-B run with SciPy's default tolerances (also BoTorch's)."""
    def neg(x):
        v, g = oracle.value_grad(np.clip(x, oracle.lo, oracle.hi))
        return -v, -g

    used = oracle.used
    res = minimize(neg, x0, jac=True, method="L-BFGS-B",
                   bounds=list(zip(oracle.lo, oracle.hi)), options={"maxiter": 2000})
    oracle.run_costs.append(oracle.used - used)
    return np.clip(res.x, oracle.lo, oracle.hi), -float(res.fun)


def lbfgsb(oracle: Oracle, probe: Probe, rng, n_starts: int = 10, rule: str = "boltzmann",
           starts: Optional[np.ndarray] = None):
    """Independent (decoupled) climbs; restarts until the budget is spent."""
    if starts is None:
        n = probe.n_sobol
        rank_v = probe.logei[:n] if rule == "rank" else probe.values(oracle.acq.kind)[:n]
        starts = probe.X[:n][start_order(rank_v, rng, n_starts, rule)]
    for x0 in starts:
        climb(oracle, x0)
    while True:
        climb(oracle, rng.uniform(oracle.lo, oracle.hi))


def lbfgsb_coupled(oracle: Oracle, probe: Probe, rng, n_starts: int = 10):
    """All starts in one k*d-dimensional problem, as BoTorch did before 0.15.

    One joint call costs k evaluations.  Further groups of k starts follow
    until the budget is spent.
    """
    d, n = oracle.d, probe.n_sobol
    order = start_order(probe.values(oracle.acq.kind)[:n], rng, n_starts, "boltzmann")
    pool = probe.X[:n][order]
    bounds = list(zip(oracle.lo, oracle.hi)) * n_starts
    i = 0
    while True:
        X0 = pool[i:i + n_starts] if i + n_starts <= len(pool) else rng.uniform(oracle.lo, oracle.hi, (n_starts, d))
        i += n_starts

        def neg(z):
            f, G = 0.0, np.empty((n_starts, d))
            for j, x in enumerate(z.reshape(n_starts, d)):
                v, G[j] = oracle.value_grad(np.clip(x, oracle.lo, oracle.hi))
                f += v
            return -f, -G.ravel()

        minimize(neg, X0.ravel(), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000})


# ── Genetic algorithm ───────────────────────────────────────────────────
def sbx(P1, P2, lo, hi, rng, eta=20.0, p_cross=0.9):
    """Bounded simulated binary crossover (Deb and Agrawal, 1995), vectorised."""
    n, d = P1.shape
    C1, C2 = P1.copy(), P2.copy()
    u = rng.rand(n, d)
    do = (rng.rand(n, 1) <= p_cross) & (rng.rand(n, d) <= 0.5) & (np.abs(P1 - P2) >= 1e-10)
    y1, y2 = np.minimum(P1, P2), np.maximum(P1, P2)
    gap = y2 - y1 + 1e-12
    alpha = 2 - (1 + 2 * np.minimum(y1 - lo, hi - y2) / gap) ** (-(eta + 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        bq = np.where(u <= 1 / alpha, (u * alpha) ** (1 / (eta + 1)), (1 / (2 - u * alpha)) ** (1 / (eta + 1)))
    mid, half = 0.5 * (y1 + y2), 0.5 * bq * (y2 - y1)
    C1[do], C2[do] = (mid - half)[do], (mid + half)[do]
    return np.clip(C1, lo, hi), np.clip(C2, lo, hi)


def polynomial_mutation(X, lo, hi, rng, eta=20.0):
    """Polynomial mutation with rate 1/d (Deb and Goyal, 1996), vectorised."""
    n, d = X.shape
    do = rng.rand(n, d) <= 1.0 / d
    u = rng.rand(n, d)
    width = np.maximum(hi - lo, 1e-300)
    a, b = np.clip((X - lo) / width, 0, 1), np.clip((hi - X) / width, 0, 1)
    down = (2 * u + (1 - 2 * u) * (1 - a) ** (eta + 1)) ** (1 / (eta + 1)) - 1
    up = 1 - (2 * (1 - u) + 2 * (u - 0.5) * (1 - b) ** (eta + 1)) ** (1 / (eta + 1))
    return np.clip(np.where(do, X + np.where(u < 0.5, down, up) * width, X), lo, hi)


def ga(oracle: Oracle, probe: Probe, rng, pop_init: int = 80, pop_final: int = 20,
       tournament: int = 3, elite_frac: float = 0.1):
    """Real-coded GA: SBX, polynomial mutation, tournament selection, elitism.

    Selection is a size-3 tournament, which uses ranks only.  Elites keep their
    known values instead of being evaluated again.  The population shrinks
    linearly from 80 to 20 over the budget, as in the legacy prototype over 40 generations.
    """
    v = probe.values(oracle.acq.kind)
    top = np.argsort(-v, kind="stable")[:pop_init]
    pop, fit = probe.X[top].copy(), v[top].copy()
    start, total = oracle.used, max(oracle.left, 1)
    while True:
        frac = (oracle.used - start) / total
        size = max(int(round((1 - frac) * pop_init + frac * pop_final)), pop_final)
        order = np.argsort(-fit, kind="stable")
        n_elite = max(1, int(elite_frac * size))
        n_off = size - n_elite
        # position in `order` is the rank, so the tournament winner is the minimum
        n_par = n_off + n_off % 2
        k = min(tournament, len(pop))
        draws = np.argsort(rng.rand(n_par, len(pop)), axis=1)[:, :k]
        parents = pop[order[draws.min(axis=1)]]
        c1, c2 = sbx(parents[0::2], parents[1::2], oracle.lo, oracle.hi, rng)
        off = np.empty((n_par, oracle.d)); off[0::2], off[1::2] = c1, c2
        off = polynomial_mutation(off[:n_off], oracle.lo, oracle.hi, rng)
        f_off = oracle.value(off)
        pop = np.vstack([pop[order[:n_elite]], off])
        fit = np.append(fit[order[:n_elite]], f_off)


# ── CMA-ES ──────────────────────────────────────────────────────────────
# pycma's value-based stopping rules, switched off (Proposition 1).
_VALUE_STOPS = {"tolfun": 0, "tolfunhist": 0, "tolfunrel": 0, "tolstagnation": 10**9, "tolflatfitness": 10**9}


CMA_TOL_SIDE = 1e-4                       # restart once every coordinate's step is below this share of the box side


def cma_stall_generations(d: int, lam: int) -> int:
    """Generations without a better best point before a restart (pycma's `tolstagnation` scale)."""
    return 10 + int(np.ceil(30 * d / lam))


def cmaes(oracle: Oracle, probe: Probe, rng, sigma0: float = 0.2):
    """IPOP-CMA-ES in box coordinates.

    pycma receives the rank of each offspring instead of its value, so
    everything it does is a function of ranks by construction.  The box is
    handled by pycma's BoundTransform, which maps x and never touches f: the
    search distribution keeps adapting when the maximum lies on the boundary,
    where clipped offspring told back as if sampled made the step size grow.

    pycma's value-based stops are off, because the ranks it receives are not
    comparable across generations.  A run restarts (IPOP: doubled population,
    uniform mean) when its steps fall below CMA_TOL_SIDE of the box side, or when
    its best point has not improved for cma_stall_generations; both use only
    comparisons.  At C = 2000 nearly every restart comes from the step rule: the
    best point keeps creeping up (by 1e-6 in LogEI), which resets the stall count.
    Restarts average about 1 per run at d = 5 and fewer at d = 10; at d = 20 a run
    rarely ends within C.  `oracle.restarts` counts the restarts and `oracle.max_step`
    records the largest step, in box sides.
    """
    import cma
    lo, width, d = oracle.lo, np.maximum(oracle.hi - oracle.lo, 1e-300), oracle.d
    v = probe.values(oracle.acq.kind)
    mean = (probe.X[int(np.argmax(v))] - lo) / width
    lam = 4 + int(3 * np.log(d))
    while True:
        opts = {"popsize": lam, "seed": int(rng.randint(1, 2**31 - 1)), "verbose": -9, "verb_log": 0,
                "verb_disp": 0, "CMA_stds": np.ones(d), "bounds": [0.0, 1.0], "BoundaryHandler": cma.BoundTransform,
                **_VALUE_STOPS}
        es = cma.CMAEvolutionStrategy(np.clip(mean, 0, 1), sigma0, opts)
        best, stall, patience = -np.inf, 0, cma_stall_generations(d, lam)
        while not es.stop():
            Z = es.ask()                          # inside the box; pycma maps them back by identity in tell
            f = oracle.value(lo + np.clip(np.asarray(Z), 0.0, 1.0) * width)
            ranks = np.empty(len(f)); ranks[np.argsort(-f, kind="stable")] = np.arange(len(f))
            es.tell(Z, ranks.tolist())
            stall = 0 if f.max() > best else stall + 1
            best = max(best, float(f.max()))
            step = float(es.sigma * np.sqrt(es.dC).max())
            oracle.max_step = max(oracle.max_step, step)
            if stall >= patience or step < CMA_TOL_SIDE:
                break
        oracle.restarts += 1
        lam *= 2                                  # IPOP: double the population,
        mean = rng.rand(d)                        # restart from a uniform mean


# ── Sobol argmax ────────────────────────────────────────────────────────
def sobol(oracle: Oracle, probe: Probe, rng):
    """Fresh scrambled Sobol candidates; the probe is already in the pool."""
    oracle.value(sobol_in_box(oracle.left, oracle.lo, oracle.hi, int(rng.randint(2**31 - 1))))


# ── Atlas-only solvers ──────────────────────────────────────────────────
def de(oracle: Oracle, probe: Probe, rng, pop_size: int = 50):
    """DE/rand/1/bin with jittered F and CR."""
    v = probe.values(oracle.acq.kind)
    top = np.argsort(-v, kind="stable")[:pop_size]
    pop, fit = probe.X[top].copy(), v[top].copy()
    n, d = pop.shape
    while True:
        F = 0.1 + 0.9 * rng.rand() if rng.rand() < 0.1 else 0.8
        CR = rng.rand() if rng.rand() < 0.1 else 0.9
        keys = rng.rand(n, n); np.fill_diagonal(keys, 2.0)
        a, b, c = np.argsort(keys, axis=1)[:, :3].T
        mutant = np.clip(pop[a] + F * (pop[b] - pop[c]), oracle.lo, oracle.hi)
        cross = rng.rand(n, d) < CR
        cross[np.arange(n), rng.randint(d, size=n)] = True
        trial = np.where(cross, mutant, pop)
        f = oracle.value(trial)
        win = f > fit
        pop[win], fit[win] = trial[win], f[win]


def pso(oracle: Oracle, probe: Probe, rng, pop_size: int = 40):
    """Global-best PSO with constriction coefficients; repair by projection."""
    v = probe.values(oracle.acq.kind)
    top = np.argsort(-v, kind="stable")[:pop_size]
    x, best_f = probe.X[top].copy(), v[top].copy()
    best_x, width = x.copy(), oracle.hi - oracle.lo
    vel = (rng.rand(*x.shape) - 0.5) * 0.2 * width
    while True:
        g = best_x[int(np.argmax(best_f))]
        vel = 0.7298 * vel + 1.49618 * (rng.rand(*x.shape) * (best_x - x) + rng.rand(*x.shape) * (g - x))
        y = x + vel
        x = np.clip(y, oracle.lo, oracle.hi)
        vel[y != x] = 0.0
        f = oracle.value(x)
        win = f > best_f
        best_x[win], best_f[win] = x[win], f[win]


# ── Fixed combinations ──────────────────────────────────────────────────
def memetic(oracle: Oracle, probe: Probe, rng):
    """GA until 3/4 of the budget (probe included), then L-BFGS-B from its best points."""
    with oracle.slice(oracle.left - oracle.budget // 4):
        ga(oracle, probe, rng)
    X, v = oracle.history()
    lbfgsb(oracle, probe, rng, starts=X[np.argsort(-v, kind="stable")])


def split(oracle: Oracle, probe: Probe, rng):
    """Shared probe, then an equal share of what remains to each portfolio solver."""
    for i, name in enumerate(PORTFOLIO):
        with oracle.slice(oracle.left // (len(PORTFOLIO) - i)):      # the remainder goes to the last ones
            SOLVERS[name](oracle, probe, rng)
    raise BudgetSpent


SOLVERS = {"lbfgsb": lbfgsb, "lbfgsb_coupled": lbfgsb_coupled, "ga": ga, "cmaes": cmaes, "sobol": sobol,
           "de": de, "pso": pso, "memetic": memetic, "split": split}


def run_solver(name: str, acq: Acquisition, lo, hi, probe: Probe, budget: int, seed: int,
               extra_cost: int = 0, **kw) -> Oracle:
    """Run one solver to the end of its budget and return its oracle."""
    oracle = open_oracle(acq, lo, hi, probe, budget, extra_cost)
    rng = np.random.RandomState(derive_seed(seed, name))
    try:
        SOLVERS[name](oracle, probe, rng, **kw)
    except BudgetSpent:
        pass
    return oracle


def virtual_best(acq, lo, hi, probe, budget, seed) -> Dict[str, Oracle]:
    """All four solvers at the full budget from one probe (VBS@C)."""
    return {s: run_solver(s, acq, lo, hi, probe, budget, seed) for s in PORTFOLIO}
