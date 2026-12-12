"""Genetic algorithm acquisition solver (reuses the legacy GA-BO-TR operators).

Operators are copied from ``lira.legacy.phase3.GAOptimizer`` with the *same
RNG call sequence* (``np.random.RandomState(seed)``): LHS initialisation,
warm-start injection into the first rows (at most pop_init // 4), tournament
selection (size 3), SBX crossover (eta_c = 20, p_c = 0.9), polynomial mutation
(eta_m = 20, p_m = 1/d), elitism (10 %), linearly shrinking population
80 -> 20.  Boundary handling: clipping, as in the legacy code.

Documented modifications (docs M-GA-1..3):
M-GA-1  The incumbent is the best point *ever evaluated*, tracked by the oracle on
        raw acquisition values.  (Legacy compared per-batch min-max normalised
        values across generations, which with gamma = 0 always returned the best
        point of the initial population -- verified in docs/implementation_log.)
M-GA-2  Elite fitness is cached instead of re-evaluated each generation.  The
        acquisition is deterministic, so the search trajectory is unchanged;
        only the evaluation count differs.  Regression-tested against legacy.
M-GA-3  ``n_generations`` is derived from the acquisition budget (largest G whose
        total evaluation count fits), unless given explicitly.
"""
from __future__ import annotations

import numpy as np

from lira.solvers.base import AcquisitionOracle, AcquisitionSolver, register


class _LegacyGAOps:
    """Operators verbatim from the legacy GAOptimizer (bounds = (d, 2) array)."""

    def __init__(self, bounds: np.ndarray, pop_size_init: int, pop_size_final: int, n_generations: int,
                 crossover_prob: float, mutation_prob: float | None, eta_c: float, eta_m: float,
                 tournament_size: int, elitism_frac: float, rng: np.random.RandomState):
        self.bounds = bounds
        self.d = bounds.shape[0]
        self.pop_size_init = pop_size_init
        self.pop_size_final = pop_size_final
        self.n_generations = n_generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob or 1.0 / self.d
        self.eta_c, self.eta_m = eta_c, eta_m
        self.tournament_size = tournament_size
        self.elitism_frac = elitism_frac
        self.rng = rng

    def _clip(self, x):
        return np.clip(x, self.bounds[:, 0], self.bounds[:, 1])

    def pop_size(self, gen: int) -> int:
        a = gen / max(self.n_generations - 1, 1)
        return max(int((1 - a) * self.pop_size_init + a * self.pop_size_final), self.pop_size_final)

    def lhs(self, n: int) -> np.ndarray:
        cut = np.linspace(0, 1, n + 1)
        U = np.zeros((n, self.d))
        for j in range(self.d):
            u = self.rng.uniform(cut[:-1], cut[1:])
            self.rng.shuffle(u)
            U[:, j] = u
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        return lo + U * (hi - lo)

    def tournament(self, fitness: np.ndarray, k: int) -> np.ndarray:
        winners = []
        N = len(fitness)
        for _ in range(k):
            idx = self.rng.choice(N, self.tournament_size, replace=False)
            winners.append(idx[np.argmax(fitness[idx])])
        return np.asarray(winners)

    def sbx(self, p1, p2):
        c1, c2 = p1.copy(), p2.copy()
        if self.rng.rand() > self.crossover_prob:
            return c1, c2
        for j in range(self.d):
            if self.rng.rand() > 0.5:
                continue
            if abs(p1[j] - p2[j]) < 1e-10:
                continue
            y1, y2 = min(p1[j], p2[j]), max(p1[j], p2[j])
            lo, hi = self.bounds[j]
            u = self.rng.rand()
            beta = 1 + 2 * min(y1 - lo, hi - y2) / (y2 - y1 + 1e-12)
            alpha = 2 - beta ** (-(self.eta_c + 1))
            betaq = (u * alpha) ** (1 / (self.eta_c + 1)) if u <= 1 / alpha \
                else (1 / (2 - u * alpha)) ** (1 / (self.eta_c + 1))
            c1[j] = np.clip(0.5 * (y1 + y2) - 0.5 * betaq * (y2 - y1), lo, hi)
            c2[j] = np.clip(0.5 * (y1 + y2) + 0.5 * betaq * (y2 - y1), lo, hi)
        return c1, c2

    def poly_mut(self, x):
        x = x.copy()
        for j in range(self.d):
            if self.rng.rand() > self.mutation_prob:
                continue
            lo, hi = self.bounds[j]
            delta = hi - lo
            if delta < 1e-10:
                continue
            u = self.rng.rand()
            if u < 0.5:
                dq = (2 * u + (1 - 2 * u) * (1 - (x[j] - lo) / delta) ** (self.eta_m + 1)) ** (1 / (self.eta_m + 1)) - 1
            else:
                dq = 1 - (2 * (1 - u) + 2 * (u - 0.5) * (1 - (hi - x[j]) / delta) ** (self.eta_m + 1)) ** (1 / (self.eta_m + 1))
            x[j] = np.clip(x[j] + dq * delta, lo, hi)
        return x


def ga_total_evals(pop_init: int, pop_final: int, n_generations: int, elitism_frac: float) -> int:
    """Acquisition evaluations used by the GA with elite caching (M-GA-2)."""
    total = pop_init
    for gen in range(n_generations):
        a = gen / max(n_generations - 1, 1)
        T = max(int((1 - a) * pop_init + a * pop_final), pop_final)
        total += T - max(1, int(elitism_frac * T))
    return total


def generations_for_budget(budget: int, pop_init: int, pop_final: int, elitism_frac: float, g_max: int = 100000) -> int:
    best = 0
    for G in range(1, g_max):
        if ga_total_evals(pop_init, pop_final, G, elitism_frac) <= budget:
            best = G
        elif G > best + 5:
            break
    return best


@register
class GeneticSolver(AcquisitionSolver):
    """Parameters (legacy defaults): pop_size_init=80, pop_size_final=20,
    n_generations=None (budget-derived), crossover_prob=0.9, mutation_prob=None (1/d),
    eta_c=20, eta_m=20, tournament_size=3, elitism_frac=0.1,
    n_warm=None (pop_init // 4, legacy), warm_from_history=True."""

    name = "ga"

    def _run(self, oracle: AcquisitionOracle, initial_points, rng, seed, conv, diag) -> str:
        p = self.params
        pop_init = int(p.get("pop_size_init", 80))
        pop_final = int(p.get("pop_size_final", 20))
        elit = float(p.get("elitism_frac", 0.1))
        ga_seed = int(seed) if seed is not None else int(rng.integers(2**31 - 1))
        bounds = np.column_stack([oracle.lower, oracle.upper])

        # warm-start pool: already-evaluated history (free) first, then candidate initial points
        n_warm_max = int(p.get("n_warm") or pop_init // 4)
        warm_X, warm_v = (oracle.top_k(n_warm_max) if p.get("warm_from_history", True)
                          else (np.zeros((0, oracle.dim)), np.zeros(0)))
        if initial_points is not None and len(initial_points) and len(warm_X) < n_warm_max:
            extra = np.clip(np.asarray(initial_points, dtype=float), oracle.lower, oracle.upper)[: n_warm_max - len(warm_X)]
            warm_X = np.vstack([warm_X, extra])
            warm_v = np.concatenate([warm_v, np.full(len(extra), np.nan)])  # nan = needs evaluation

        budget_here = oracle.affordable()
        n_known = int(np.isfinite(warm_v).sum())
        G = p.get("n_generations")
        G = int(G) if G is not None else generations_for_budget(budget_here + n_known, pop_init, pop_final, elit)
        ops = _LegacyGAOps(bounds, pop_init, pop_final, max(G, 1), float(p.get("crossover_prob", 0.9)),
                           p.get("mutation_prob"), float(p.get("eta_c", 20.0)), float(p.get("eta_m", 20.0)),
                           int(p.get("tournament_size", 3)), elit, np.random.RandomState(ga_seed))
        diag.update(n_generations_planned=G, ga_seed=ga_seed, n_warm=len(warm_X), n_warm_known=n_known)

        pop = ops.lhs(pop_init)
        fit = np.full(pop_init, np.nan)
        if len(warm_X):
            n = min(len(warm_X), pop_init // 4) if p.get("n_warm") is None else min(len(warm_X), pop_init)
            pop[:n] = ops._clip(warm_X[:n])
            fit[:n] = warm_v[:n]
        need_idx = np.nonzero(np.isnan(fit))[0]
        k0 = min(len(need_idx), oracle.affordable())
        if k0 < len(need_idx):  # budget smaller than the initial population: evaluate what we can, stop
            if k0 > 0:
                oracle.evaluate(pop[need_idx[:k0]])
            conv.update(generations=0, partial_initial_population=int(k0))
            return "budget_exhausted"
        fit[need_idx] = oracle.evaluate(pop[need_idx])
        gen_done = 0
        for gen in range(G):
            T = ops.pop_size(gen)
            n_elite = max(1, int(ops.elitism_frac * T))
            order = np.argsort(fit)[::-1][:n_elite]
            elite, elite_fit = pop[order], fit[order]
            n_off = T - n_elite
            pidx = ops.tournament(fit, n_off)
            offspring = []
            for i in range(0, n_off - 1, 2):
                p1 = pop[pidx[i]]
                p2 = pop[pidx[i + 1] if i + 1 < n_off else pidx[0]]
                c1, c2 = ops.sbx(p1, p2)
                offspring.append(ops.poly_mut(c1))
                offspring.append(ops.poly_mut(c2))
            if len(offspring) < n_off:
                offspring.append(ops.poly_mut(pop[pidx[-1]]))
            off = np.asarray(offspring[:n_off])
            k = min(len(off), oracle.affordable())
            if k < len(off):  # partial final generation, then stop
                if k > 0:
                    oracle.evaluate(off[:k])
                conv.update(generations=gen_done, partial_last_generation=k)
                return "budget_exhausted"
            off_fit = oracle.evaluate(off)
            pop = np.vstack([elite, off])
            fit = np.concatenate([elite_fit, off_fit])
            gen_done += 1
        conv.update(generations=gen_done, final_pop_fitness_spread=float(np.nanmax(fit) - np.nanmin(fit))
                    if np.all(np.isfinite(fit)) else None)
        return "converged" if oracle.affordable() > 0 else "budget_exhausted"
