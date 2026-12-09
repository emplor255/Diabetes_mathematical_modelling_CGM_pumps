"""Enhanced scatter search (eSS) for bound-constrained minimisation.

Implements the hybrid global-local metaheuristic of Egea, Marti and Banga
(2010, Comput. Oper. Res. 37:315) as used in MEIGO and benchmarked by
Villaverde et al. (2019, Bioinformatics 35:830):

* a diverse initial set (Latin hypercube, ``ndiverse = 10 n``) from which a
  reference set (RefSet) of ``b`` members is built: half the best solutions, half
  chosen to maximise distance to the members already selected;
* hyper-rectangle combinations of every RefSet pair, biased towards the better
  member in proportion to their rank distance;
* the "go-beyond" intensification along improving parent-to-child directions;
* one-to-one replacement (a member is only replaced by its own better child),
  which keeps the RefSet diverse, and restarting members stuck for ``nstuck``
  iterations;
* periodic local searches from RefSet members chosen by a quality/diversity
  balance score, plus a final local refinement of the incumbent.

The optimiser works on whatever coordinates it is given; parameter-estimation
callers should pass log-transformed parameters (the "LOG" variants that perform
best in the benchmark).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

BatchObjective = Callable[[np.ndarray], np.ndarray]
LocalSolver = Callable[[np.ndarray], tuple[np.ndarray, float, int]]


@dataclass
class ESSOptions:
    max_evals: int = 20_000
    max_time: float = float("inf")
    max_iter: int = 1_000
    refset_size: int | None = None
    ndiverse: int | None = None
    local_n1: int = 1  # iterations before the first local search
    local_n2: int = 10  # iterations between subsequent local searches
    local_balance: float = 0.5  # 0: pure quality, 1: pure diversity
    local_finish: bool = True
    nstuck: int = 20
    go_beyond: bool = True
    max_go_beyond: int = 20
    stall_iter: int = 60  # stop after this many iterations without improvement
    stall_rtol: float = 1e-9
    target: float | None = None  # value to reach: stop once best <= target


@dataclass
class ESSResult:
    x: np.ndarray
    fun: float
    nfev: int
    nit: int
    n_local: int
    elapsed: float
    stop_reason: str
    history: list[tuple[int, float, float]] = field(default_factory=list)
    local_solutions: list[np.ndarray] = field(default_factory=list)


def default_refset_size(nvar: int) -> int:
    # MEIGO: positive root of b^2 - b - 10 n = 0, rounded up to an even number.
    b = int(np.ceil((1.0 + np.sqrt(1.0 + 40.0 * nvar)) / 2.0))
    return b + (b % 2)


def _latin_hypercube(n: int, lower: np.ndarray, upper: np.ndarray,
                     rng: np.random.Generator) -> np.ndarray:
    d = len(lower)
    cut = (np.arange(n)[:, None] + rng.random((n, d))) / n
    for j in range(d):
        cut[:, j] = cut[rng.permutation(n), j]
    return lower + cut * (upper - lower)


class _Counter:
    def __init__(self, fun: BatchObjective, options: ESSOptions, start: float):
        self.fun = fun
        self.options = options
        self.start = start
        self.nfev = 0
        self.best_f = np.inf
        self.best_x: np.ndarray | None = None
        self.history: list[tuple[int, float, float]] = []

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        f = np.asarray(self.fun(x), dtype=float).reshape(-1)
        f = np.where(np.isfinite(f), f, np.inf)
        self.nfev += len(f)
        self.record(x, f)
        return f

    def record(self, x: np.ndarray, f: np.ndarray) -> None:
        i = int(np.argmin(f))
        if f[i] < self.best_f:
            self.best_f = float(f[i])
            self.best_x = np.array(x[i], dtype=float)
            self.history.append((self.nfev, time.perf_counter() - self.start, self.best_f))

    def exhausted(self) -> str | None:
        if self.nfev >= self.options.max_evals:
            return "max_evals"
        if time.perf_counter() - self.start >= self.options.max_time:
            return "max_time"
        if self.options.target is not None and self.best_f <= self.options.target:
            return "target"
        return None


def ess(
    objective: BatchObjective,
    lower: np.ndarray,
    upper: np.ndarray,
    options: ESSOptions | None = None,
    local_solver: LocalSolver | None = None,
    seed: int | None = None,
    initial_points: np.ndarray | None = None,
) -> ESSResult:
    """Minimise ``objective`` (maps an (N, n) array to N values) within bounds.

    ``local_solver(x0)`` must return ``(x, f, nfev)``; its evaluations count
    towards ``max_evals``. ``initial_points`` (as MEIGO's ``x_0``) are user-supplied
    starting solutions: each is refined once by the local solver before the
    search and the results are forced into the initial RefSet.
    """

    opts = options or ESSOptions()
    rng = np.random.default_rng(seed)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    nvar = len(lower)
    width = upper - lower
    start = time.perf_counter()
    evaluate = _Counter(objective, opts, start)
    b = opts.refset_size or default_refset_size(nvar)
    ndiverse = opts.ndiverse or 10 * nvar
    local_solutions: list[np.ndarray] = []
    n_local = 0

    def norm(x: np.ndarray) -> np.ndarray:
        return (x - lower) / width

    def run_local(x0: np.ndarray) -> tuple[np.ndarray, float]:
        nonlocal n_local
        x, f, nfev = local_solver(np.clip(x0, lower, upper))
        evaluate.nfev += int(nfev)
        x = np.clip(np.asarray(x, dtype=float), lower, upper)
        evaluate.record(x[None], np.array([f]))
        local_solutions.append(x.copy())
        n_local += 1
        return x, float(f)

    # --- initial diverse set and RefSet -------------------------------------
    diverse = _latin_hypercube(ndiverse, lower, upper, rng)
    f_div = evaluate(diverse)
    forced: list[int] = []
    if initial_points is not None:
        for x0 in np.atleast_2d(np.asarray(initial_points, dtype=float)):
            x0 = np.clip(x0, lower, upper)
            if local_solver is not None:
                x0, f0 = run_local(x0)
            else:
                f0 = float(evaluate(x0[None])[0])
            diverse = np.vstack([diverse, x0])
            f_div = np.r_[f_div, f0]
            forced.append(len(diverse) - 1)
    order = np.argsort(f_div)
    chosen = list(forced[:b]) + [i for i in order if i not in forced][: max(0, b // 2 - len(forced))]
    order = np.array([i for i in order if i not in chosen])
    remaining = [i for i in order if np.isfinite(f_div[i])]
    remaining = remaining or list(order)
    while len(chosen) < b and remaining:
        dist = np.min(np.linalg.norm(norm(diverse[remaining])[:, None, :]
                                     - norm(diverse[chosen])[None, :, :], axis=2), axis=1)
        chosen.append(remaining.pop(int(np.argmax(dist))))
    refset = diverse[chosen].copy()
    ref_f = f_div[chosen].copy()
    stuck = np.zeros(len(refset), dtype=int)
    refined = np.zeros(len(refset), dtype=bool)  # already used as a local start
    refined[:len(forced[:b])] = local_solver is not None  # user points were refined
    b = len(refset)

    stop_reason = evaluate.exhausted()
    nit = 0
    last_local_iter = -opts.local_n2 + opts.local_n1  # first local after n1 iterations
    best_seen = evaluate.best_f
    stall = 0

    while stop_reason is None and nit < opts.max_iter:
        nit += 1
        order = np.argsort(ref_f)
        refset, ref_f = refset[order], ref_f[order]
        stuck, refined = stuck[order], refined[order]

        # --- hyper-rectangle combinations: b-1 children for each member ------
        ii, jj = np.where(~np.eye(b, dtype=bool))
        d = (refset[jj] - refset[ii]) / 2.0
        alpha = np.where(ii < jj, 1.0, -1.0)[:, None]  # +1: parent i ranks better
        beta = ((np.abs(jj - ii) - 1) / max(b - 2, 1))[:, None]
        c1 = refset[ii] - d * (1.0 + alpha * beta)
        c2 = refset[ii] + d * (1.0 - alpha * beta)
        children = c1 + (c2 - c1) * rng.random(c1.shape)
        children = np.clip(children, lower, upper)
        f_children = evaluate(children)

        best_child = np.full(b, -1)
        best_child_f = np.full(b, np.inf)
        for k, i in enumerate(ii):
            if f_children[k] < best_child_f[i]:
                best_child_f[i], best_child[i] = f_children[k], k
        improved = best_child_f < ref_f
        cand_x = refset.copy()
        cand_f = ref_f.copy()
        cand_x[improved] = children[best_child[improved]]
        cand_f[improved] = best_child_f[improved]

        # --- go-beyond: keep extrapolating along improving directions --------
        if opts.go_beyond and improved.any():
            active = np.flatnonzero(improved)
            parent = refset[active].copy()
            child = cand_x[active].copy()
            child_f = cand_f[active].copy()
            lam = np.ones(len(active))
            gains = np.zeros(len(active), dtype=int)
            for _ in range(opts.max_go_beyond):
                if len(active) == 0 or evaluate.exhausted():
                    break
                step = (child - parent) / lam[:, None]
                new = np.clip(child + step * rng.random(child.shape), lower, upper)
                f_new = evaluate(new)
                better = f_new < child_f
                parent[better], child[better] = child[better], new[better]
                child_f[better] = f_new[better]
                gains[better] += 1
                double = better & (gains >= 2)
                lam[double] /= 2.0  # two consecutive gains: enlarge the step
                gains[double] = 0
                cand_x[active[better]] = new[better]
                cand_f[active[better]] = f_new[better]
                keep = better
                active, parent, child = active[keep], parent[keep], child[keep]
                child_f, lam, gains = child_f[keep], lam[keep], gains[keep]

        # --- one-to-one replacement and stagnation handling ------------------
        changed = cand_f < ref_f
        refset[changed], ref_f[changed] = cand_x[changed], cand_f[changed]
        refined[changed] = False
        stuck[changed] = 0
        stuck[~changed] += 1
        restart = np.flatnonzero(stuck > opts.nstuck)
        restart = restart[restart != int(np.argmin(ref_f))]  # never drop the incumbent
        if len(restart):
            fresh = lower + rng.random((len(restart), nvar)) * width
            refset[restart], ref_f[restart] = fresh, evaluate(fresh)
            stuck[restart], refined[restart] = 0, False

        # --- local search from a quality/diversity-balanced member ------------
        if (local_solver is not None and nit - last_local_iter >= opts.local_n2
                and evaluate.exhausted() is None):
            pool = np.flatnonzero(~refined & np.isfinite(ref_f))
            if len(pool):
                quality = np.argsort(np.argsort(ref_f[pool]))
                if local_solutions:
                    prev = norm(np.array(local_solutions))
                    dist = np.min(np.linalg.norm(norm(refset[pool])[:, None, :]
                                                 - prev[None, :, :], axis=2), axis=1)
                    diversity = np.argsort(np.argsort(-dist))
                else:
                    diversity = np.zeros(len(pool))
                score = (1 - opts.local_balance) * quality + opts.local_balance * diversity
                pick = pool[int(np.argmin(score))]
                x_loc, f_loc = run_local(refset[pick])
                refined[pick] = True
                if f_loc < ref_f[pick]:
                    refset[pick], ref_f[pick], stuck[pick] = x_loc, f_loc, 0
                last_local_iter = nit

        # --- termination ------------------------------------------------------
        if evaluate.best_f < best_seen - opts.stall_rtol * max(abs(best_seen), 1e-300):
            best_seen, stall = evaluate.best_f, 0
        else:
            stall += 1
        stop_reason = evaluate.exhausted()
        if stop_reason is None and stall >= opts.stall_iter:
            stop_reason = "stall"

    if stop_reason is None:
        stop_reason = "max_iter"
    if local_solver is not None and opts.local_finish and evaluate.best_x is not None:
        if not any(np.allclose(evaluate.best_x, s) for s in local_solutions[-1:]):
            run_local(evaluate.best_x)
    return ESSResult(
        x=np.array(evaluate.best_x, dtype=float),
        fun=float(evaluate.best_f),
        nfev=int(evaluate.nfev),
        nit=nit,
        n_local=n_local,
        elapsed=time.perf_counter() - start,
        stop_reason=stop_reason,
        history=evaluate.history,
        local_solutions=local_solutions,
    )
