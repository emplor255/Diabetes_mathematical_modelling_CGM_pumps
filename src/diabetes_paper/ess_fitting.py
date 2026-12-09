"""Participant-level fitting of the proposed model with global strategies.

Decision vector (search space) ``z = [log10 kinetic (5), log10 amplitude (E),
delay_h (E)]``: kinetic parameters and meal amplitudes are searched in log10
scale (Villaverde et al. 2019, Sec. 3.4); the delay has a zero lower bound and
stays linear. The objective is the paper's weighted least squares
``sum_i w_i (G2(t_i) - G2_obs(t_i))^2 / sd^2`` over all post-meal observations.

Three strategies are provided:

* ``fit_two_stage``: the existing smooth-and-match stage 1 (differential
  evolution on the spline-smoothed median curve) followed by a single local
  least-squares refinement, i.e. the current method;
* ``fit_multistart``: multi-start of the local least-squares solver from
  uniform random points in log space (MS-LOG);
* ``fit_ess``: enhanced scatter search with the same local solver (eSS-LOG).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from .ess import ESSOptions, ess
from .estimation import (
    AMPLITUDE_BOUNDS,
    DELAY_BOUNDS,
    KINETIC_BOUNDS,
    REDUCED_KINETIC_BOUNDS,
    EventData,
    FitConfig,
    _proposed_stage1,
)
from .fast_model import simulate_glucose_batch
from .model import ModelConfig, simulate_meal

FAILED_RESIDUAL = 1e3


@dataclass
class MealFitProblem:
    """Shared kinetics over E meal events; per-event amplitude and delay."""

    times: list[np.ndarray]  # hours after the meal, per event
    glucose: list[np.ndarray]
    initial_glucose: np.ndarray
    reference_glucose: float
    weights: list[np.ndarray] | None = None
    observation_sd: float = 5.0
    model: ModelConfig = ModelConfig()
    loss: str = "linear"  # or "soft_l1" (rho(z) = 2(sqrt(1 + z) - 1)), as in fit_participant

    n_kin = 5  # number of shared kinetic parameters (searched in log10)

    def __post_init__(self) -> None:
        if self.loss not in {"linear", "soft_l1"}:
            raise ValueError("loss must be 'linear' or 'soft_l1'")
        self.n_events = len(self.times)
        self.n_var = self.n_kin + 2 * self.n_events
        length = max(len(t) for t in self.times)
        self._t = np.zeros((self.n_events, length))
        self._y = np.zeros((self.n_events, length))
        self._w = np.zeros((self.n_events, length))
        for e, (t, y) in enumerate(zip(self.times, self.glucose)):
            w = np.ones(len(t)) if self.weights is None else np.asarray(self.weights[e])
            self._t[e, : len(t)], self._t[e, len(t):] = t, t[-1]
            self._y[e, : len(t)] = y
            self._w[e, : len(t)] = w
        self._mask = self._w > 0
        self._sqrt_w = np.sqrt(self._w[self._mask]) / self.observation_sd
        self.n_obs = int(self._mask.sum())
        self.horizon = np.array([t[-1] for t in self.times], dtype=float)
        kinetic_bounds = self.kinetic_bounds()
        self.lower = np.r_[np.log10(kinetic_bounds[:, 0]),
                           np.full(self.n_events, np.log10(AMPLITUDE_BOUNDS[0])),
                           np.full(self.n_events, DELAY_BOUNDS[0])]
        self.upper = np.r_[np.log10(kinetic_bounds[:, 1]),
                           np.full(self.n_events, np.log10(AMPLITUDE_BOUNDS[1])),
                           np.full(self.n_events, DELAY_BOUNDS[1])]

    def kinetic_bounds(self) -> np.ndarray:
        return KINETIC_BOUNDS

    # --- parameter transforms -------------------------------------------------
    def decode(self, z: np.ndarray) -> np.ndarray:
        """Search-space vector(s) -> natural parameters [kinetic, amplitude, delay]."""
        z = np.atleast_2d(z)
        k = self.n_kin + self.n_events
        return np.c_[10.0 ** z[:, :k], z[:, k:]]

    def encode(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        k = self.n_kin + self.n_events
        return np.c_[np.log10(theta[:, :k]), theta[:, k:]]

    # --- model and objective ----------------------------------------------------
    def predict(self, z: np.ndarray) -> np.ndarray:
        theta = self.decode(z)
        e = self.n_events
        return simulate_glucose_batch(
            theta[:, :5], theta[:, 5:5 + e], theta[:, 5 + e:], self.initial_glucose,
            self.reference_glucose, self._t, self.model, self.horizon)

    def residuals(self, z: np.ndarray) -> np.ndarray:
        """(N, n_obs) weighted, sd-scaled residuals for N search-space vectors."""
        pred = self.predict(z)
        res = (pred[:, self._mask] - self._y[self._mask]) * self._sqrt_w
        return np.where(np.isfinite(res), res, FAILED_RESIDUAL)

    def cost(self, z: np.ndarray) -> np.ndarray:
        """Sum of rho(r^2): r^2 for 'linear', 2(sqrt(1 + r^2) - 1) for 'soft_l1'."""
        r2 = self.residuals(z) ** 2
        if self.loss == "soft_l1":
            r2 = 2.0 * (np.sqrt(1.0 + r2) - 1.0)
        return np.sum(r2, axis=1)

    def rmse(self, z: np.ndarray) -> float:
        pred = self.predict(z)[0]
        return float(np.sqrt(np.mean((pred[self._mask] - self._y[self._mask]) ** 2)))

    # --- local solver: trust-region reflective least squares --------------------
    def local_solver(self, max_nfev: int = 200, tol: float = 1e-10, fd_step: float = 1e-6):
        lower, upper = self.lower, self.upper

        def fun(z):
            return self.residuals(z[None])[0]

        def jac(z):
            step = fd_step * np.maximum(1.0, np.abs(z))
            step = np.where(z + step > upper, -step, step)  # stay inside the box
            batch = np.vstack([z, z + np.diag(step)])
            r = self.residuals(batch)
            jac.calls += 1
            return ((r[1:] - r[0]) / step[:, None]).T

        def solve(z0: np.ndarray) -> tuple[np.ndarray, float, int]:
            jac.calls = 0
            z0 = np.clip(z0, lower + 1e-12, upper - 1e-12)
            out = least_squares(fun, z0, jac=jac, bounds=(lower, upper), method="trf",
                                loss=self.loss, f_scale=1.0, x_scale="jac", ftol=tol,
                                xtol=tol, gtol=tol, max_nfev=max_nfev)
            nfev = int(out.nfev) + jac.calls * (len(z0) + 1)
            return out.x, float(2.0 * out.cost), nfev

        jac.calls = 0
        return solve


class ReducedFitProblem(MealFitProblem):
    """Two-state comparator (``model.simulate_reduced_model``) in the same form.

    Search vector: [log10 alpha, log10 clearance, log10 amplitude (E), delay_h (E)].
    """

    n_kin = 2

    def kinetic_bounds(self) -> np.ndarray:
        return REDUCED_KINETIC_BOUNDS

    def predict(self, z: np.ndarray) -> np.ndarray:
        theta = self.decode(z)
        e = self.n_events
        alpha = theta[:, 0, None, None]
        clearance = theta[:, 1, None, None]
        amp = theta[:, 2:2 + e, None]
        delay = theta[:, 2 + e:, None]
        t = self._t[None, :, :]
        g0 = self.initial_glucose[None, :, None]
        ref = self.reference_glucose
        before = ref + (g0 - ref) * np.exp(-clearance * t)
        elapsed = np.maximum(t - delay, 0.0)
        g_delay = ref + (g0 - ref) * np.exp(-clearance * delay)
        diff = alpha - clearance
        close = np.abs(diff) < 1e-7
        safe = np.where(close, 1.0, diff)
        meal = np.where(close, alpha * amp * elapsed * np.exp(-clearance * elapsed),
                        alpha * amp * (np.exp(-clearance * elapsed) - np.exp(-alpha * elapsed))
                        / safe)
        after = ref + (g_delay - ref) * np.exp(-clearance * elapsed) + meal
        return np.where(t > delay, after, before)


def _result(problem: MealFitProblem, z: np.ndarray, method: str, seed: int,
            elapsed: float, nfev: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    z = np.asarray(z, dtype=float)
    row = {
        "method": method,
        "seed": int(seed),
        "cost": float(problem.cost(z[None])[0]),
        "rmse": problem.rmse(z[None]),
        "elapsed_s": float(elapsed),
        "nfev": int(nfev),
        "theta": problem.decode(z)[0],
    }
    row.update(extra or {})
    return row


def fit_ess(problem: MealFitProblem, seed: int, options: ESSOptions | None = None,
            local_max_nfev: int = 200) -> dict[str, Any]:
    start = time.perf_counter()
    result = ess(problem.cost, problem.lower, problem.upper, options or ESSOptions(),
                 local_solver=problem.local_solver(local_max_nfev), seed=seed)
    return _result(problem, result.x, "eSS-LOG", seed, time.perf_counter() - start,
                   result.nfev, {"n_local": result.n_local, "nit": result.nit,
                                 "stop_reason": result.stop_reason,
                                 "history": result.history})


def fit_multistart(problem: MealFitProblem, seed: int, max_evals: int = 20_000,
                   max_starts: int = 1_000, max_time: float = float("inf"),
                   target: float | None = None, local_max_nfev: int = 200) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    solve = problem.local_solver(local_max_nfev)
    start = time.perf_counter()
    best_z, best_f, nfev, starts = None, np.inf, 0, 0
    history = []
    while nfev < max_evals and starts < max_starts and time.perf_counter() - start < max_time:
        z0 = problem.lower + rng.random(problem.n_var) * (problem.upper - problem.lower)
        z, f, used = solve(z0)
        nfev += used
        starts += 1
        if f < best_f:
            best_z, best_f = z, f
            history.append((nfev, time.perf_counter() - start, best_f))
        if target is not None and best_f <= target:
            break
    return _result(problem, best_z, "MS-LOG", seed, time.perf_counter() - start, nfev,
                   {"n_local": starts, "history": history})


def fit_two_stage(problem: MealFitProblem, seed: int, fit_config: FitConfig | None = None,
                  loss: str = "linear", use_prior: bool = False,
                  simulator: str = "fast") -> dict[str, Any]:
    """Current method: SME stage 1 (DE, spline) + one local least-squares stage.

    Stage 1 is the original ``_proposed_stage1`` (original adaptive simulator).
    Stage 2 keeps the original settings (linear-scale variables, ``x_scale='jac'``,
    2-point differences with ``diff_step=1e-4``, ``max_nfev``); with
    ``simulator='fast'`` its residuals and finite-difference Jacobian are computed
    by the vectorised simulator in one batch, ``'original'`` uses ``simulate_meal``.
    ``loss='soft_l1', use_prior=True`` reproduces ``fit_participant`` exactly;
    the default uses the paper's plain weighted least-squares objective.
    """

    cfg = fit_config or FitConfig()
    cfg = FitConfig(seed=int(seed), stage1_iterations=cfg.stage1_iterations,
                    stage1_popsize=cfg.stage1_popsize, stage2_max_nfev=cfg.stage2_max_nfev,
                    smoothing_sd_mg_dl=cfg.smoothing_sd_mg_dl,
                    observation_sd_mg_dl=problem.observation_sd,
                    log_prior_sd=cfg.log_prior_sd, model=problem.model)
    e = problem.n_events
    events = [EventData(event_id=f"e{k}", meal="synthetic", meal_type="synthetic",
                        times=np.asarray(problem.times[k]), glucose=np.asarray(problem.glucose[k]),
                        weights=np.ones(len(problem.times[k])) if problem.weights is None
                        else np.asarray(problem.weights[k]),
                        initial_glucose=float(problem.initial_glucose[k])) for k in range(e)]
    start = time.perf_counter()
    nfev = 0

    warm, _ = _proposed_stage1(events, problem.reference_glucose, cfg, "synthetic")
    x0 = np.r_[warm[:5], np.repeat(warm[5], e), np.repeat(warm[6], e)]
    lower = np.r_[KINETIC_BOUNDS[:, 0], np.repeat(AMPLITUDE_BOUNDS[0], e),
                  np.repeat(DELAY_BOUNDS[0], e)]
    upper = np.r_[KINETIC_BOUNDS[:, 1], np.repeat(AMPLITUDE_BOUNDS[1], e),
                  np.repeat(DELAY_BOUNDS[1], e)]
    x0 = np.clip(x0, lower, upper)

    def residual_original(x):
        nonlocal nfev
        nfev += 1
        out = []
        for k, ev in enumerate(events):
            try:
                pred = simulate_meal(ev.times, x[:5], x[5 + k], x[5 + e + k],
                                     ev.initial_glucose, problem.reference_glucose,
                                     problem.model)[:, 1]
                out.append(np.sqrt(ev.weights) * (pred - ev.glucose) / problem.observation_sd)
            except (ValueError, RuntimeError, FloatingPointError):
                out.append(np.full(len(ev.times), 1e6))
        if use_prior:
            out.append((np.log(x[:5]) - np.log(warm[:5])) / cfg.log_prior_sd)
        return np.concatenate(out)

    def residual_batch(xs):
        nonlocal nfev
        xs = np.atleast_2d(xs)
        nfev += len(xs)
        r = problem.residuals(problem.encode(xs))
        if use_prior:
            r = np.c_[r, (np.log(xs[:, :5]) - np.log(warm[:5])) / cfg.log_prior_sd]
        return r

    def jac_batch(x):
        # scipy's '2-point' rule with diff_step=1e-4, evaluated as one batch.
        h = 1e-4 * np.where(x >= 0, 1.0, -1.0) * np.maximum(1.0, np.abs(x))
        h = np.where((x + h > upper) | (x + h < lower), -h, h)
        r = residual_batch(np.vstack([x, x + np.diag(h)]))
        return ((r[1:] - r[0]) / h[:, None]).T

    if simulator == "original":
        fit = least_squares(residual_original, x0, bounds=(lower, upper), loss=loss,
                            f_scale=1.0, max_nfev=cfg.stage2_max_nfev, x_scale="jac",
                            diff_step=1e-4)
    else:
        fit = least_squares(lambda x: residual_batch(x)[0], x0, jac=jac_batch,
                            bounds=(lower, upper), loss=loss, f_scale=1.0,
                            max_nfev=cfg.stage2_max_nfev, x_scale="jac")
    x = fit.x.copy()
    x[5:] = np.clip(x[5:], lower[5:], upper[5:])
    z = problem.encode(x)[0]
    z = np.clip(z, problem.lower, problem.upper)
    label = "Two-stage (current)" if not use_prior else "Two-stage (as implemented)"
    return _result(problem, z, label, seed, time.perf_counter() - start, nfev,
                   {"warm_start": warm, "optimizer_status": int(fit.status)})
