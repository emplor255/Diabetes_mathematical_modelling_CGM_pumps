"""Vectorised fixed-grid simulator of the proposed meal model.

It reproduces :func:`diabetes_paper.model.simulate_meal` (same equations, same
derived beta2, same equilibrium initial quick insulin, same impulse meal at the
absorption delay) but evaluates many candidate parameter vectors and many meal
events in one NumPy call. This matters for population-based global optimisers
such as enhanced scatter search, which evaluate tens of candidates at a time.

Two features make the output a *smooth* function of the parameters, which in turn
makes finite-difference Jacobians reliable (an adaptive solver's step-size
changes put noise into finite differences):

* digestive glucose has the exact solution ``G1(t) = A exp(-alpha (t - tau))``
  after the delay, so only (G2, I) are integrated;
* each candidate is integrated on its own scaled grid, ``[0, tau]`` with
  ``n_pre`` RK4 steps and ``[tau, T]`` with ``n_post`` steps, so the meal
  discontinuity always falls on a grid node; observations are read with cubic
  Hermite interpolation.

The step count is chosen per candidate from an upper bound on the glucose
clearance rate (stiffness) and is a deterministic function of that candidate
alone, so a candidate's simulated value never depends on which batch it is in.
"""

from __future__ import annotations

import numpy as np

from .model import ModelConfig

BASE_POST_STEPS = 96
MAX_LEVEL = 5
STEP_STIFFNESS = 0.5  # target h * lambda_max for RK4


def _stiffness_level(params: np.ndarray, initial_glucose: np.ndarray,
                     reference_glucose: float, horizon: float, cfg: ModelConfig) -> np.ndarray:
    beta0, beta1, gamma, delta = params[:, 1], params[:, 2], params[:, 3], params[:, 4]
    quick_max = gamma / delta  # saturation <= 1 bounds every reachable quick-insulin level
    lam = beta0 + beta1 * (cfg.basal_insulin + quick_max) + delta
    h_needed = STEP_STIFFNESS / np.maximum(lam, 1e-12)
    steps_needed = horizon / h_needed
    level = np.ceil(np.log2(np.maximum(steps_needed / BASE_POST_STEPS, 1.0)))
    return np.clip(level, 0, MAX_LEVEL).astype(int)


def _hermite(nodes_y: np.ndarray, nodes_f: np.ndarray, position: np.ndarray,
             step: np.ndarray, n_steps: int) -> np.ndarray:
    """Cubic Hermite read-out. nodes_*: (n+1, N, E); position: (N, E, L) in steps."""

    k = np.clip(np.floor(position), 0, n_steps - 1).astype(int)
    theta = position - k
    y = np.moveaxis(nodes_y, 0, -1)  # (N, E, n+1)
    f = np.moveaxis(nodes_f, 0, -1)
    y0 = np.take_along_axis(y, k, axis=-1)
    y1 = np.take_along_axis(y, k + 1, axis=-1)
    f0 = np.take_along_axis(f, k, axis=-1)
    f1 = np.take_along_axis(f, k + 1, axis=-1)
    t2 = theta * theta
    t3 = t2 * theta
    h = step[..., None]
    return ((2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + theta) * h * f0
            + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * h * f1)


def _simulate_level(params, amplitudes, delays, initial_glucose, reference_glucose,
                    obs_times, horizon, cfg, n_post, n_pre):
    n_cand = params.shape[0]
    alpha, beta0, beta1, gamma, delta = (params[:, i:i + 1] for i in range(5))
    k2 = cfg.k_half_mg_dl ** 2
    basal = cfg.basal_insulin
    g_ref = float(reference_glucose)
    sat_ref = g_ref ** 2 / (k2 + g_ref ** 2)
    total_ref = basal + gamma * sat_ref / delta
    beta2 = (beta0 + beta1 * total_ref) * g_ref * (1.0 + total_ref)  # (N, 1)

    g0 = np.broadcast_to(initial_glucose[None, :], amplitudes.shape).astype(float)
    i0 = gamma * g0 ** 2 / (k2 + g0 ** 2) / delta
    tau = np.minimum(delays, horizon[None, :])
    amp = amplitudes

    def rhs(g, ins, forcing):
        total = basal + np.maximum(ins, 0.0)
        dg = forcing - (beta0 + beta1 * total) * g + beta2 / (1.0 + total)
        di = gamma * g * g / (k2 + g * g) - delta * ins
        return dg, di

    def integrate(g, ins, step, n_steps, forcing_fn):
        ys_g = np.empty((n_steps + 1, n_cand, g.shape[1]))
        ys_i = np.empty_like(ys_g)
        fs_g = np.empty_like(ys_g)
        fs_i = np.empty_like(ys_g)
        half = 0.5 * step
        for k in range(n_steps):
            s = k * step
            u0 = forcing_fn(s)
            uh = forcing_fn(s + half)
            u1 = forcing_fn(s + step)
            k1g, k1i = rhs(g, ins, u0)
            ys_g[k], ys_i[k], fs_g[k], fs_i[k] = g, ins, k1g, k1i
            k2g, k2i = rhs(g + half * k1g, ins + half * k1i, uh)
            k3g, k3i = rhs(g + half * k2g, ins + half * k2i, uh)
            k4g, k4i = rhs(g + step * k3g, ins + step * k3i, u1)
            g = g + step / 6.0 * (k1g + 2 * k2g + 2 * k3g + k4g)
            ins = ins + step / 6.0 * (k1i + 2 * k2i + 2 * k3i + k4i)
        fg, fi = rhs(g, ins, forcing_fn(n_steps * step))
        ys_g[n_steps], ys_i[n_steps], fs_g[n_steps], fs_i[n_steps] = g, ins, fg, fi
        return ys_g, ys_i, fs_g, fs_i, g, ins

    zero = np.zeros_like(amp)
    h_pre = tau / n_pre
    pre_g, _, pre_fg, _, g_tau, i_tau = integrate(g0, i0, h_pre, n_pre, lambda s: zero)
    h_post = (horizon[None, :] - tau) / n_post
    rate = alpha * amp
    post_g, _, post_fg, _, _, _ = integrate(
        g_tau, i_tau, h_post, n_post, lambda s: rate * np.exp(-alpha * s))

    t = obs_times[None, :, :]  # (1, E, L)
    tau3 = tau[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        pos_pre = np.where(h_pre[..., None] > 0, t / h_pre[..., None], 0.0)
        pos_post = np.where(h_post[..., None] > 0, (t - tau3) / h_post[..., None], 0.0)
    pos_pre = np.clip(pos_pre, 0.0, n_pre)
    pos_post = np.clip(pos_post, 0.0, n_post)
    before = _hermite(pre_g, pre_fg, pos_pre, h_pre, n_pre)
    after = _hermite(post_g, post_fg, pos_post, h_post, n_post)
    return np.where(t <= tau3 + 1e-10, before, after)


def simulate_glucose_batch(
    params: np.ndarray,
    amplitudes: np.ndarray,
    delays: np.ndarray,
    initial_glucose: np.ndarray,
    reference_glucose: float,
    obs_times: np.ndarray,
    config: ModelConfig | None = None,
    horizon: np.ndarray | None = None,
) -> np.ndarray:
    """Blood glucose G2 for N candidates and E events.

    params: (N, 5) kinetic parameters (alpha, beta0, beta1, gamma, delta).
    amplitudes, delays: (N, E) meal amplitude and absorption delay (hours).
    initial_glucose: (E,) glucose at meal time; reference_glucose: equilibrium
    glucose used to derive beta2.
    obs_times: (E, L) non-negative observation times in hours (pad short events
    with any value inside the horizon and mask the residuals).
    horizon: (E,) integration end per event; defaults to the row maximum of
    obs_times. Returns (N, E, L).
    """

    cfg = config or ModelConfig()
    params = np.atleast_2d(np.asarray(params, dtype=float))
    amplitudes = np.atleast_2d(np.asarray(amplitudes, dtype=float))
    delays = np.atleast_2d(np.asarray(delays, dtype=float))
    initial_glucose = np.asarray(initial_glucose, dtype=float).reshape(-1)
    obs_times = np.atleast_2d(np.asarray(obs_times, dtype=float))
    horizon = (obs_times.max(axis=1) if horizon is None
               else np.asarray(horizon, dtype=float).reshape(-1))
    n_cand = params.shape[0]
    levels = _stiffness_level(params, initial_glucose, reference_glucose,
                              float(horizon.max()), cfg)
    out = np.empty((n_cand, obs_times.shape[0], obs_times.shape[1]))
    for level in np.unique(levels):
        rows = np.flatnonzero(levels == level)
        n_post = BASE_POST_STEPS * 2 ** int(level)
        n_pre = max(16, n_post // 4)
        out[rows] = _simulate_level(params[rows], amplitudes[rows], delays[rows],
                                    initial_glucose, reference_glucose, obs_times,
                                    horizon, cfg, n_post, n_pre)
    return out
