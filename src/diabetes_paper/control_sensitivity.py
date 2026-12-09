"""Local sensitivity of the optimal total dose to model parameters.

The total dose is D(theta) = integral_0^T u*(s; theta) ds, where u* minimises the
paper objective J[u] = int_0^T (t/T)(G - 70)(G - 110) + u^2 dt for the fitted model
with parameters theta (``control.optimize_participant_control``: 15-min
piecewise-constant u in [0, 10], T = 2.5 h, meal at the median amplitude and
delay, start at the no-meal equilibrium). Because u* is piecewise constant,
D = sum_b u*_b * 0.25 h exactly.

D depends on theta only through the re-optimised control, so each derivative
needs a new optimal control: D(theta_k (1 +/- h)) is computed by re-solving the
control problem from the baseline optimum with tight tolerances, and

    S_k = (theta_k / D) dD/dtheta_k ~ [D(+h) - D(-h)] / (2 h D)

is the elasticity: the % change in total dose per 1% change in theta_k.

Two conventions for beta2:
* ``independent`` (paper model 6.1): alpha, beta0, beta1, beta2, gamma, delta and
  K vary one at a time, everything else fixed; the start state stays the
  equilibrium insulin at the reference glucose.
* ``derived`` (fitting convention): beta2 is re-derived from the no-meal
  equilibrium at the reference glucose after every perturbation, so it moves
  with beta0, beta1, gamma, delta, K and the reference glucose.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize

from .control import ControlConfig, _rk4_step, paper_objective
from .model import ModelConfig, derive_beta2, proposed_rhs, quick_insulin_equilibrium

KINETIC = ("alpha", "beta0", "beta1", "gamma", "delta")
INDEPENDENT_PARAMETERS = ("alpha", "beta0", "beta1", "beta2", "gamma", "delta", "K")
DERIVED_PARAMETERS = ("alpha", "beta0", "beta1", "gamma", "delta", "K")
SCENARIO_INPUTS = ("meal_amplitude", "delay_h", "reference_glucose")


@dataclass(frozen=True)
class DoseProblem:
    """Everything the optimal-control problem of one participant depends on."""

    alpha: float
    beta0: float
    beta1: float
    beta2: float
    gamma: float
    delta: float
    K: float
    meal_amplitude: float
    delay_h: float
    reference_glucose: float
    basal_insulin: float = 1.0

    @classmethod
    def from_participant(cls, row, model: ModelConfig | None = None) -> "DoseProblem":
        model = model or ModelConfig()
        kinetic = [float(row[k]) for k in KINETIC]
        reference = float(row["reference_glucose"])
        return cls(*kinetic[:3], derive_beta2(kinetic, reference, model), *kinetic[3:],
                   K=model.k_half_mg_dl, meal_amplitude=float(row["median_meal_amplitude"]),
                   delay_h=float(row["median_absorption_delay_min"]) / 60.0,
                   reference_glucose=reference, basal_insulin=model.basal_insulin)

    def with_beta2_derived(self) -> "DoseProblem":
        model = ModelConfig(k_half_mg_dl=self.K, basal_insulin=self.basal_insulin)
        kinetic = [self.alpha, self.beta0, self.beta1, self.gamma, self.delta]
        return replace(self, beta2=derive_beta2(kinetic, self.reference_glucose, model))


def simulate(problem: DoseProblem, controls: np.ndarray, cfg: ControlConfig | None = None):
    """``control.simulate_piecewise_control`` with every quantity explicit
    (beta2 and K as given). Identical to it when beta2 is the derived value."""
    cfg = cfg or ControlConfig()
    model = ModelConfig(k_half_mg_dl=problem.K, basal_insulin=problem.basal_insulin)
    kinetic = np.array([problem.alpha, problem.beta0, problem.beta1, problem.gamma,
                        problem.delta])
    step = cfg.integration_step_minutes / 60.0
    times = np.arange(0.0, cfg.horizon_hours + step / 2.0, step)
    controls = np.asarray(controls, dtype=float)
    quick0 = quick_insulin_equilibrium(problem.reference_glucose, kinetic, model)
    state = np.array([0.0, problem.reference_glucose, quick0], dtype=float)
    states = np.empty((len(times), 3))
    states[0] = state
    applied = np.empty(len(times))

    def control_at(time: float) -> float:
        index = min(int(time * 60.0 // cfg.control_bin_minutes), len(controls) - 1)
        return float(np.clip(controls[index], 0.0, cfg.max_control_intensity))

    meal_added = problem.delay_h <= 1e-12
    if meal_added:
        state[0] += problem.meal_amplitude
    for index, time in enumerate(times[:-1]):
        if not meal_added and time + step / 2.0 >= problem.delay_h:
            state[0] += problem.meal_amplitude
            meal_added = True
        applied[index] = control_at(time)

        def rhs(t, y):
            return proposed_rhs(t, y, kinetic, problem.beta2, model, control_at(t))

        state = _rk4_step(rhs, time, state, step)
        states[index + 1] = state
    applied[-1] = control_at(times[-1])
    return times, states, applied


def objective(problem: DoseProblem, controls: np.ndarray, cfg: ControlConfig) -> float:
    times, states, applied = simulate(problem, controls, cfg)
    return paper_objective(times, states[:, 1], applied, ModelConfig(), cfg)


def total_dose(controls: np.ndarray, cfg: ControlConfig | None = None) -> float:
    """D = integral of the piecewise-constant u over [0, T] (model intensity x h)."""
    cfg = cfg or ControlConfig()
    controls = np.clip(np.asarray(controls, dtype=float), 0.0, cfg.max_control_intensity)
    widths = np.diff(np.minimum(np.arange(len(controls) + 1) * cfg.control_bin_minutes,
                                cfg.horizon_hours * 60.0)) / 60.0
    return float(np.sum(controls * widths))


def optimal_controls(problem: DoseProblem, starts: list[np.ndarray],
                     cfg: ControlConfig | None = None, fd_step: float = 1e-6):
    """Tightly converged L-BFGS-B with a central-difference gradient; best of starts."""
    cfg = cfg or ControlConfig()
    bounds = [(0.0, cfg.max_control_intensity)] * len(starts[0])

    def fun(u):
        return objective(problem, u, cfg)

    def grad(u):
        g = np.empty_like(u)
        for j in range(len(u)):
            hi, lo = u.copy(), u.copy()
            up = min(u[j] + fd_step, cfg.max_control_intensity)
            down = max(u[j] - fd_step, 0.0)
            hi[j], lo[j] = up, down
            g[j] = (fun(hi) - fun(lo)) / (up - down)
        return g

    best = None
    for start in starts:
        result = minimize(fun, np.clip(start, 0.0, cfg.max_control_intensity), jac=grad,
                          method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-9})
        if best is None or result.fun < best.fun:
            best = result
    return np.clip(best.x, 0.0, cfg.max_control_intensity), float(best.fun), best


def perturbed(problem: DoseProblem, name: str, factor: float, convention: str) -> DoseProblem:
    new = replace(problem, **{name: getattr(problem, name) * factor})
    return new.with_beta2_derived() if convention == "derived" else new


# The simulator adds the meal on the 1-min integration grid, so D is a step
# function of the delay: a relative step of 1% (well under a minute) returns 0.
# The delay therefore uses absolute steps (hours) spanning several grid points.
ABSOLUTE_STEPS = {"delay_h": (5.0 / 60.0, 2.5 / 60.0)}


def dose_sensitivity(problem: DoseProblem, names, convention: str, baseline_u: np.ndarray,
                     steps=(0.01, 0.005), cfg: ControlConfig | None = None,
                     absolute_steps: dict | None = None):
    """Elasticities of the optimal total dose, one row per parameter.

    ``steps`` are relative; ``absolute_steps`` overrides them per parameter.
    Columns ``*_1`` use the first (main) step, ``*_2`` the second (check).
    """
    cfg = cfg or ControlConfig()
    absolute_steps = ABSOLUTE_STEPS if absolute_steps is None else absolute_steps
    d0 = total_dose(baseline_u, cfg)
    rows = []
    for name in names:
        value = getattr(problem, name)
        rel_steps = ([a / value for a in absolute_steps[name]] if name in absolute_steps
                     else list(steps))
        row = {"parameter": name, "convention": convention, "value": value,
               "dose_baseline": d0}
        for i, h in enumerate(rel_steps, start=1):
            doses, ok = {}, True
            for sign in (+1, -1):
                u, _, res = optimal_controls(perturbed(problem, name, 1 + sign * h, convention),
                                             [baseline_u], cfg)
                doses[sign] = total_dose(u, cfg)
                ok &= bool(res.success)
            row[f"rel_step_{i}"] = h
            row[f"dose_plus_{i}"] = doses[+1]
            row[f"dose_minus_{i}"] = doses[-1]
            row[f"elasticity_{i}"] = (doses[+1] - doses[-1]) / (2 * h * d0) if d0 > 0 else np.nan
            row[f"optimizer_success_{i}"] = ok
        row["dD_dtheta"] = (row["dose_plus_1"] - row["dose_minus_1"]) / (2 * rel_steps[0] * value)
        rows.append(row)
    return rows
