"""Participant-level fitting with enhanced scatter search (eSS-LOG).

Drop-in alternative to :func:`estimation.fit_all_participants`: the same data
preparation (``_events_from_frame``), the same objective (weighted residuals
scaled by ``observation_sd_mg_dl`` with soft-L1 loss, as in ``fit_participant``)
and the same output tables, so every downstream table and figure is produced by
the unchanged reporting code. What changes:

* the smooth-and-match stage 1 and the single local stage 2 are replaced by
  one eSS run over all participant unknowns ``[log10 kinetic, log10 amplitude,
  delay]`` with a trust-region least-squares local solver;
* the weak log-prior towards the stage-1 warm start is dropped (there is no
  warm start);
* the reduced two-state comparator is fitted with eSS as well, so both models
  get the same search effort.

Predictions and metrics are recomputed with the original ``simulate_meal`` and
``simulate_reduced_model`` so they are directly comparable with the two-stage
outputs. ``stage1_mse`` is reported as NaN.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from .ess import ESSOptions, ess
from .ess_fitting import MealFitProblem, ReducedFitProblem
from .estimation import (
    KINETIC_BOUNDS,
    FitConfig,
    _events_from_frame,
    _information_criteria,
    _normalized_condition_number,
    _proposed_stage1,
    _reduced_stage1,
    _stable_seed,
)
from .model import ModelConfig, derive_beta2, simulate_meal, simulate_reduced_model


@dataclass(frozen=True)
class ESSFitConfig:
    evals_per_variable: int = 1000  # eSS budget = max(min_evals, this * n_var)
    min_evals: int = 6000
    local_max_nfev: int = 200
    loss: str = "soft_l1"
    restarts: int = 1  # independent eSS runs per model; the lowest objective is kept
    sme_seed: bool = False  # one extra eSS run with the paper's stage-1 point as x_0


def _problem_kwargs(events, reference_glucose, config: FitConfig, loss: str) -> dict:
    return dict(times=[e.times for e in events], glucose=[e.glucose for e in events],
                initial_glucose=np.array([e.initial_glucose for e in events]),
                reference_glucose=reference_glucose, weights=[e.weights for e in events],
                observation_sd=config.observation_sd_mg_dl, model=config.model, loss=loss)


def _run_ess(problem: MealFitProblem, seeds: list[int], ess_cfg: ESSFitConfig,
             initial_points: np.ndarray | None = None, seeded_seed: int | None = None):
    """Independent eSS runs (one per seed), plus one run started with
    ``initial_points`` when given; returns the best result, the total time and
    every run's (objective, search vector). Adding the seeded run can only
    lower the kept objective relative to the unseeded runs."""
    budget = max(ess_cfg.min_evals, ess_cfg.evals_per_variable * problem.n_var)
    start = time.perf_counter()
    plan = [(seed, None) for seed in seeds]
    if initial_points is not None:
        plan.append((seeded_seed, initial_points))
    runs = [ess(problem.cost, problem.lower, problem.upper, ESSOptions(max_evals=budget),
                local_solver=problem.local_solver(ess_cfg.local_max_nfev), seed=seed,
                initial_points=x0)
            for seed, x0 in plan]
    best = min(runs, key=lambda r: r.fun)
    return best, time.perf_counter() - start, [(r.fun, r.x) for r in runs]


def _seeds(config: FitConfig, participant_id: str, label: str, restarts: int) -> list[int]:
    # restart 0 keeps the single-run seed so restarts=1 reproduces earlier output
    return [_stable_seed(config.seed, participant_id, label if k == 0 else f"{label}-{k}")
            for k in range(max(1, restarts))]


def _restart_spread(problem: MealFitProblem, runs) -> dict[str, float]:
    """Disagreement between near-optimal restarts (objective within 0.5% of best):
    max/min ratio of each kinetic parameter. 1 = all restarts agree."""
    best = min(f for f, _ in runs)
    near = [problem.decode(x)[0][:5] for f, x in runs if f <= best * 1.005 + 1e-9]
    out = {"ess_restart_objective_range_pct": 100 * (max(f for f, _ in runs) - best) / best,
           "ess_restarts_near_optimal": len(near)}
    for name, values in zip(("alpha", "beta0", "beta1", "gamma", "delta"), np.array(near).T):
        out[f"ess_restart_ratio_{name}"] = float(values.max() / values.min())
    return out


def _kinetic_condition_number(problem: MealFitProblem, z: np.ndarray) -> float:
    """Column-normalised condition number of the data-only kinetic Jacobian.

    Column normalisation makes it invariant to the log10 coordinates used here,
    so it is comparable with the two-stage value computed in natural units.
    """
    step = 1e-6 * np.maximum(1.0, np.abs(z[:problem.n_kin]))
    batch = np.vstack([z] + [z + np.eye(len(z))[j] * step[j] for j in range(problem.n_kin)])
    r = problem.residuals(batch)
    jac = ((r[1:] - r[0]) / step[:, None]).T
    return _normalized_condition_number(jac)


def _snap_delay(delay: float, times: np.ndarray) -> float:
    """Move a delay onto an observation time lying (0, 1e-9] h above it.

    ``model.simulate_meal`` keeps evaluation times up to 1e-10 h past the delay,
    which ``solve_ivp`` rejects. Bound-clipped optima (e.g. 0.75 - 1e-12 h with an
    observation at 45 min) hit this. The shift is below 1e-9 h (4 microseconds).
    """
    close = times[(times > delay) & (times <= delay + 1e-9)]
    return float(close[0]) if len(close) else float(delay)


def fit_participant_ess(participant_id: str, points: pd.DataFrame, config: FitConfig,
                        ess_cfg: ESSFitConfig | None = None) -> dict[str, Any]:
    ess_cfg = ess_cfg or ESSFitConfig()
    events, reference_glucose = _events_from_frame(points)
    n_events = len(events)
    n_observations = int(sum(len(event.times) for event in events))
    status = str(points["status"].iloc[0])
    type_code = float(points["type_code"].iloc[0])
    age = float(points["age"].iloc[0])
    kwargs = _problem_kwargs(events, reference_glucose, config, ess_cfg.loss)

    proposed_problem = MealFitProblem(**kwargs)
    reduced_problem = ReducedFitProblem(**kwargs)
    proposed_x0 = reduced_x0 = None
    seed_seconds = 0.0
    if ess_cfg.sme_seed:
        # the unchanged stage 1 of the two-stage method, used only as a starting point
        start = time.perf_counter()
        warm, _ = _proposed_stage1(events, reference_glucose, config, participant_id)
        proposed_x0 = np.clip(proposed_problem.encode(np.r_[
            warm[:5], np.repeat(warm[5], n_events), np.repeat(warm[6], n_events)])[0],
            proposed_problem.lower, proposed_problem.upper)
        rwarm, _ = _reduced_stage1(events, reference_glucose, config, participant_id)
        reduced_x0 = np.clip(reduced_problem.encode(np.r_[
            rwarm[:2], np.repeat(rwarm[2], n_events), np.repeat(rwarm[3], n_events)])[0],
            reduced_problem.lower, reduced_problem.upper)
        seed_seconds = time.perf_counter() - start
    proposed_res, proposed_seconds, proposed_runs = _run_ess(
        proposed_problem, _seeds(config, participant_id, "ess-proposed", ess_cfg.restarts),
        ess_cfg, proposed_x0, _stable_seed(config.seed, participant_id, "ess-proposed-sme"))
    proposed_x = proposed_problem.decode(proposed_res.x)[0]  # [kinetic 5, A (E), tau (E)]
    for index, event in enumerate(events):
        proposed_x[5 + n_events + index] = _snap_delay(proposed_x[5 + n_events + index],
                                                       event.times)

    reduced_res, reduced_seconds, _ = _run_ess(
        reduced_problem, _seeds(config, participant_id, "ess-reduced", ess_cfg.restarts),
        ess_cfg, reduced_x0, _stable_seed(config.seed, participant_id, "ess-reduced-sme"))
    reduced_x = reduced_problem.decode(reduced_res.x)[0]  # [alpha, clearance, A, tau]

    prediction_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    proposed_sse = 0.0
    reduced_sse = 0.0
    for index, event in enumerate(events):
        proposed_prediction = simulate_meal(
            event.times, proposed_x[:5], proposed_x[5 + index],
            proposed_x[5 + n_events + index], event.initial_glucose, reference_glucose,
            config.model)[:, 1]
        reduced_prediction = simulate_reduced_model(
            event.times, reduced_x[0], reduced_x[1], reduced_x[2 + index],
            reduced_x[2 + n_events + index], event.initial_glucose, reference_glucose)
        proposed_errors = proposed_prediction - event.glucose
        reduced_errors = reduced_prediction - event.glucose
        proposed_sse += float(np.sum(proposed_errors ** 2))
        reduced_sse += float(np.sum(reduced_errors ** 2))
        denominator = float(np.sum((event.glucose - event.glucose.mean()) ** 2))
        event_rows.append({
            "userID": participant_id, "event_id": event.event_id, "Meal": event.meal,
            "meal_type": event.meal_type, "status": status, "n_points": int(len(event.times)),
            "meal_amplitude": float(proposed_x[5 + index]),
            "absorption_delay_min": float(60.0 * proposed_x[5 + n_events + index]),
            "rmse_proposed": float(np.sqrt(np.mean(proposed_errors ** 2))),
            "mae_proposed": float(np.mean(np.abs(proposed_errors))),
            "r2_proposed": float(1.0 - np.sum(proposed_errors ** 2) / denominator)
            if denominator > 0 else np.nan,
            "rmse_reduced": float(np.sqrt(np.mean(reduced_errors ** 2))),
            "mae_reduced": float(np.mean(np.abs(reduced_errors))),
        })
        for t, observed, weight, pred, reduced_pred in zip(
                event.times, event.glucose, event.weights, proposed_prediction,
                reduced_prediction):
            prediction_rows.append({
                "userID": participant_id, "event_id": event.event_id, "Meal": event.meal,
                "meal_type": event.meal_type, "status": status, "time_min": float(60.0 * t),
                "observed_glucose": float(observed), "weight": float(weight),
                "proposed_glucose": float(pred), "reduced_glucose": float(reduced_pred),
            })

    proposed_rmse = float(np.sqrt(proposed_sse / n_observations))
    reduced_rmse = float(np.sqrt(reduced_sse / n_observations))
    proposed_aic, proposed_bic = _information_criteria(proposed_sse, n_observations,
                                                       5 + 2 * n_events)
    reduced_aic, reduced_bic = _information_criteria(reduced_sse, n_observations,
                                                     2 + 2 * n_events)
    relative_position = (proposed_x[:5] - KINETIC_BOUNDS[:, 0]) / (
        KINETIC_BOUNDS[:, 1] - KINETIC_BOUNDS[:, 0])
    bound_hits = int(((relative_position < 0.005) | (relative_position > 0.995)).sum())
    beta2 = derive_beta2(proposed_x[:5], reference_glucose, config.model)

    participant_row = {
        "userID": participant_id, "type_code": type_code, "status": status, "age": age,
        "n_events": n_events, "n_observations": n_observations,
        "reference_glucose": reference_glucose,
        "alpha": float(proposed_x[0]), "beta0": float(proposed_x[1]),
        "beta1": float(proposed_x[2]), "beta2_derived": beta2,
        "gamma": float(proposed_x[3]), "delta": float(proposed_x[4]),
        "median_meal_amplitude": float(np.median(proposed_x[5:5 + n_events])),
        "median_absorption_delay_min": float(60.0 * np.median(proposed_x[5 + n_events:])),
        "stage1_mse": np.nan,
        "rmse_proposed": proposed_rmse, "rmse_reduced": reduced_rmse,
        "jacobian_condition_number": _kinetic_condition_number(proposed_problem,
                                                               proposed_res.x),
        "kinetic_bound_hits": bound_hits,
        "optimizer_success": bool(np.isfinite(proposed_res.fun)),
        "optimizer_status": 0,
        "optimizer_nfev": int(proposed_res.nfev),
        "optimizer": "eSS-LOG + SME x0" if ess_cfg.sme_seed else "eSS-LOG",
        "ess_sme_seed_seconds": float(seed_seconds),
        "ess_objective": float(proposed_res.fun),
        "ess_n_local": int(proposed_res.n_local),
        "ess_iterations": int(proposed_res.nit),
        "ess_stop_reason": proposed_res.stop_reason,
        "ess_seconds": float(proposed_seconds),
        "ess_reduced_objective": float(reduced_res.fun),
        "ess_reduced_seconds": float(reduced_seconds),
        "ess_restarts": int(max(1, ess_cfg.restarts)) + int(ess_cfg.sme_seed),
        **_restart_spread(proposed_problem, proposed_runs),
    }
    comparison_rows = [
        {"userID": participant_id, "status": status, "model": "Proposed 3-state", "states": 3,
         "shared_kinetic_parameters": 5, "event_nuisance_parameters": 2 * n_events,
         "n_observations": n_observations, "sse": proposed_sse, "rmse": proposed_rmse,
         "aic": proposed_aic, "bic": proposed_bic, "stage1_mse": np.nan,
         "optimizer_success": bool(np.isfinite(proposed_res.fun))},
        {"userID": participant_id, "status": status, "model": "Reduced 2-state", "states": 2,
         "shared_kinetic_parameters": 2, "event_nuisance_parameters": 2 * n_events,
         "n_observations": n_observations, "sse": reduced_sse, "rmse": reduced_rmse,
         "aic": reduced_aic, "bic": reduced_bic, "stage1_mse": np.nan,
         "optimizer_success": bool(np.isfinite(reduced_res.fun))},
    ]
    return {"participant": participant_row, "events": event_rows,
            "predictions": prediction_rows, "comparison": comparison_rows}


def _worker(payload):
    participant_id, points, config_values, ess_values = payload
    model_values = config_values.pop("model")
    config = FitConfig(model=ModelConfig(**model_values), **config_values)
    return fit_participant_ess(participant_id, points, config, ESSFitConfig(**ess_values))


def fit_all_participants_ess(points: pd.DataFrame, config: FitConfig,
                             ess_cfg: ESSFitConfig | None = None, workers: int = 1):
    """Same return value as ``estimation.fit_all_participants``."""
    ess_cfg = ess_cfg or ESSFitConfig()
    usable = points.loc[points["usable"]].copy()
    grouped = [(str(user), frame.copy()) for user, frame in usable.groupby("userID")]
    results: list[dict[str, Any]] = []
    if workers <= 1:
        for index, (user, frame) in enumerate(grouped, start=1):
            start = time.perf_counter()
            results.append(fit_participant_ess(user, frame, config, ess_cfg))
            print(f"[{index}/{len(grouped)}] eSS fitted {user} "
                  f"({time.perf_counter() - start:.0f}s)", flush=True)
    else:
        payloads = [(user, frame, asdict(config), asdict(ess_cfg)) for user, frame in grouped]
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_worker, p): p[0] for p in payloads}
            for completed, future in enumerate(as_completed(futures), start=1):
                results.append(future.result())
                print(f"[{completed}/{len(payloads)}] eSS fitted {futures[future]}", flush=True)

    participants = pd.DataFrame([r["participant"] for r in results]).sort_values("userID")
    events = pd.DataFrame([row for r in results for row in r["events"]]).sort_values(
        ["userID", "event_id"])
    predictions = pd.DataFrame([row for r in results for row in r["predictions"]]).sort_values(
        ["userID", "event_id", "time_min"])
    comparisons = pd.DataFrame([row for r in results for row in r["comparison"]]).sort_values(
        ["userID", "model"])
    return participants, events, predictions, comparisons
