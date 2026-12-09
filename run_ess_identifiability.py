"""Synthetic recovery test: does repeated fitting return the true theta_0?

A known parameter vector theta_0 is simulated with a high-accuracy reference
solver, G2 is sampled every 5 minutes over 0-150 min (CGM cadence, noise-free by
default), and the fit is repeated R times with different random seeds for each
optimisation strategy. Every run is appended to ``runs.csv`` immediately, so the
command can be interrupted and re-run to resume. ARE per parameter is

    ARE_k = 100% / R * sum_r |theta_hat_k^(r) - theta_0k| / |theta_0k|.

Example (inside a Slurm allocation):

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u \
        run_ess_identifiability.py --runs 50 --output outputs_ess
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from diabetes_paper.ess import ESSOptions  # noqa: E402
from diabetes_paper.ess_fitting import (  # noqa: E402
    MealFitProblem, fit_ess, fit_multistart, fit_two_stage)
from diabetes_paper.model import ModelConfig, derive_beta2, proposed_rhs, quick_insulin_equilibrium  # noqa: E402

KINETIC = ("alpha", "beta0", "beta1", "gamma", "delta")

# theta_0: interior, physiologically plausible values near the cohort medians of
# the Hall2018 fits (beta0 and gamma are moved off the bounds they hit there).
THETA0_KINETIC = {"alpha": 1.5, "beta0": 0.02, "beta1": 0.5, "gamma": 5.0, "delta": 2.0}
REFERENCE_GLUCOSE = 85.0
SCENARIOS = {
    # one meal: 5 kinetic + amplitude + delay = 7 unknowns, 31 CGM points
    "single_meal": {"amplitude": [100.0], "delay_h": [0.25], "initial_glucose": [85.0]},
    # three meals with shared kinetics (as in the participant-level fit):
    # 5 + 3 + 3 = 11 unknowns, 93 CGM points
    "three_meals": {"amplitude": [60.0, 120.0, 200.0], "delay_h": [0.15, 0.30, 0.45],
                    "initial_glucose": [85.0, 95.0, 78.0]},
}
TIMES_H = np.arange(0.0, 150.0 + 1e-9, 5.0) / 60.0


def reference_glucose_curve(kinetic, amplitude, delay, g0, g_ref, times, cfg):
    """High-accuracy (DOP853, rtol=atol=1e-11) version of model.simulate_meal."""
    beta2 = derive_beta2(kinetic, g_ref, cfg)
    state = np.array([0.0, g0, quick_insulin_equilibrium(g0, kinetic, cfg)])

    def rhs(t, y):
        return proposed_rhs(t, y, kinetic, beta2, cfg)

    out = np.empty(len(times))
    pre = times <= delay
    if delay > 0:
        sol = solve_ivp(rhs, (0, delay), state, method="DOP853", rtol=1e-11, atol=1e-11,
                        dense_output=True)
        out[pre] = sol.sol(times[pre])[1]
        state = sol.y[:, -1].copy()
    else:
        out[pre] = g0
    state[0] += amplitude
    sol = solve_ivp(rhs, (delay, times[-1]), state, method="DOP853", rtol=1e-11,
                    atol=1e-11, dense_output=True)
    out[~pre] = sol.sol(times[~pre])[1]
    return out


def build_problem(name: str, noise_sd: float, noise_seed, observed_initial: bool = True):
    """Synthetic data for one scenario.

    With noise, i.i.d. Gaussian N(0, noise_sd^2) mg/dL is added to every CGM point
    and, as in the real pipeline (``estimation._events_from_frame``), the initial
    glucose of each meal is the *observed* (noisy) value at t = 0.
    """
    spec = SCENARIOS[name]
    cfg = ModelConfig()
    kinetic = np.array([THETA0_KINETIC[k] for k in KINETIC])
    rng = np.random.default_rng(noise_seed)
    glucose = []
    for a, d, g0 in zip(spec["amplitude"], spec["delay_h"], spec["initial_glucose"]):
        y = reference_glucose_curve(kinetic, a, d, g0, REFERENCE_GLUCOSE, TIMES_H, cfg)
        if noise_sd > 0:
            y = y + rng.normal(0.0, noise_sd, len(y))
        glucose.append(y)
    e = len(spec["amplitude"])
    initial = (np.array([y[0] for y in glucose]) if noise_sd > 0 and observed_initial
               else np.array(spec["initial_glucose"], dtype=float))
    problem = MealFitProblem([TIMES_H.copy() for _ in range(e)], glucose, initial,
                             REFERENCE_GLUCOSE)
    theta0 = np.r_[kinetic, spec["amplitude"], spec["delay_h"]]
    names = list(KINETIC) + [f"A{k + 1}" for k in range(e)] + [f"tau{k + 1}" for k in range(e)]
    return problem, theta0, names


def noise_seed_for(run: int, args: dict):
    """Per-run noise realisation (Monte Carlo ARE) or one fixed realisation."""
    if args.get("noise_mode", "per-run") == "fixed":
        return args["noise_seed"]
    return [int(args["noise_seed"]), int(run)]


def dataset_for(scenario: str, run: int, args: dict):
    return build_problem(scenario, args["noise_sd"], noise_seed_for(run, args))


def run_one(task):
    scenario, method, run, seed, args = task
    problem, theta0, names = dataset_for(scenario, run, args)
    budget = args["budget"][scenario]
    if method == "eSS-LOG":
        out = fit_ess(problem, seed, ESSOptions(max_evals=budget), args["local_max_nfev"])
    elif method == "MS-LOG":
        out = fit_multistart(problem, seed, max_evals=budget, local_max_nfev=args["local_max_nfev"])
    elif method == "Two-stage (current)":
        out = fit_two_stage(problem, seed)
    else:
        raise ValueError(method)
    theta = out["theta"]
    row = {"scenario": scenario, "method": method, "run": run, "seed": seed,
           "cost": out["cost"], "rmse_mg_dl": out["rmse"], "elapsed_s": out["elapsed_s"],
           "nfev": out["nfev"], "n_local": out.get("n_local", np.nan),
           "stop_reason": out.get("stop_reason", ""), "noise_sd": args["noise_sd"],
           "cost_theta0": float(problem.cost(problem.encode(theta0))[0]),
           "rmse_theta0_mg_dl": problem.rmse(problem.encode(theta0))}
    cfg = ModelConfig()
    row["beta2"] = derive_beta2(theta[:5], REFERENCE_GLUCOSE, cfg)
    for n, v in zip(names, theta):
        row[n] = float(v)
    return row


REFERENCE_METHOD = "Best-known minimum (reference)"


def summarize(runs: pd.DataFrame, output: Path) -> pd.DataFrame:
    """ARE and success statistics per scenario x method.

    Within a run index every method fits the same dataset, so the lowest cost
    across methods is the best-known minimum of that dataset. A run "reaches"
    it when its cost is within a relative 1e-4 (plus 1e-10). The reference row
    takes, for each dataset, the estimate with the best-known minimum: its ARE
    is what a perfect optimiser would give (noise-induced error only).
    """
    cfg = ModelConfig()
    rows, long_rows = [], []
    runs = runs.copy()
    best = runs.groupby(["scenario", "run"])["cost"].transform("min")
    runs["best_known_cost"] = best
    runs["reached_best_known"] = runs["cost"] <= best * (1 + 1e-4) + 1e-10
    groups = [runs]
    if runs["method"].nunique() > 1:  # with one method the reference is that method
        ref = runs.loc[runs.groupby(["scenario", "run"])["cost"].idxmin()].copy()
        ref["method"] = REFERENCE_METHOD
        groups.append(ref)
    for (scenario, method), g in pd.concat(groups).groupby(["scenario", "method"],
                                                           sort=False):
        problem, theta0, names = build_problem(scenario, 0.0, 0)
        truth = dict(zip(names, theta0))
        truth["beta2"] = derive_beta2(theta0[:5], REFERENCE_GLUCOSE, cfg)
        params = list(KINETIC) + ["beta2"] + names[5:]
        rel = {p: np.abs(g[p].to_numpy() - truth[p]) / abs(truth[p]) for p in params}
        kin_max = np.max(np.vstack([rel[p] for p in KINETIC]), axis=0)
        row = {"scenario": scenario, "method": method, "runs": len(g)}
        for p in params:
            row[f"ARE_{p}_%"] = 100 * float(np.mean(rel[p]))
        row["ARE_kinetic_mean_%"] = float(np.mean([row[f"ARE_{p}_%"] for p in KINETIC]))
        row["recovered_theta0_(all_kinetic_RE<1%)"] = float(np.mean(kin_max < 0.01))
        row["recovered_theta0_(all_kinetic_RE<5%)"] = float(np.mean(kin_max < 0.05))
        row["recovered_theta0_(all_kinetic_RE<10%)"] = float(np.mean(kin_max < 0.10))
        row["reached_best_known_min"] = float(np.mean(g["reached_best_known"]))
        row["fits_data_(RMSE<0.01_mg/dL)"] = float(np.mean(g["rmse_mg_dl"] < 0.01))
        if "cost_theta0" in g:
            row["cost_below_theta0"] = float(np.mean(g["cost"] <= g["cost_theta0"] + 1e-10))
            row["median_RMSE_at_theta0_mg_dl"] = float(g["rmse_theta0_mg_dl"].median())
        row["median_RMSE_mg_dl"] = float(g["rmse_mg_dl"].median())
        row["max_RMSE_mg_dl"] = float(g["rmse_mg_dl"].max())
        row["median_time_s"] = float(g["elapsed_s"].median())
        row["median_nfev"] = float(g["nfev"].median())
        rows.append(row)
        for p in params:
            for r, v, e in zip(g["run"], g[p], rel[p]):
                long_rows.append({"scenario": scenario, "method": method, "run": r,
                                  "parameter": p, "estimate": v, "truth": truth[p],
                                  "relative_error": e})
    summary = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(
        ["Two-stage (current)", "eSS-LOG", "MS-LOG", REFERENCE_METHOD])}
    summary = summary.sort_values(["scenario", "method"],
                                  key=lambda c: c.map(order) if c.name == "method" else c,
                                  kind="stable").reset_index(drop=True)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(long_rows).to_csv(output / "relative_errors_long.csv", index=False)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--methods", nargs="+",
                    default=["Two-stage (current)", "eSS-LOG", "MS-LOG"])
    ap.add_argument("--budget-single", type=int, default=4000,
                    help="max model evaluations per eSS / multi-start run (single meal)")
    ap.add_argument("--budget-multi", type=int, default=6000)
    ap.add_argument("--local-max-nfev", type=int, default=100)
    ap.add_argument("--noise-sd", type=float, default=0.0)
    ap.add_argument("--noise-seed", type=int, default=7)
    ap.add_argument("--noise-mode", choices=["per-run", "fixed"], default="per-run",
                    help="per-run: a new noise realisation for each run index (Monte Carlo"
                         " ARE; all methods share it); fixed: one dataset for all runs")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output", type=Path, default=Path("outputs_ess"))
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    def runs_path_for(scenario):
        return a.output / f"runs_{scenario}.csv"
    args = {"noise_sd": a.noise_sd, "noise_seed": a.noise_seed, "noise_mode": a.noise_mode,
            "local_max_nfev": a.local_max_nfev,
            "budget": {"single_meal": a.budget_single, "three_meals": a.budget_multi}}
    config = dict(vars(a), output=str(a.output), theta0_kinetic=THETA0_KINETIC,
                  reference_glucose=REFERENCE_GLUCOSE, scenarios_spec=SCENARIOS,
                  sampling_min=5, horizon_min=150, objective="weighted least squares, sd 5 mg/dL",
                  data_generator="DOP853 rtol=atol=1e-11")
    (a.output / "config.json").write_text(json.dumps(config, indent=2, default=str))

    done = set()
    for scenario in SCENARIOS:
        if runs_path_for(scenario).exists():
            prev = pd.read_csv(runs_path_for(scenario))
            done |= set(zip(prev["scenario"], prev["method"], prev["run"]))
    if not a.summarize_only:
        # interleave runs so an interrupted job leaves every cell with equal counts
        tasks = [(s, m, r, a.seed0 + r, args) for r in range(a.runs) for s in a.scenarios
                 for m in a.methods if (s, m, r) not in done]
        print(f"{len(tasks)} runs to do ({len(done)} already done)", flush=True)

        def save(row):
            runs_path = runs_path_for(row["scenario"])
            pd.DataFrame([row]).to_csv(runs_path, mode="a", header=not runs_path.exists(),
                                       index=False)
            print(f"{row['scenario']:12s} {row['method']:20s} run {row['run']:2d} "
                  f"cost {row['cost']:.2e} rmse {row['rmse_mg_dl']:.2e} "
                  f"{row['elapsed_s']:.1f}s", flush=True)

        start = time.time()
        if a.workers <= 1:
            for t in tasks:
                save(run_one(t))
        else:
            with ProcessPoolExecutor(a.workers) as ex:
                for row in ex.map(run_one, tasks):
                    save(row)
        print(f"done in {time.time() - start:.0f}s", flush=True)
    runs = pd.concat([pd.read_csv(runs_path_for(s)) for s in SCENARIOS
                      if runs_path_for(s).exists()], ignore_index=True)
    summary = summarize(runs, a.output)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(summary.T.to_string())


if __name__ == "__main__":
    main()
