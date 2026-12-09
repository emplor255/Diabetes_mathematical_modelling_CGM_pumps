"""Local sensitivity of the optimal total dose D = int_0^T u*(s) ds to parameters.

For each participant (default: the three shown in Figure 7 / figure_5_optimal_control),
the control problem of ``control.optimize_participant_control`` is re-solved
tightly at the fitted parameters and at theta_k (1 +/- h), h = 1% and 0.5%, and the
elasticity S_k = (theta_k / D) dD/dtheta_k is reported (see
``diabetes_paper.control_sensitivity``). Nothing is refitted.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python run_control_sensitivity.py \\
        --run-dir outputs_ess_pipeline --output outputs_control_sensitivity --workers 3
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from diabetes_paper.control import ControlConfig  # noqa: E402
from diabetes_paper.control_sensitivity import (  # noqa: E402
    DERIVED_PARAMETERS, INDEPENDENT_PARAMETERS, SCENARIO_INPUTS, DoseProblem,
    dose_sensitivity, optimal_controls, total_dose)

LABELS = {"alpha": "α", "beta0": "β₀", "beta1": "β₁", "beta2": "β₂", "gamma": "γ",
          "delta": "δ", "K": "K (fixed)", "meal_amplitude": "meal amplitude A",
          "delay_h": "absorption delay τ", "reference_glucose": "reference glucose G_ref"}
# Reference diverging pair (blue <-> red); text in neutral inks.
POSITIVE, NEGATIVE = "#e34948", "#2a78d6"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def analyse(task):
    user, row, pipeline_u, steps = task
    cfg = ControlConfig()
    problem = DoseProblem.from_participant(row)
    n_bins = len(pipeline_u)
    baseline_u, j0, _ = optimal_controls(
        problem, [pipeline_u, np.zeros(n_bins), np.full(n_bins, 0.1 * cfg.max_control_intensity)], cfg)
    rows = []
    for convention, names in [("independent", INDEPENDENT_PARAMETERS + SCENARIO_INPUTS),
                              ("derived", DERIVED_PARAMETERS + SCENARIO_INPUTS)]:
        for r in dose_sensitivity(problem, names, convention, baseline_u, steps, cfg):
            rows.append({"userID": user, "status": row["status"], **r})
    bins = [{"userID": user, "bin": b, "start_min": b * cfg.control_bin_minutes,
             "u_pipeline": float(pipeline_u[b]), "u_optimal": float(baseline_u[b]),
             "active_bound": ("upper" if baseline_u[b] >= cfg.max_control_intensity - 1e-6
                              else "lower" if baseline_u[b] <= 1e-6 else "")}
            for b in range(n_bins)]
    meta = {"userID": user, "status": row["status"], "objective_J": j0,
            "dose_optimal": total_dose(baseline_u, cfg),
            "dose_pipeline": total_dose(pipeline_u, cfg), **problem.__dict__}
    print(f"{user}: D = {meta['dose_optimal']:.4f}", flush=True)
    return rows, bins, meta


def figure(table: pd.DataFrame, meta: pd.DataFrame, out: Path, order: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "font.size": 9, "axes.titlesize": 10,
        "axes.spines.top": False, "axes.spines.right": False})
    main = table[(table["userID"] == order[0]) & (table["convention"] == "independent")]
    main = main.set_index("parameter")["elasticity_1"]
    model_order = sorted(INDEPENDENT_PARAMETERS, key=lambda n: -abs(main.get(n, 0)))
    input_order = sorted(SCENARIO_INPUTS, key=lambda n: -abs(main.get(n, 0)))
    names = model_order + input_order
    y = np.r_[np.arange(len(model_order)), len(model_order) + 0.8 + np.arange(len(input_order))]
    conventions = [("independent", "β₂ independent (paper model 6.1)"),
                   ("derived", "β₂ re-derived from equilibrium at G_ref (fitting convention)")]
    fig, axes = plt.subplots(len(conventions), len(order),
                             figsize=(4.2 * len(order), 4.1 * len(conventions)),
                             sharey=True, squeeze=False)
    meta = meta.set_index("userID")
    for i, (convention, conv_label) in enumerate(conventions):
        t = table[table["convention"] == convention]
        for j, user in enumerate(order):
            ax = axes[i][j]
            s = t[t["userID"] == user].set_index("parameter")["elasticity_1"].reindex(names)
            lim = 1.2 * float(np.nanmax(np.abs(table.loc[table["userID"] == user,
                                                         "elasticity_1"])))
            vals = s.to_numpy(dtype=float)
            ok = np.isfinite(vals)
            ax.barh(y[ok], vals[ok], height=0.62, edgecolor=SURFACE, linewidth=2,
                    color=[POSITIVE if v > 0 else NEGATIVE for v in vals[ok]])
            for yi, v in zip(y, vals):
                if not np.isfinite(v):
                    ax.text(0.02 * lim, yi, "tied to the others", va="center", fontsize=7,
                            color=INK2)
                elif abs(v) >= 0.1 * lim / 1.2:
                    ax.text(v + np.sign(v) * 0.03 * lim, yi, f"{v:+.2f}", va="center",
                            ha="left" if v > 0 else "right", fontsize=7.5, color=INK)
            ax.axvline(0, color=INK2, lw=1)
            ax.axhline(len(model_order) - 0.1, color=GRID, lw=1)
            ax.set_xlim(-lim, lim)
            ax.set_yticks(y, [LABELS[n] for n in names])
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            m = meta.loc[user]
            if i == 0:
                ax.set_title(f"{m['status']}: {user}   D = {m['dose_optimal']:.2f}",
                             loc="left", fontweight="bold")
            if j == 0:
                ax.text(0.0, 1.02 if i else 1.09, conv_label, transform=ax.transAxes,
                        fontsize=9, color=INK2, ha="left", va="bottom")
            if i == len(conventions) - 1:
                ax.set_xlabel("elasticity S = (θ/D)·∂D/∂θ  (% dose per 1% θ)")
    axes[0][0].invert_yaxis()
    fig.suptitle("Local sensitivity of the optimal total dose D = ∫₀ᵀ u(s) ds   "
                 "(red: θ ↑ → dose ↑; blue: θ ↑ → dose ↓)", x=0.01, ha="left", fontsize=11)
    fig.text(0.01, -0.01, "Model parameters above the grey line, scenario inputs below. "
             "Central differences: ±1% (delay: ±5 min), u re-optimized at every point; "
             "D in model intensity·h. x-axis scaled per participant.", fontsize=7.5,
             color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.5)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure_dose_sensitivity.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, default=Path("outputs_ess_pipeline"))
    ap.add_argument("--participants", nargs="+", default=["2133-015", "2133-012", "2133-004"],
                    help="first one is the main case (it orders the figure rows)")
    ap.add_argument("--steps", nargs="+", type=float, default=[0.01, 0.005])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output", type=Path, default=Path("outputs_control_sensitivity"))
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if not a.figure_only:
        params = pd.read_csv(a.run_dir / "tables/participant_parameters.csv").set_index("userID")
        traj = pd.read_csv(a.run_dir / "tables/control_trajectories.csv")
        cfg = ControlConfig()
        starts = np.arange(0, cfg.horizon_hours * 60, cfg.control_bin_minutes)
        tasks = []
        for user in a.participants:
            opt = traj[(traj["userID"] == user) & (traj["scenario"] == "Optimized unitless control")]
            u0 = opt.set_index("time_min").loc[starts, "control_intensity"].to_numpy(dtype=float)
            tasks.append((user, params.loc[user].to_dict() | {"userID": user}, u0, tuple(a.steps)))
        if a.workers > 1:
            with ProcessPoolExecutor(a.workers) as ex:
                results = list(ex.map(analyse, tasks))
        else:
            results = [analyse(t) for t in tasks]
        table = pd.DataFrame([r for res in results for r in res[0]])
        table["step_agreement_abs"] = (table["elasticity_1"] - table["elasticity_2"]).abs()
        table["rank_abs_elasticity"] = table.groupby(["userID", "convention"])[
            "elasticity_1"].transform(lambda s: s.abs().rank(ascending=False, method="min"))
        table.to_csv(a.output / "dose_sensitivity.csv", index=False)
        pd.DataFrame([b for res in results for b in res[1]]).to_csv(
            a.output / "baseline_controls.csv", index=False)
        pd.DataFrame([res[2] for res in results]).to_csv(a.output / "baseline_problems.csv",
                                                         index=False)
        (a.output / "config.json").write_text(json.dumps(
            {**vars(a), "run_dir": str(a.run_dir), "output": str(a.output),
             "control_config": ControlConfig().__dict__}, indent=2, default=str))
    table = pd.read_csv(a.output / "dose_sensitivity.csv")
    meta = pd.read_csv(a.output / "baseline_problems.csv")
    figure(table, meta, a.output, a.participants)
    for convention in ("independent", "derived"):
        show = table[table["convention"] == convention].pivot(
            index="parameter", columns="userID", values="elasticity_1")
        print(convention)
        print(show.reindex(list(INDEPENDENT_PARAMETERS) + list(SCENARIO_INPUTS))[
            a.participants].round(3))


if __name__ == "__main__":
    main()
