"""Side-by-side comparison of two pipeline runs (e.g. two-stage vs eSS fitting).

    .venv/bin/python compare_pipeline_runs.py --old outputs --new outputs_ess_pipeline

Writes ``<new>/comparison_<old>_vs_<new>.md`` plus CSVs, covering the paper's
Table 2 (fit), Table 3 (parameters by group), Table 4 (control), the objective
value each run reached on the same data, and boundary estimates. Nothing is
refitted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STATUS = ["Healthy", "Prediabetes", "Type 2 diabetes"]
PARAMS = [("alpha", "α"), ("beta0", "β₀"), ("beta1", "β₁"), ("beta2_derived", "β₂ (derived)"),
          ("gamma", "γ"), ("delta", "δ")]
CONTROL = [("time_70_110_pct", "Time in 70-110 mg/dL (%)"),
           ("time_above_110_pct", "Time above 110 mg/dL (%)"),
           ("time_below_70_pct", "Time below 70 mg/dL (%)"),
           ("peak_glucose", "Peak glucose (mg/dL)"),
           ("paper_objective", "Objective J (units)"),
           ("total_control_intensity", "Integrated control intensity")]


def load(run: Path) -> dict[str, pd.DataFrame]:
    t = run / "tables"
    return {"participants": pd.read_csv(t / "participant_parameters.csv"),
            "predictions": pd.read_csv(t / "model_predictions.csv"),
            "control": pd.read_csv(t / "control_cohort_statistics.csv"),
            "selected": pd.read_csv(t / "selected_fit_examples.csv")}


def _mq(v: pd.Series, fmt: str = "{:.2f}") -> str:
    q1, m, q3 = np.quantile(v, [0.25, 0.5, 0.75])
    return f"{fmt.format(m)} [{fmt.format(q1)}, {fmt.format(q3)}]"


def fit_table(d: dict) -> dict[str, str]:
    p = d["predictions"]
    out = {}
    for model, col in [("Proposed", "proposed_glucose"), ("Reduced", "reduced_glucose")]:
        err = p[col] - p["observed_glucose"]
        by = err.groupby(p["userID"])
        out[f"{model}: pooled RMSE (mg/dL)"] = f"{np.sqrt(np.mean(err ** 2)):.2f}"
        out[f"{model}: pooled MAE (mg/dL)"] = f"{np.mean(np.abs(err)):.2f}"
        out[f"{model}: participant RMSE, median [Q1, Q3]"] = _mq(by.apply(lambda e: np.sqrt(np.mean(e ** 2))))
        out[f"{model}: participant MAE, median [Q1, Q3]"] = _mq(by.apply(lambda e: np.mean(np.abs(e))))
    rp = (p["proposed_glucose"] - p["observed_glucose"]).groupby(p["userID"]).apply(lambda e: np.sqrt(np.mean(e ** 2)))
    rr = (p["reduced_glucose"] - p["observed_glucose"]).groupby(p["userID"]).apply(lambda e: np.sqrt(np.mean(e ** 2)))
    out["Participants with lower RMSE: proposed / reduced"] = f"{int((rp < rr).sum())} / {int((rr < rp).sum())}"
    return out


def data_objective(p: pd.DataFrame, col: str) -> pd.Series:
    """The fitting objective without any prior: sum of soft-L1 rho over weighted,
    5 mg/dL-scaled residuals, per participant."""
    r2 = p["weight"] * ((p[col] - p["observed_glucose"]) / 5.0) ** 2
    return (2.0 * (np.sqrt(1.0 + r2) - 1.0)).groupby(p["userID"]).sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, default=Path("outputs"))
    ap.add_argument("--new", type=Path, default=Path("outputs_ess_pipeline"))
    ap.add_argument("--old-label", default="Two-stage (paper)")
    ap.add_argument("--new-label", default="eSS-LOG")
    a = ap.parse_args()
    old, new = load(a.old), load(a.new)
    L, N = a.old_label, a.new_label
    lines = [f"# {L} vs {N}: paper tables recomputed", "",
             f"Old run: `{a.old}`; new run: `{a.new}`. Same data, model, objective scale, "
             "control settings and reporting code; only the fitting optimizer differs.", ""]

    # --- Table 2 ---------------------------------------------------------------
    f_old, f_new = fit_table(old), fit_table(new)
    lines += ["## Table 2: in-sample goodness of fit", "", f"| Outcome | {L} | {N} |", "|---|---|---|"]
    lines += [f"| {k} | {f_old[k]} | {f_new[k]} |" for k in f_old]
    pd.DataFrame({"outcome": list(f_old), L: list(f_old.values()), N: list(f_new.values())}).to_csv(
        a.new / "comparison_table2_fit.csv", index=False)

    # --- objective reached -------------------------------------------------------
    rows = []
    for model, col in [("Proposed 3-state", "proposed_glucose"), ("Reduced 2-state", "reduced_glucose")]:
        jo, jn = data_objective(old["predictions"], col), data_objective(new["predictions"], col)
        diff = (jn - jo) / jo
        rows.append({"model": model, "participants": len(jo),
                     f"{N} lower (< -0.1%)": int((diff < -1e-3).sum()),
                     "same (±0.1%)": int((diff.abs() <= 1e-3).sum()),
                     f"{N} higher (> +0.1%)": int((diff > 1e-3).sum()),
                     "median relative change (%)": 100 * float(diff.median()),
                     "min / max relative change (%)": f"{100 * diff.min():.2f} / {100 * diff.max():.2f}",
                     f"total objective {L}": float(jo.sum()), f"total objective {N}": float(jn.sum())})
        pd.DataFrame({"userID": jo.index, f"objective_{L}": jo.values,
                      f"objective_{N}": jn.reindex(jo.index).values,
                      "relative_change": diff.reindex(jo.index).values}).to_csv(
            a.new / f"comparison_objective_{model.split()[0].lower()}.csv", index=False)
    obj = pd.DataFrame(rows)
    lines += ["", "## Fitting objective reached on the same data", "",
              "Soft-L1 data objective Σρ(r²), r = √w·(model − CGM)/5, per participant (the "
              "two-stage fit also had a weak log-prior, excluded here).", "",
              "| " + " | ".join(obj.columns) + " |", "|" + "---|" * len(obj.columns)]
    for _, r in obj.iterrows():
        lines.append("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r) + " |")

    # --- Table 3 ---------------------------------------------------------------
    lines += ["", "## Table 3: kinetic estimates by clinical status (median [Q1, Q3])", ""]
    t3 = []
    for run_label, d in [(L, old), (N, new)]:
        pp = d["participants"]
        n = {s: int(pp["status"].eq(s).sum()) for s in STATUS}
        lines += [f"**{run_label}** (Healthy n={n['Healthy']}, Prediabetes n={n['Prediabetes']}, "
                  f"T2D n={n['Type 2 diabetes']})", "",
                  "| Parameter | Healthy | Prediabetes | Type 2 diabetes | T2D − Healthy median |",
                  "|---|---|---|---|---|"]
        for col, label in PARAMS:
            med = {s: pp.loc[pp["status"].eq(s), col] for s in STATUS}
            cells = [_mq(med[s], "{:.3g}") for s in STATUS]
            delta = med["Type 2 diabetes"].median() - med["Healthy"].median()
            lines.append(f"| {label} | " + " | ".join(cells) + f" | {delta:+.3g} |")
            t3.append({"run": run_label, "parameter": col, **{s: cells[i] for i, s in enumerate(STATUS)},
                       "t2d_minus_healthy_median": delta})
        lines.append("")
    pd.DataFrame(t3).to_csv(a.new / "comparison_table3_parameters.csv", index=False)

    # --- boundary estimates ---------------------------------------------------------
    lines += ["## Boundary estimates (participants)", "",
              f"| Diagnostic | {L} | {N} |", "|---|---|---|"]
    for label, fn in [("β₀ at lower bound (≤ 1.01e-4)", lambda p: p["beta0"].le(1.01e-4)),
                      ("γ at upper bound (≥ 9.95)", lambda p: p["gamma"].ge(9.95)),
                      ("any kinetic bound hit (0.5% rule)", lambda p: p["kinetic_bound_hits"].gt(0)),
                      ("normalised Jacobian condition > 100", lambda p: p["jacobian_condition_number"].gt(100))]:
        lines.append(f"| {label} | {int(fn(old['participants']).sum())}/30 | "
                     f"{int(fn(new['participants']).sum())}/30 |")

    # --- Table 4 ---------------------------------------------------------------
    lines += ["", "## Table 4: simulated control, all participants (mean (SD); change [95% CI])", "",
              f"| Outcome | {L}: no control | {L}: optimized | {L}: change | "
              f"{N}: no control | {N}: optimized | {N}: change |", "|---|---|---|---|---|---|---|"]
    t4 = []
    for metric, label in CONTROL:
        cells = []
        for d in (old, new):
            c = d["control"]
            r = c.loc[c["group"].eq("All participants") & c["metric"].eq(metric)].iloc[0]
            cells += [f"{r['no_control_mean']:.2f} ({r['no_control_sd']:.2f})",
                      f"{r['optimized_mean']:.2f} ({r['optimized_sd']:.2f})",
                      f"{r['delta_mean']:+.2f} [{r['delta_ci95_low']:+.2f}, {r['delta_ci95_high']:+.2f}]"]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
        t4.append({"outcome": label, **dict(zip(
            [f"{L} no control", f"{L} optimized", f"{L} change", f"{N} no control",
             f"{N} optimized", f"{N} change"], cells))})
    pd.DataFrame(t4).to_csv(a.new / "comparison_table4_control.csv", index=False)

    # --- figure selections ---------------------------------------------------------
    lines += ["", "## Figure selections", "",
              "Figure 4 (highest event R² per group):", ""]
    for run_label, d in [(L, old), (N, new)]:
        s = d["selected"]
        lines.append(f"- {run_label}: " + ", ".join(
            f"{r.userID}/{r.Meal} ({r.status}, R²={r.r2:.3f})" for r in s.itertuples()))
    out = a.new / f"comparison_{a.old.name}_vs_{a.new.name}.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
