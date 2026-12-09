"""Tables and figures for the synthetic recovery experiment (no refitting).

    .venv/bin/python summarize_ess.py --output outputs_ess
    # ARE across noise levels (each directory is one run_ess_identifiability output)
    .venv/bin/python summarize_ess.py --compare outputs_ess outputs_ess_noise2 \
        outputs_ess_noise5 outputs_ess_noise10 --output outputs_ess_noise_comparison
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from diabetes_paper.model import ModelConfig, simulate_meal  # noqa: E402
from run_ess_identifiability import (  # noqa: E402
    KINETIC, REFERENCE_GLUCOSE, REFERENCE_METHOD, SCENARIOS, TIMES_H, build_problem,
    dataset_for, summarize)

METHODS = ["Two-stage (current)", "eSS-LOG", "MS-LOG"]
# Reference categorical palette, slots 1-3 (validated all-pairs in light mode).
COLORS = {"Two-stage (current)": "#2a78d6", "eSS-LOG": "#eb6834", "MS-LOG": "#1baf7a"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
TITLES = {"single_meal": "One meal (7 unknowns, 31 points)",
          "three_meals": "Three meals, shared kinetics (11 unknowns, 93 points)"}
LABELS = {"alpha": "α", "beta0": "β₀", "beta1": "β₁", "gamma": "γ", "delta": "δ",
          "beta2": "β₂ (derived)"}


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
    })


def load_config(out: Path) -> dict:
    path = out / "config.json"
    cfg = json.loads(path.read_text()) if path.exists() else {}
    return {"noise_sd": float(cfg.get("noise_sd", 0.0)),
            "noise_seed": int(cfg.get("noise_seed", 7)),
            "noise_mode": cfg.get("noise_mode", "fixed" if not cfg.get("noise_sd") else "per-run")}


def data_label(args: dict) -> str:
    if args["noise_sd"] <= 0:
        return "noise-free CGM data"
    how = "a new noise draw per run" if args["noise_mode"] == "per-run" else "one noisy dataset"
    return f"CGM data with Gaussian noise σ = {args['noise_sd']:g} mg/dL ({how})"


def ratio_figure(runs: pd.DataFrame, out: Path, args: dict,
                 methods: list[str] | None = None) -> None:
    params = list(KINETIC) + ["beta2"]
    methods = [m for m in (methods or METHODS) if m in set(runs["method"])]
    runs = runs[runs["method"].isin(methods)]
    spread = 0.25 if len(methods) > 1 else 0.0
    jitter = 0.07 if len(methods) > 1 else 0.16
    scen = [s for s in SCENARIOS if s in set(runs["scenario"])]
    fig, axes = plt.subplots(1, len(scen), figsize=(6.2 * len(scen), 4.6), sharex=True,
                             squeeze=False)
    rng = np.random.default_rng(0)
    for ax, s in zip(axes[0], scen):
        _, theta0, names = build_problem(s, 0.0, 0)
        truth = dict(zip(names, theta0))
        from diabetes_paper.model import derive_beta2
        truth["beta2"] = derive_beta2(theta0[:5], REFERENCE_GLUCOSE, ModelConfig())
        g = runs[runs["scenario"] == s]
        for pi, p in enumerate(params):
            for mi, m in enumerate(methods):
                v = g.loc[g["method"] == m, p].to_numpy() / truth[p]
                if len(v) == 0:
                    continue
                offset = (mi - (len(methods) - 1) / 2) * spread
                y = pi + offset + rng.uniform(-jitter, jitter, len(v))
                ax.scatter(v, y, s=16, color=COLORS[m], alpha=0.75, linewidths=0.4,
                           edgecolors=SURFACE, label=m if pi == 0 else None, zorder=3)
        ax.axvline(1.0, color=INK2, lw=1.2, zorder=2)
        ax.set_xscale("log")
        ax.set_yticks(range(len(params)), [LABELS[p] for p in params])
        ax.set_ylim(len(params) - 0.5, -0.5)
        ax.set_title(TITLES[s], loc="left")
        ax.set_xlabel("estimate ÷ true value θ₀ (log scale; 1 = exact recovery)")
        ax.grid(axis="y", visible=False)
    n = int(runs.groupby(["scenario", "method"]).size().min())
    if len(methods) == 1:  # one series: the title names it, no legend box
        fig.suptitle(f"{methods[0]}: repeated fits, {data_label(args)}, {n} runs",
                     x=0.01, ha="left", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
    else:
        fig.suptitle(f"Repeated fits, {data_label(args)}: {n} runs per method",
                     x=0.01, ha="left", fontsize=12)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.965),
                   ncol=len(methods), markerscale=1.5)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure_ess_parameter_recovery.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def waterfall_figure(runs: pd.DataFrame, out: Path, args: dict) -> None:
    scen = [s for s in SCENARIOS if s in set(runs["scenario"])]
    noisy = args["noise_sd"] > 0
    runs = runs.copy()
    runs["excess"] = runs["cost"] - runs.groupby(["scenario", "run"])["cost"].transform("min")
    fig, axes = plt.subplots(1, len(scen), figsize=(6.2 * len(scen), 3.8), squeeze=False)
    for ax, s in zip(axes[0], scen):
        g = runs[runs["scenario"] == s]
        for m in METHODS:
            col = "excess" if noisy else "rmse_mg_dl"
            v = np.sort(g.loc[g["method"] == m, col].to_numpy())
            if len(v):
                ax.plot(np.arange(1, len(v) + 1), np.maximum(v, 1e-9), "-o", ms=4, lw=2,
                        color=COLORS[m], label=m, markeredgecolor=SURFACE, markeredgewidth=0.5)
        ax.set_yscale("log")
        if noisy:
            ax.set_ylabel("cost above best-known minimum\n(same dataset; 1e-9 = reached it)")
        else:
            ax.axhline(1.0, color=INK2, lw=1, ls="--")
            ax.text(1, 1.15, "1 mg/dL (CGM resolution)", color=INK2, fontsize=8, va="bottom")
            ax.set_ylabel("RMSE to the synthetic data (mg/dL)")
        ax.set_xlabel("run, sorted by final fit")
        ax.set_title(TITLES[s], loc="left")
    axes[0][0].legend(loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure_ess_final_fit_waterfall.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def trajectory_figure(runs: pd.DataFrame, out: Path, args: dict,
                      scenario: str = "single_meal") -> None:
    g = runs[runs["scenario"] == scenario]
    if g.empty:
        return
    noisy = args["noise_sd"] > 0
    problem, theta0, names = build_problem(scenario, 0.0, 0)
    example = dataset_for(scenario, int(g["run"].min()), args)[0] if noisy else problem
    initial = {r: dataset_for(scenario, int(r), args)[0].initial_glucose[0]
               for r in g["run"].unique()} if noisy else {}
    cfg = ModelConfig()
    fine = np.linspace(0, TIMES_H[-1], 181)
    fig, (ax_g, ax_i) = plt.subplots(1, 2, figsize=(11, 3.9))
    for m in METHODS:
        gm = g[g["method"] == m]
        for k, (_, row) in enumerate(gm.iterrows()):
            th = row[list(names)].to_numpy(dtype=float)
            g0 = initial.get(row["run"], problem.initial_glucose[0])
            delay = float(row["tau1"])
            # simulate_meal keeps t_eval up to 1e-10 past the delay, which solve_ivp
            # rejects; move the delay just past such a grid point (changes < 1e-9 h).
            close = fine[(fine > delay) & (fine <= delay + 1e-9)]
            if len(close):
                delay = float(close[0]) + 1e-9
            states = simulate_meal(fine, th[:5], row["A1"], delay, g0,
                                   REFERENCE_GLUCOSE, cfg)
            kw = dict(color=COLORS[m], lw=1.0, alpha=0.35, label=m if k == 0 else None)
            ax_g.plot(60 * fine, states[:, 1], **kw)
            ax_i.plot(60 * fine, cfg.basal_insulin + states[:, 2], **kw)
    t0 = dict(zip(names, theta0))
    truth = simulate_meal(fine, theta0[:5], t0["A1"], t0["tau1"], problem.initial_glucose[0],
                          REFERENCE_GLUCOSE, cfg)
    if noisy:
        ax_g.plot(60 * fine, truth[:, 1], color=INK, lw=2, ls="--", label="true θ₀ (noise-free)",
                  zorder=5)
        ax_g.plot(60 * TIMES_H, example.glucose[0], "o", ms=5, color=INK, zorder=6,
                  label=f"example noisy CGM (σ = {args['noise_sd']:g})", markeredgecolor=SURFACE)
    else:
        ax_g.plot(60 * TIMES_H, problem.glucose[0], "o", ms=5, color=INK,
                  label="synthetic CGM (θ₀)", zorder=5, markeredgecolor=SURFACE)
    ax_i.plot(60 * fine, cfg.basal_insulin + truth[:, 2], color=INK, lw=2, ls="--",
              label="true θ₀", zorder=5)
    ax_g.set_title("Observed output G₂ (meal 1)", loc="left")
    ax_i.set_title("Hidden effective insulin I (meal 1)", loc="left")
    ax_g.set_ylabel("glucose (mg/dL)")
    ax_i.set_ylabel("effective insulin (dimensionless)")
    for ax in (ax_g, ax_i):
        ax.set_xlabel("minutes after meal")
    for ax in (ax_g, ax_i):
        leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=8)
        for line in leg.get_lines():
            line.set_alpha(1.0)
            line.set_linewidth(2.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure_ess_{scenario}_trajectories.{ext}", dpi=200,
                    bbox_inches="tight")
    plt.close(fig)


def report(summary: pd.DataFrame, out: Path, args: dict) -> None:
    params = list(KINETIC) + ["beta2"]
    noisy = args["noise_sd"] > 0
    table = summary.copy()
    header = ["Scenario", "Method", "Runs"] + [f"ARE {LABELS[p]} (%)" for p in params] + [
        "ARE mean kinetic (%)", "Recovered θ₀ (<1%)", "Recovered θ₀ (<5%)",
        "Recovered θ₀ (<10%)", "Reached best-known min",
        "Median RMSE at θ₀" if noisy else "Fits data (RMSE<0.01)",
        "Median RMSE", "Median time (s)"]
    lines = [f"Data: {data_label(args)}. ARE_k = 100%·mean_r |θ̂_k − θ₀_k|/θ₀_k.", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for _, r in table.iterrows():
        ref = r["method"] == REFERENCE_METHOD
        vals = [str(r["scenario"]), f"*{r['method']}*" if ref else str(r["method"]),
                str(int(r["runs"]))]
        vals += [f"{r[f'ARE_{p}_%']:.3g}" for p in params]
        vals += [f"{r['ARE_kinetic_mean_%']:.3g}",
                 f"{100 * r['recovered_theta0_(all_kinetic_RE<1%)']:.0f}%",
                 f"{100 * r['recovered_theta0_(all_kinetic_RE<5%)']:.0f}%",
                 f"{100 * r['recovered_theta0_(all_kinetic_RE<10%)']:.0f}%",
                 "–" if ref else f"{100 * r['reached_best_known_min']:.0f}%",
                 (f"{r['median_RMSE_at_theta0_mg_dl']:.2f}" if noisy
                  else f"{100 * r['fits_data_(RMSE<0.01_mg/dL)']:.0f}%"),
                 f"{r['median_RMSE_mg_dl']:.2f}" if noisy else f"{r['median_RMSE_mg_dl']:.1e}",
                 "–" if ref else f"{r['median_time_s']:.1f}"]
        lines.append("| " + " | ".join(vals) + " |")
    (out / "are_table.md").write_text("\n".join(lines) + "\n")

    tex = [r"\begin{tabular}{llr" + "r" * (len(params) + 1) + "rr}", r"\toprule",
           "Scenario & Method & Runs & " + " & ".join(
               [r"$\alpha$", r"$\beta_0$", r"$\beta_1$", r"$\gamma$", r"$\delta$",
                r"$\beta_2$"]) + r" & Mean & Rec.\ $<1\%$ & Rec.\ $<5\%$ \\", r"\midrule"]
    for _, r in table.iterrows():
        tex.append(" & ".join(
            [str(r["scenario"]).replace("_", " "), str(r["method"]), str(int(r["runs"]))]
            + [f"{r[f'ARE_{p}_%']:.3g}" for p in params]
            + [f"{r['ARE_kinetic_mean_%']:.3g}",
               f"{100 * r['recovered_theta0_(all_kinetic_RE<1%)']:.0f}\\%",
               f"{100 * r['recovered_theta0_(all_kinetic_RE<5%)']:.0f}\\%"]) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "are_table.tex").write_text("\n".join(tex) + "\n")


def compare(dirs: list[Path], out: Path) -> None:
    """ARE by noise level: table (csv/md) and small-multiple figure."""
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for d in dirs:
        sm = pd.read_csv(d / "summary.csv")
        sm.insert(0, "noise_sd_mg_dl", load_config(d)["noise_sd"])
        single = sm.groupby("scenario")["method"].transform("nunique").eq(1)
        sm.loc[single, "reached_best_known_min"] = np.nan  # trivially 100% with one method
        frames.append(sm)
    allsum = pd.concat(frames, ignore_index=True).sort_values(
        ["scenario", "noise_sd_mg_dl"], kind="stable")
    allsum.to_csv(out / "are_by_noise.csv", index=False)
    params = list(KINETIC) + ["beta2"]
    lines = []
    for s in [x for x in SCENARIOS if x in set(allsum["scenario"])]:
        lines += [f"### {TITLES[s]}", "",
                  "| σ (mg/dL) | Method | " + " | ".join(f"ARE {LABELS[p]} (%)" for p in params)
                  + " | Mean kinetic (%) | Recovered <10% | Reached best-known |",
                  "|" + "---|" * (len(params) + 5)]
        for _, r in allsum[allsum["scenario"] == s].iterrows():
            ref = r["method"] == REFERENCE_METHOD
            lines.append("| " + " | ".join(
                [f"{r['noise_sd_mg_dl']:g}", f"*{r['method']}*" if ref else r["method"]]
                + [f"{r[f'ARE_{p}_%']:.3g}" for p in params]
                + [f"{r['ARE_kinetic_mean_%']:.3g}",
                   f"{100 * r.get('recovered_theta0_(all_kinetic_RE<10%)', np.nan):.0f}%",
                   "–" if ref or not np.isfinite(r.get('reached_best_known_min', np.nan))
                   else f"{100 * r['reached_best_known_min']:.0f}%"]) + " |")
        lines.append("")
    (out / "are_by_noise.md").write_text("\n".join(lines))

    _style()
    scen = [x for x in SCENARIOS if x in set(allsum["scenario"])]
    fig, axes = plt.subplots(len(scen), len(params), figsize=(2.35 * len(params), 2.5 * len(scen)),
                             squeeze=False, sharex=True)
    styles = dict(COLORS)
    styles[REFERENCE_METHOD] = INK
    for i, s in enumerate(scen):
        for j, p in enumerate(params):
            ax = axes[i][j]
            for m in METHODS + [REFERENCE_METHOD]:
                g = allsum[(allsum["scenario"] == s) & (allsum["method"] == m)]
                if g.empty:
                    continue
                # NaN at levels this method was not run at breaks the line there
                g = (g.set_index("noise_sd_mg_dl")[f"ARE_{p}_%"]
                     .reindex(sorted(allsum["noise_sd_mg_dl"].unique())))
                ax.plot(g.index, np.maximum(g.to_numpy(), 1e-4), marker="o", ms=4,
                        lw=2 if m != REFERENCE_METHOD else 1.5, color=styles[m],
                        ls="-" if m != REFERENCE_METHOD else "--",
                        label=m if (i, j) == (0, 0) else None,
                        markeredgecolor=SURFACE, markeredgewidth=0.5)
            ax.set_yscale("log")
            levels = sorted(allsum["noise_sd_mg_dl"].unique())
            ax.set_xscale("symlog", linthresh=0.1, linscale=0.6)
            ax.set_xticks(levels, [f"{v:g}" for v in levels], fontsize=7)
            ax.minorticks_off()
            ax.set_title(LABELS[p], loc="left")
            if j == 0:
                ax.set_ylabel(f"{'1 meal' if s == 'single_meal' else '3 meals'}\nARE (%)")
            if i == len(scen) - 1:
                ax.set_xlabel("noise σ (mg/dL, symlog)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper left", ncol=4,
               bbox_to_anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure_ess_are_by_noise.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print((out / "are_by_noise.md").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("outputs_ess"))
    ap.add_argument("--recovery-methods", nargs="+", default=None,
                    help="methods shown in figure_ess_parameter_recovery (default: all)")
    ap.add_argument("--compare", nargs="+", type=Path,
                    help="combine the summary.csv of several output directories by noise level")
    a = ap.parse_args()
    if a.compare:
        compare(a.compare, a.output)
        return
    files = [a.output / f"runs_{s}.csv" for s in SCENARIOS if (a.output / f"runs_{s}.csv").exists()]
    runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    args = load_config(a.output)
    summary = summarize(runs, a.output)
    _style()
    ratio_figure(runs, a.output, args, a.recovery_methods)
    waterfall_figure(runs, a.output, args)
    trajectory_figure(runs, a.output, args, "single_meal")
    trajectory_figure(runs, a.output, args, "three_meals")
    report(summary, a.output, args)
    print((a.output / "are_table.md").read_text())


if __name__ == "__main__":
    main()
