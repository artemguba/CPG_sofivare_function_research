"""Main and supplement figures. 95% CI of estimates, not raw percentiles as CI."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiment.article1_g_final.common import (
    ATLAS_TYPES, EXT_COLOR, FLEX_COLOR, OKABE_ITO, T_SWITCH_MS, append_log, apply_style, mm, panel, save_fig,
)
from experiment.article1_g_final.s00_setup import current_run
from experiment.article1_g_final.stats import bootstrap_median_ci

SRC = "07_figure_source_data"
TYPE_COLOR = {
    "inactive": OKABE_ITO["gray"], "irregular": OKABE_ITO["orange"],
    "high_overlap": OKABE_ITO["yellow"], "antiphase_peaks": OKABE_ITO["blue"],
    "shifted_peaks": OKABE_ITO["vermillion"],
}


def src(run, name, df):
    Path(run / SRC).mkdir(parents=True, exist_ok=True)
    df.to_csv(run / SRC / f"{name}.csv", index=False)


def _npz(path):
    p = Path(str(path)) if path else Path()
    if not path or not p.exists():
        return None
    z = np.load(p)
    return {"t_ms": z["t_ms"], "F_flex": z["F_flex"], "F_ext": z["F_ext"]}


def fig_map(run, pts: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=mm(180, 88))
    for ax, lim, letter in zip(axes, (200.0, 50.0), "ab"):
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$J_F$")
        ax.set_ylabel(r"$J_E$")
        g = pts[(pts.i_flex <= lim) & (pts.i_ext <= lim)] if len(pts) else pts
        for kind, sub in g.groupby("mode_type"):
            s = np.clip(18 + 40 * sub["p_mode"].fillna(0), 18, 64)
            face = [TYPE_COLOR.get(str(k), "k") for k in sub["mode_type"]]
            mixed = sub["mixed"].astype(int) == 1 if "mixed" in sub.columns else pd.Series(False, index=sub.index)
            ax.scatter(sub.loc[~mixed, "i_flex"], sub.loc[~mixed, "i_ext"], c=[TYPE_COLOR.get(str(k), "k") for k in sub.loc[~mixed, "mode_type"]],
                       s=s[~mixed] if hasattr(s, "__getitem__") else s, marker="s", edgecolors="k", linewidths=0.3)
            ax.scatter(sub.loc[mixed, "i_flex"], sub.loc[mixed, "i_ext"], facecolors="none",
                       edgecolors=[TYPE_COLOR.get(str(k), "k") for k in sub.loc[mixed, "mode_type"]],
                       s=36, marker="s", linewidths=1.0)
        panel(ax, letter)
    axes[0].set_title("0-200, only measured cells", loc="left")
    axes[1].set_title("zoom low-I", loc="left")
    handles = [Patch(facecolor=TYPE_COLOR[k], edgecolor="k", label=k) for k in ATLAS_TYPES]
    handles.append(Line2D([0], [0], marker="s", color="k", ls="none", mfc="none", ms=6, label="mixed p_mode<0.70"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08), frameon=False)
    src(run, "figF01_map", pts)
    save_fig(fig, run, "figF01_map")
    plt.close(fig)


def fig_diag(run, pts: pd.DataFrame):
    g = pts[np.isclose(pts["i_flex"], pts["i_ext"])].sort_values("i_flex") if len(pts) else pts
    g = g[(g["i_flex"] >= 30) & (g["i_flex"] <= 50)] if len(g) else g
    if g.empty:
        return
    fig, axes = plt.subplots(4, 1, figsize=mm(120, 150), sharex=True)
    x = g["i_flex"]
    axes[0].errorbar(x, g["freq_median"], yerr=[g["freq_median"] - g["freq_lo"], g["freq_hi"] - g["freq_median"]], fmt="k.-", capsize=2)
    axes[0].set_ylabel("f, Hz")
    axes[1].errorbar(x, g["C_median"], yerr=[g["C_median"] - g["C_lo"], g["C_hi"] - g["C_median"]], fmt="k.-", capsize=2)
    axes[1].axhline(0.25, color="0.6", ls="--", lw=0.6)
    axes[1].set_ylabel("C")
    axes[2].errorbar(x, g["peak_err_median"], yerr=[g["peak_err_median"] - g["peak_err_lo"], g["peak_err_hi"] - g["peak_err_median"]], fmt="k.-", capsize=2)
    axes[2].set_ylabel(r"$|\phi_{peak}-180|$")
    axes[3].plot(x, g["wflex_median"], ".-", color=FLEX_COLOR)
    axes[3].plot(x, g["wext_median"], ".-", color=EXT_COLOR)
    axes[3].set_ylabel("width, ms")
    axes[3].set_xlabel(r"$J_F=J_E$")
    for ax, let in zip(axes, "abcd"):
        panel(ax, let)
    src(run, "figF02_diag", g)
    save_fig(fig, run, "figF02_diag")
    plt.close(fig)


def fig_fact(run):
    p = run / "05_processed" / "factorial_points.csv"
    if not p.exists():
        return
    g = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=mm(140, 70))
    x = np.arange(len(g))
    if "C_median" in g:
        ax.errorbar(x, g["C_median"], yerr=[g["C_median"] - g["C_lo"], g["C_hi"] - g["C_median"]], fmt="k.", capsize=2)
    ax.set_xticks(x)
    labs = [f"({a:g},{b:g})\n{s}" for a, b, s in zip(g["i_flex"], g["i_ext"], g.get("stage", g.get("mode_type", "")))]
    ax.set_xticklabels(labs, rotation=40, ha="right", fontsize=6)
    ax.set_ylabel("C median (bootstrap 95% CI)")
    src(run, "figF03_fact", g)
    save_fig(fig, run, "figF03_fact")
    plt.close(fig)


def fig_early(run):
    p = run / "06_statistics" / "representative_switches.json"
    if not p.exists():
        return
    reps = json.loads(p.read_text(encoding="utf-8"))["points"][:4]
    fig, axes = plt.subplots(len(reps), 1, figsize=mm(170, 28 * max(len(reps), 1) + 8), sharex=True, sharey=True)
    if len(reps) == 1:
        axes = [axes]
    parts = []
    for ax, r in zip(axes, reps):
        rec = _npz(r.get("trace"))
        if rec is None:
            continue
        t0 = T_SWITCH_MS
        m = (rec["t_ms"] >= t0 - 200) & (rec["t_ms"] <= t0 + 2500)
        t = rec["t_ms"][m] / 1000.0
        ax.plot(t, rec["F_flex"][m], color=FLEX_COLOR, lw=0.6)
        ax.plot(t, rec["F_ext"][m], color=EXT_COLOR, lw=0.6)
        ax.axvline(t0 / 1000.0, color="k", lw=0.7)
        ax.axvspan(t0 / 1000.0, (t0 + 400) / 1000.0, color="0.85", lw=0)
        ax.set_title(f"{r['pair']} seed {r['noise_seed']}", loc="left")
        parts.append(pd.DataFrame({"pair": r["pair"], "t_s": t, "F_flex": rec["F_flex"][m], "F_ext": rec["F_ext"][m]}))
    if parts:
        src(run, "figF04_early", pd.concat(parts, ignore_index=True))
    save_fig(fig, run, "figF04_early")
    plt.close(fig)


def fig_cycles(run):
    p = run / "05_processed" / "switch_cycles.csv"
    if not p.exists():
        return
    cyc = pd.read_csv(p)
    pairs = [x for x in cyc["pair"].unique() if not str(x).startswith("sham_") and not str(x).startswith("fact_")][:4]
    fig, axes = plt.subplots(2, max(len(pairs), 1), figsize=mm(42 * max(len(pairs), 1) + 16, 90), squeeze=False)
    bands = []
    for col, pair in enumerate(pairs):
        g = cyc[(cyc["pair"] == pair) & (cyc["sham"] == 0)]
        for row, (metric, ylab) in enumerate((("C", "C"), ("period_ms", "period, ms"))):
            ax = axes[row, col]
            xs, med, lo, hi = [], [], [], []
            for ci, sub in g.groupby("cycle_index"):
                m, l, h = bootstrap_median_ci(sub[metric].to_numpy(), n_boot=400, seed=int(ci) + 1)
                xs.append(ci)
                med.append(m)
                lo.append(l)
                hi.append(h)
            ax.fill_between(xs, lo, hi, color="0.75", lw=0)
            ax.plot(xs, med, "k-")
            ax.set_title(pair if row == 0 else "", loc="left")
            if col == 0:
                ax.set_ylabel(ylab)
            bands.append(pd.DataFrame({"pair": pair, "cycle_index": xs, "metric": metric, "median": med, "lo": lo, "hi": hi}))
        axes[-1, col].set_xlabel("cycle")
    if bands:
        src(run, "figF05_cycles", pd.concat(bands, ignore_index=True))
    save_fig(fig, run, "figF05_cycles")
    plt.close(fig)


def fig_km(run):
    p = run / "06_statistics" / "switch_summary.csv"
    sp = run / "05_processed" / "switch_runs.csv"
    if not p.exists() or not sp.exists():
        return
    s = pd.read_csv(p)
    sw = pd.read_csv(sp)
    fig, axes = plt.subplots(1, 2, figsize=mm(170, 70))
    x = np.arange(len(s))
    axes[0].bar(x, s["p_settled"], color=OKABE_ITO["blue"],
                yerr=[s["p_settled"] - s["p_lo"], s["p_hi"] - s["p_settled"]], capsize=2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(s["pair"], rotation=30, ha="right")
    axes[0].set_ylabel("P(settled) Wilson 95%")
    panel(axes[0], "a")
    g0 = sw[(sw["sham"] == 0) & (sw["noise_mode"] == "relative")]
    tmax = 20000
    for pair, g in g0.groupby("pair"):
        times = np.sort(g.loc[g["settled"] == 1, "t_confirm_ms"].dropna().to_numpy())
        n = len(g)
        if n == 0:
            continue
        xs = np.concatenate([[0], times, [tmax]])
        ys = np.concatenate([[0], np.arange(1, len(times) + 1) / n, [len(times) / n]])
        axes[1].step(xs / 1000.0, ys, where="post", label=pair)
    axes[1].set_xlabel("t after switch, s")
    axes[1].set_ylabel("fraction confirmed")
    axes[1].legend(fontsize=6, ncol=2)
    panel(axes[1], "b")
    src(run, "figF06_km", s)
    save_fig(fig, run, "figF06_km")
    plt.close(fig)


def fig_supp(run):
    p = run / "04_numerics" / "dt_convergence.csv"
    if p.exists():
        g = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=mm(140, 55))
        cols = {"pass": OKABE_ITO["green"], "fail": OKABE_ITO["vermillion"], "undefined": OKABE_ITO["orange"]}
        ax.scatter(np.arange(len(g)), [1 if s == "pass" else 0 if s == "fail" else 0.5 for s in g["overall"]],
                   c=[cols.get(s, "k") for s in g["overall"]])
        ax.set_xticks(np.arange(len(g)))
        ax.set_xticklabels([f"({a:g},{b:g})\n{c}/{f}" for a, b, c, f in zip(g.i_flex, g.i_ext, g.dt_coarse, g.dt_fine)],
                           rotation=40, ha="right", fontsize=6)
        src(run, "figS01_dt", g)
        save_fig(fig, run, "figS01_dt", supplement=True)
        plt.close(fig)
    p2 = run / "03_tests" / "synth_measure.csv"
    if p2.exists():
        g = pd.read_csv(p2)
        fig, ax = plt.subplots(figsize=mm(120, 45))
        ax.bar(np.arange(len(g)), g["pass"].astype(int), color="0.4")
        ax.set_xticks(np.arange(len(g)))
        ax.set_xticklabels(g["test"], rotation=25, ha="right")
        src(run, "figS02_synth", g)
        save_fig(fig, run, "figS02_synth", supplement=True)
        plt.close(fig)
    p3 = run / "06_statistics" / "class_sensitivity.csv"
    if p3.exists():
        g = pd.read_csv(p3)
        fig, ax = plt.subplots(figsize=mm(130, 50))
        ax.plot(g["share_high_overlap"], ".-", label="high_overlap")
        ax.plot(g["share_antiphase_peaks"], ".-", label="antiphase")
        ax.plot(g["share_shifted_peaks"], ".-", label="shifted")
        ax.legend(frameon=False)
        src(run, "figS03_sens", g)
        save_fig(fig, run, "figS03_sens", supplement=True)
        plt.close(fig)


def write_captions(run):
    text = """# Captions (final G)

Currents in model units. Heat maps colour measured cells only.

**Fig. F01.** Mode class on the measured 0-200 grid and a low-I zoom. Marker saturation encodes mode share; open squares = mixed (p_mode<0.70). n shown in source tables.

**Fig. F02.** Diagonal 34-46: bootstrap 95% CI of the median of frequency, C, peak-phase error, pulse widths. Not a percentile band of raw runs.

**Fig. F03.** Factorial current vs noise: median C with bootstrap 95% CI.

**Fig. F04.** Typical traces (nearest to median early C, lower seed) with the 0-400 ms window shaded. Sham and reverse in source data.

**Fig. F05.** Cycle-index trajectories: bootstrap 95% CI of the cross-run median.

**Fig. F06.** Settled fraction (Wilson) and confirmation curves with right-censoring. If the settle rule failed sham tests, treat times as exploratory.

**S01-S03.** dt CI-in-tolerance verdicts; synthetic measurement tests; class-threshold sensitivity.
"""
    (run / "08_figures_main" / "captions.md").write_text(text, encoding="utf-8")
    (run / "10_manuscript" / "figure_captions.md").write_text(text, encoding="utf-8")


def main() -> None:
    run = current_run()
    apply_style()
    pts = pd.read_csv(run / "05_processed" / "map_points.csv") if (run / "05_processed" / "map_points.csv").exists() else pd.DataFrame()
    if len(pts):
        fig_map(run, pts)
        fig_diag(run, pts)
    fig_fact(run)
    fig_early(run)
    fig_cycles(run)
    fig_km(run)
    fig_supp(run)
    write_captions(run)
    append_log(run, "s06: figures")


if __name__ == "__main__":
    main()
