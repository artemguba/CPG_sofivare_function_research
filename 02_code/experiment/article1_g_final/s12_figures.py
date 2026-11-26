"""F01-F05 and S01/S03 after classifier and factorial fixes. F06 not in main text."""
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
    ATLAS_TYPES, EXT_COLOR, FLEX_COLOR, OKABE_ITO, PKG, T_SWITCH_MS,
    append_log, apply_style, mm, panel, save_fig,
)
from experiment.article1_g_final.s00_setup import current_run
from experiment.article1_g_final.s08_reprocess import SRC_NAME

SRC = "07_figure_source_data"
TYPE_COLOR = {
    "inactive": OKABE_ITO["gray"],
    "unilateral": OKABE_ITO["purple"],
    "irregular": OKABE_ITO["orange"],
    "high_overlap": OKABE_ITO["yellow"],
    "antiphase_peaks": OKABE_ITO["blue"],
    "shifted_peaks": OKABE_ITO["vermillion"],
}


def src(run, name, df):
    Path(run / SRC).mkdir(parents=True, exist_ok=True)
    df.to_csv(run / SRC / f"{name}.csv", index=False)


def _npz(run, path):
    if not path:
        return None
    p = Path(str(path))
    cands = [p, run / str(path), PKG / SRC_NAME / str(path)]
    if "traces/" in str(path).replace("\\", "/"):
        rel = "traces/" + str(path).replace("\\", "/").split("traces/", 1)[1]
        cands.extend([run / rel, PKG / SRC_NAME / rel])
    for c in cands:
        if c.exists() and c.suffix == ".npz":
            z = np.load(c)
            return {"t_ms": z["t_ms"], "F_flex": z["F_flex"], "F_ext": z["F_ext"]}
    return None


def _sensitive(run) -> set[tuple[float, float]]:
    ch = json.loads((run / "06_statistics" / "dt_choice.json").read_text(encoding="utf-8")) if (run / "06_statistics" / "dt_choice.json").exists() else {}
    out = set()
    for lab in ch.get("excluded_from_boundary") or []:
        lab = str(lab).strip("()")
        a, b = [float(x) for x in lab.split(",")]
        out.add((a, b))
    st = ch.get("status") or {}
    for lab, info in st.items():
        if info.get("sensitive_or_unconfirmed") and lab != "(0,0)":
            lab2 = str(lab).strip("()")
            a, b = [float(x) for x in lab2.split(",")]
            out.add((a, b))
    return out


def fig_map(run, pts: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=mm(180, 92))
    n_typ = int(pts["n_runs"].median()) if "n_runs" in pts and len(pts) else 0
    for ax, lim, letter in zip(axes, (200.0, 50.0), "ab"):
        ax.set_xlim(-2, lim + 2)
        ax.set_ylim(-2, lim + 2)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$J_F$ (model current units)")
        ax.set_ylabel(r"$J_E$ (model current units)")
        g = pts[(pts.i_flex <= lim) & (pts.i_ext <= lim)] if len(pts) else pts
        for _, row in g.iterrows():
            kind = str(row["mode_type"])
            col = TYPE_COLOR.get(kind, "k")
            pmode = float(row["p_mode"]) if np.isfinite(row.get("p_mode", np.nan)) else 0.0
            s = float(np.clip(18 + 50 * pmode, 18, 70))
            mixed = int(row.get("mixed", 0)) == 1
            if mixed:
                ax.scatter([row["i_flex"]], [row["i_ext"]], facecolors="none", edgecolors=[col],
                           s=36, marker="s", linewidths=1.0, zorder=3)
            else:
                ax.scatter([row["i_flex"]], [row["i_ext"]], c=[col], s=s, marker="s",
                           edgecolors="k", linewidths=0.3, zorder=2)
        panel(ax, letter)
    axes[0].set_title("Measured cells only, 0-200", loc="left")
    axes[1].set_title("Low-current zoom", loc="left")
    handles = [Patch(facecolor=TYPE_COLOR[k], edgecolor="k", label=k) for k in ATLAS_TYPES]
    handles.append(Line2D([0], [0], marker="s", color="k", ls="none", mfc="none", ms=6,
                          label="mixed: mode share < 0.70"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.10), frameon=False)
    fig.text(0.5, -0.02,
             f"Filled marker size scales with mode share. Typical n per cell ≈ {n_typ} "
             "(survey n=20; dense diagonal/branch n=100). Unmeasured pairs are not coloured.",
             ha="center", fontsize=7)
    src(run, "figF01_map", pts)
    save_fig(fig, run, "figF01_map")
    plt.close(fig)


def fig_diag(run, pts: pd.DataFrame):
    g = pts[np.isclose(pts["i_flex"], pts["i_ext"])].sort_values("i_flex") if len(pts) else pts
    g = g[(g["i_flex"] >= 30) & (g["i_flex"] <= 50)].copy() if len(g) else g
    if g.empty:
        return
    sens = _sensitive(run)
    fig, axes = plt.subplots(5, 1, figsize=mm(125, 175), sharex=True)
    x = g["i_flex"].to_numpy()
    mark = np.array([(float(a), float(a)) in sens for a in x])
    series = [
        (axes[0], "freq_median", "freq_lo", "freq_hi", "frequency (Hz)"),
        (axes[1], "C_median", "C_lo", "C_hi", "overlap C"),
        (axes[2], "peak_err_median", "peak_err_lo", "peak_err_hi", r"peak antiphase error (deg)"),
        (axes[3], "wflex_median", "wflex_lo", "wflex_hi", "flex pulse width (ms)"),
        (axes[4], "wext_median", "wext_lo", "wext_hi", "ext pulse width (ms)"),
    ]
    for ax, med, lo, hi, ylab in series:
        if med not in g.columns:
            ax.set_ylabel(ylab)
            continue
        y, ylo, yhi = g[med].to_numpy(), g[lo].to_numpy(), g[hi].to_numpy()
        ax.errorbar(x[~mark], y[~mark], yerr=[y[~mark] - ylo[~mark], yhi[~mark] - y[~mark]],
                    fmt="k.-", capsize=2, label="dt confirmed")
        if mark.any():
            ax.errorbar(x[mark], y[mark], yerr=[y[mark] - ylo[mark], yhi[mark] - y[mark]],
                        fmt="o", color=OKABE_ITO["orange"], capsize=2, label="dt unconfirmed")
        ax.set_ylabel(ylab)
    axes[1].axhline(0.25, color="0.6", ls="--", lw=0.6)
    axes[-1].set_xlabel(r"$J_F=J_E$ (model units)")
    for ax, let in zip(axes, "abcde"):
        panel(ax, let)
    axes[0].legend(frameon=False, fontsize=7)
    src(run, "figF02_diag", g.assign(dt_unconfirmed=mark))
    save_fig(fig, run, "figF02_diag")
    plt.close(fig)


def fig_fact(run):
    p = run / "06_statistics" / "factorial_2x2_cells.csv"
    if not p.exists():
        return
    cells = pd.read_csv(p)
    ctrl_p = run / "06_statistics" / "factorial_noise_controls.csv"
    ctrl = pd.read_csv(ctrl_p) if ctrl_p.exists() else pd.DataFrame()
    order = ["Iold_Sold", "Inew_Sold", "Iold_Snew", "Inew_Snew"]
    fig, axes = plt.subplots(1, 2, figsize=mm(180, 78), sharey=True)
    titles = {"fe": r"(120,120) $\leftrightarrow$ (190,50)", "ef": r"(120,120) $\leftrightarrow$ (50,190)"}
    for ax, br, let in zip(axes, ("fe", "ef"), "ab"):
        g = cells[cells["branch"] == br].copy()
        g["condition"] = pd.Categorical(g["condition"], order, ordered=True)
        g = g.sort_values("condition")
        x = np.arange(len(g))
        ax.errorbar(x, g["C_median"], yerr=[g["C_median"] - g["C_lo"], g["C_hi"] - g["C_median"]],
                    fmt="k.", capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(["I old\nσ old", "I new\nσ old", "I old\nσ new", "I new\nσ new"], fontsize=7)
        ax.set_title(titles[br], loc="left")
        ax.set_ylabel("C median (bootstrap 95% CI)" if let == "a" else "")
        panel(ax, let)
    src(run, "figF03_fact", cells)
    save_fig(fig, run, "figF03_fact")
    plt.close(fig)
    if len(ctrl):
        fig, ax = plt.subplots(figsize=mm(140, 55))
        x = np.arange(len(ctrl))
        ax.errorbar(x, ctrl["C_median"],
                    yerr=[ctrl["C_median"] - ctrl["C_lo"], ctrl["C_hi"] - ctrl["C_median"]],
                    fmt="k.", capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels(ctrl["condition"].astype(str), rotation=35, ha="right", fontsize=6)
        ax.set_ylabel("C (noise-off / σ=0.05 controls)")
        ax.set_title("Zero and near-zero noise, shown separately from the 2×2", loc="left")
        src(run, "figF03_noise_controls", ctrl)
        save_fig(fig, run, "figF03_noise_controls", supplement=True)
        plt.close(fig)


def fig_early(run):
    p = run / "06_statistics" / "representative_switches.json"
    if not p.exists():
        return
    reps = json.loads(p.read_text(encoding="utf-8"))["points"][:4]
    n = max(len(reps), 1)
    fig, axes = plt.subplots(n, 1, figsize=mm(170, 30 * n + 10), sharex=True)
    if n == 1:
        axes = [axes]
    parts = []
    for ax, r in zip(axes, reps):
        rec = _npz(run, r.get("trace"))
        if rec is None:
            ax.set_title(f"{r.get('pair')} (trace missing)", loc="left")
            continue
        t0 = T_SWITCH_MS
        m = (rec["t_ms"] >= t0 - 200) & (rec["t_ms"] <= t0 + 2500)
        t = rec["t_ms"][m] / 1000.0
        ax.plot(t, rec["F_flex"][m], color=FLEX_COLOR, lw=0.7, label="flexor $F_F$")
        ax.plot(t, rec["F_ext"][m], color=EXT_COLOR, lw=0.7, label="extensor $F_E$")
        ax.axvline(t0 / 1000.0, color="k", lw=0.8)
        ax.axvspan(t0 / 1000.0, (t0 + 400) / 1000.0, color="0.85", lw=0)
        ax.set_ylabel("force (model units)")
        ax.set_title(f"{r['pair']}  seed {r['noise_seed']}  (switch at {t0/1000:.1f} s)", loc="left")
        parts.append(pd.DataFrame({"pair": r["pair"], "t_s": t, "F_flex": rec["F_flex"][m], "F_ext": rec["F_ext"][m]}))
    axes[-1].set_xlabel("time (s)")
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    if parts:
        src(run, "figF04_early", pd.concat(parts, ignore_index=True))
    save_fig(fig, run, "figF04_early")
    plt.close(fig)


def fig_cycles(run):
    p = run / "06_statistics" / "switch_cycle_bands.csv"
    if not p.exists():
        return
    bands = pd.read_csv(p)
    pairs = [x for x in bands["pair"].unique() if not str(x).startswith("sham_")][:4]
    fig, axes = plt.subplots(2, max(len(pairs), 1), figsize=mm(44 * max(len(pairs), 1) + 18, 95), squeeze=False)
    stat = pd.read_csv(run / "06_statistics" / "switch_summary.csv") if (run / "06_statistics" / "switch_summary.csv").exists() else pd.DataFrame()
    for col, pair in enumerate(pairs):
        for row, (metric, ylab) in enumerate((("C", "C"), ("period_ms", "period (ms)"))):
            ax = axes[row, col]
            g = bands[(bands["pair"] == pair) & (bands["metric"] == metric) & (bands["sham"] == 0)]
            if len(g):
                ax.fill_between(g["cycle_index"], g["lo"], g["hi"], color="0.75", lw=0, label="switch 95% CI")
                ax.plot(g["cycle_index"], g["median"], "k-", label="switch median")
            gs = bands[(bands["metric"] == metric) & (bands["sham"] == 1)]
            # sham of this pair's endpoint if present as separate pair name
            if len(gs):
                # overlay mean of sham bands with same metric (may be multiple sham pairs)
                for sp, sg in gs.groupby("pair"):
                    ax.plot(sg["cycle_index"], sg["median"], color=OKABE_ITO["sky"], lw=0.8, alpha=0.85,
                            label="sham" if sp == list(gs["pair"].unique())[0] else None)
            if len(stat):
                hit = stat[stat["pair"] == pair]
                if len(hit) and metric == "C" and np.isfinite(hit.iloc[0].get("stat_C_median", np.nan)):
                    ax.axhline(float(hit.iloc[0]["stat_C_median"]), color=OKABE_ITO["green"], ls="--", lw=0.8,
                               label="stationary end")
            ax.set_title(pair if row == 0 else "", loc="left", fontsize=7)
            if col == 0:
                ax.set_ylabel(ylab)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=6)
        axes[-1, col].set_xlabel("cycle after switch (independent runs)")
    src(run, "figF05_cycles", bands)
    save_fig(fig, run, "figF05_cycles")
    plt.close(fig)


def fig_supp(run):
    p = run / "04_numerics" / "dt_convergence.csv"
    if p.exists():
        g = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=mm(160, 60))
        cols = {"pass": OKABE_ITO["green"], "pass_rest": OKABE_ITO["green"],
                "fail": OKABE_ITO["vermillion"], "undefined": OKABE_ITO["orange"]}
        ymap = {"pass": 1.0, "pass_rest": 0.85, "undefined": 0.5, "fail": 0.0}
        ax.scatter(np.arange(len(g)), [ymap.get(s, 0.5) for s in g["overall"]],
                   c=[cols.get(s, "k") for s in g["overall"]], s=36)
        ax.set_yticks([0, 0.5, 0.85, 1.0])
        ax.set_yticklabels(["fail", "undefined", "pass_rest", "pass"])
        ax.set_xticks(np.arange(len(g)))
        labs = [f"JF={a:g},JE={b:g}\ndt {c:g} vs {f:g}" for a, b, c, f in zip(g.i_flex, g.i_ext, g.dt_coarse, g.dt_fine)]
        ax.set_xticklabels(labs, rotation=55, ha="right", fontsize=5.5)
        ax.set_ylabel("dt verdict (CI inside TOL)")
        fig.subplots_adjust(bottom=0.38)
        src(run, "figS01_dt", g)
        save_fig(fig, run, "figS01_dt", supplement=True)
        plt.close(fig)
    p2 = run / "03_tests" / "synth_measure.csv"
    if p2.exists():
        g = pd.read_csv(p2)
        fig, ax = plt.subplots(figsize=mm(140, 50))
        ax.bar(np.arange(len(g)), g["pass"].astype(int), color="0.4")
        ax.set_xticks(np.arange(len(g)))
        ax.set_xticklabels(g["test"], rotation=40, ha="right", fontsize=6)
        ax.set_ylabel("pass")
        fig.subplots_adjust(bottom=0.32)
        src(run, "figS02_synth", g)
        save_fig(fig, run, "figS02_synth", supplement=True)
        plt.close(fig)
    p3 = run / "06_statistics" / "class_sensitivity.csv"
    if p3.exists():
        g = pd.read_csv(p3)
        fig, ax = plt.subplots(figsize=mm(145, 58))
        g = g.copy()
        g["combo"] = [f"C={c:g}, pe={pe:g}" for c, pe in zip(g["C_max"], g["peak_err_max"])]
        x = np.arange(len(g))
        for col, lab, colr in (
            ("share_high_overlap", "high_overlap", OKABE_ITO["yellow"]),
            ("share_antiphase_peaks", "antiphase_peaks", OKABE_ITO["blue"]),
            ("share_shifted_peaks", "shifted_peaks", OKABE_ITO["vermillion"]),
            ("share_unilateral", "unilateral", OKABE_ITO["purple"]),
            ("share_inactive", "inactive", OKABE_ITO["gray"]),
        ):
            if col in g.columns:
                ax.plot(x, g[col], ".-", color=colr, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels(g["combo"], rotation=40, ha="right", fontsize=6)
        ax.set_ylabel("share of map runs")
        ax.set_xlabel("frozen-threshold combination (C max, peak-error max deg)")
        ax.legend(frameon=False, fontsize=7, ncol=2)
        fig.subplots_adjust(bottom=0.28)
        src(run, "figS03_sens", g)
        save_fig(fig, run, "figS03_sens", supplement=True)
        plt.close(fig)


def write_captions(run):
    text = """# Captions (G 18:24 revision)

Currents are in model units. Only measured (J_F, J_E) cells are drawn.

**Fig. F01.** Modal class of muscle-force output on the measured 0–200 grid (a) and a low-current zoom (b). Colour = modal class among independent runs at that cell (inactive = both muscles below the amplitude threshold; unilateral = exactly one muscle active). Filled-marker size scales with the modal share. Open squares: mixed cells (modal share < 0.70). Survey cells typically n=20; dense diagonal and pre-registered branch cells n=100. Unmeasured pairs are left blank.

**Fig. F02.** Diagonal 30–50: bootstrap 95% CI of the cross-run median of frequency, overlap C, peak antiphase error, and flexor/extensor pulse widths. Orange markers: cells whose production step 0.0125 ms did not pass the frozen CI-in-tolerance comparison. The panels describe a continuous change along the observed interval; they are not evidence of a sharp boundary or a change of mechanism at C=0.25.

**Fig. F03.** Factorial 2×2 of mean currents × noise vector. (a) branch (120,120)↔(190,50); (b) branch (120,120)↔(50,190). Four conditions per panel: (I_old,σ_old), (I_new,σ_old), (I_old,σ_new), (I_new,σ_new), n=100 each. Median C with bootstrap 95% CI. Zero and near-zero noise controls are not mixed into this figure (see supplement).

**Fig. F04.** Example force traces (nearest to the cross-run median of early C; tie → lower seed). Blue: flexor F_F; vermillion: extensor F_E. Vertical line: current switch. Grey band: 0–400 ms after the switch (raw forces). Units: force in model units, time in seconds.

**Fig. F05.** Group cycle-index trajectories after the switch. Black: median across independent realizations with bootstrap 95% CI. Sky: sham of the same endpoint. Dashed green: stationary map median at the endpoint. The statistical unit is the realization, not the cycle.

F06 (settle-time / Kaplan–Meier) is omitted from the main text: the previous settle rule failed independent sham at (42,42), and no replacement rule was frozen then tested.

**S01.** dt comparisons: pass only if the entire 95% CI of the difference lies inside frozen tolerances. pass_rest: rest class stable while frequency/C/phase are undefined. Labels: (J_F, J_E) and the two steps compared.

**S02.** Synthetic measurement tests, including exact C=0, 0° peak error, unilateral, both-inactive, frequency drift, and a mid-record switch.

**S03.** Class-share sensitivity to the C and peak-error thresholds (other irregular rules frozen). Horizontal axis: threshold combination, not an unnamed index.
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
    fig_supp(run)
    write_captions(run)
    append_log(run, "s12: figures")


if __name__ == "__main__":
    main()
