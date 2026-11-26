"""Rebuild F01-F05 and S01-S03 from closeout tables only."""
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

from experiment.article1_g_closeout.common import (
    ATLAS_TYPES, EARLY_N_AT_1MS, EXT_COLOR, F05_PANELS, FLEX_COLOR,
    OKABE_ITO, T_SWITCH_MS, append_log, apply_style, mm, panel,
)
from experiment.article1_g_closeout.f02_status import (
    consecutive_confirmed_segments, load_production_relative_status, lookup as f02_lookup,
    segment_id_for,
)
from experiment.article1_g_closeout.f05_match import match_sham_row, select_plot_rows
from experiment.article1_g_closeout.paths import load_npz
from experiment.article1_g_closeout.s00_setup import current_run
from experiment.article1_muscle.common import save_fig as _save_fig

TYPE_COLOR = {
    "inactive": OKABE_ITO["gray"], "unilateral": OKABE_ITO["purple"],
    "irregular": OKABE_ITO["orange"], "high_overlap": OKABE_ITO["yellow"],
    "antiphase_peaks": OKABE_ITO["blue"], "shifted_peaks": OKABE_ITO["vermillion"],
}


def src(run, name, df):
    (run / "figure_data").mkdir(parents=True, exist_ok=True)
    (run / "07_figure_source_data").mkdir(parents=True, exist_ok=True)
    df.to_csv(run / "figure_data" / f"{name}.csv", index=False)
    df.to_csv(run / "07_figure_source_data" / f"{name}.csv", index=False)


def save_both(fig, run, stem, supplement=False):
    _save_fig(fig, run, stem, supplement=supplement)


def save_journal(fig, run, stem, width_mm, height_mm, supplement=False):
    root = "09_figures_supplement" if supplement else "08_figures_main"
    dest_dir = run / root / "journal_widths"
    dest_dir.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(width_mm / 25.4, height_mm / 25.4)
    for ext in ("png", "pdf"):
        fig.savefig(dest_dir / f"{stem}_{width_mm}mm.{ext}", dpi=300, facecolor="white",
                    bbox_inches=None, pad_inches=0.02)


def fig_map(run, pts):
    fig, axes = plt.subplots(1, 2, figsize=mm(180, 112), layout="constrained")
    n_med = int(pts["n_runs"].median()) if len(pts) else 0
    n120 = pts[pts["n_runs"].astype(int) == 120] if "n_runs" in pts.columns else pts.iloc[0:0]
    n120_txt = ", ".join(f"({r.i_flex:g},{r.i_ext:g})" for _, r in n120.iterrows()) if len(n120) else "none"
    for ax, lim, letter in zip(axes, (200.0, 50.0), "ab"):
        ax.set_xlim(-4, lim + 4)
        ax.set_ylim(-4, lim + 4)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$J_F$ (model units)")
        ax.set_ylabel(r"$J_E$ (model units)")
        g = pts[(pts.i_flex <= lim) & (pts.i_ext <= lim)]
        for _, row in g.iterrows():
            col = TYPE_COLOR.get(str(row["mode_type"]), "k")
            pmode = float(row["p_mode"]) if np.isfinite(row.get("p_mode", np.nan)) else 0
            s = float(np.clip(16 + 48 * pmode, 16, 64))
            if int(row.get("mixed", 0)) == 1:
                ax.scatter([row.i_flex], [row.i_ext], facecolors="none", edgecolors=[col],
                           s=40, marker="s", linewidths=1.1, zorder=3)
            else:
                ax.scatter([row.i_flex], [row.i_ext], c=[col], s=s, marker="s",
                           edgecolors="k", linewidths=0.25, zorder=2)
        panel(ax, letter)
        ax.set_title("Measured cells only" if letter == "a" else "Low-current zoom", loc="left", fontsize=8)
    handles = [Patch(facecolor=TYPE_COLOR[k], edgecolor="k", label=k.replace("_", " ")) for k in ATLAS_TYPES]
    handles.append(Line2D([0], [0], marker="s", color="k", ls="none", mfc="none", ms=6, label="mixed, p_mode<0.70"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=6.5)
    fig.text(0.5, 0.015,
             f"Marker size = modal share. Survey n=20; dense n=100; four cells n=120: {n120_txt}. "
             f"Typical n={n_med}. Unmeasured pairs blank.",
             ha="center", va="bottom", fontsize=6.5)
    src(run, "figF01_map", pts)
    save_both(fig, run, "figF01_map")
    save_journal(fig, run, "figF01_map", 180, 112)
    plt.close(fig)


def fig_diag(run, pts, choice):
    g = pts[np.isclose(pts.i_flex, pts.i_ext)].sort_values("i_flex")
    g = g[(g.i_flex >= 30) & (g.i_flex <= 50)].copy()
    st = load_production_relative_status(run)
    info = {float(row.i_flex): f02_lookup(st, float(row.i_flex)) for _, row in g.iterrows()}
    conf_js = [j for j, inf in info.items() if inf["dt_confirmed"] == 1]
    segs = consecutive_confirmed_segments(conf_js)
    fig, axes = plt.subplots(3, 1, figsize=mm(85, 150), sharex=True, layout="constrained")
    series = [(axes[0], "freq_median", "freq_lo", "freq_hi", "frequency (Hz)"),
              (axes[1], "C_median", "C_lo", "C_hi", "overlap C"),
              (axes[2], "peak_err_median", "peak_err_lo", "peak_err_hi", "peak antiphase error (deg)")]
    plot_rows = []
    for ax, med, lo, hi, ylab in series:
        for _, row in g.iterrows():
            j = float(row.i_flex)
            inf = info[j]
            sid, connected = segment_id_for(j, segs, inf["mark"])
            plot_rows.append({
                "i_flex": j, "i_ext": float(row.i_ext), "metric": med.replace("_median", ""),
                "median": float(row[med]), "ci_lo": float(row[lo]), "ci_hi": float(row[hi]),
                "dt_confirmed": int(inf["dt_confirmed"]), "line_segment_id": sid, "connected": int(connected),
                "dt_mark": inf["mark"], "dt_overall": inf["overall"],
                "dt_check_source": inf["check_source"],
                "continuous_status": inf["continuous_status"],
                "class_share_status": inf["class_share_status"],
                "n_runs": int(row.get("n_runs", 0)),
                "noise_mode": "relative",
                "dt_pair": "0.0125_vs_0.00625",
            })
        pdf = pd.DataFrame([r for r in plot_rows if r["metric"] == med.replace("_median", "")])
        for sid, sg in pdf[pdf.dt_confirmed == 1].groupby("line_segment_id", sort=True):
            s = sg.sort_values("i_flex")
            yerr = [s["median"] - s["ci_lo"], s["ci_hi"] - s["median"]]
            fmt = "k.-" if int(s["connected"].max()) == 1 else "k."
            ax.errorbar(s["i_flex"], s["median"], yerr=yerr, fmt=fmt, capsize=2, zorder=3,
                        label="dt confirmed" if sid.endswith("seg0") else None)
        failed = pdf[pdf.dt_mark == "failed"].sort_values("i_flex")
        if len(failed):
            yerr = [failed["median"] - failed["ci_lo"], failed["ci_hi"] - failed["median"]]
            ax.errorbar(failed["i_flex"], failed["median"], yerr=yerr, fmt="o",
                        color=OKABE_ITO["orange"], capsize=2, ls="none", zorder=4,
                        label="dt failed")
        unchk = pdf[pdf.dt_mark == "unchecked"].sort_values("i_flex")
        if len(unchk):
            yerr = [unchk["median"] - unchk["ci_lo"], unchk["ci_hi"] - unchk["median"]]
            ax.errorbar(unchk["i_flex"], unchk["median"], yerr=yerr, fmt="s",
                        color="0.45", capsize=2, ls="none", mfc="white", zorder=2,
                        label="dt unchecked")
        ax.set_ylabel(ylab)
        ax.axvspan(37.5, 41.5, color="0.92", lw=0, zorder=0)
    axes[1].axhline(0.25, color="0.6", ls="--", lw=0.6)
    axes[-1].set_xlabel(r"$J_F=J_E$ (model units)")
    fig.legend(handles=[
        Line2D([0], [0], color="k", marker=".", label="dt confirmed (joined only if neighbouring J both PASS)"),
        Line2D([0], [0], color=OKABE_ITO["orange"], marker="o", ls="none", label="dt failed (incl. 38–41); not a boundary"),
        Line2D([0], [0], color="0.45", marker="s", ls="none", mfc="white", label="dt unchecked (no production-pair table row)"),
    ], loc="outside upper center", frameon=False, fontsize=6, ncol=1)
    for ax, let in zip(axes, "abc"):
        panel(ax, let)
    pdata = pd.DataFrame(plot_rows)
    src(run, "figF02_diag", pdata)
    save_both(fig, run, "figF02_diag")
    save_journal(fig, run, "figF02_diag", 85, 150)
    plt.close(fig)
    return pdata


def fig_fact(run):
    p = run / "05_processed" / "factorial_cells.csv"
    if not p.exists():
        return
    cells = pd.read_csv(p)
    order = ["Iold_Sold", "Inew_Sold", "Iold_Snew", "Inew_Snew"]
    fig, axes = plt.subplots(3, 2, figsize=mm(180, 150), sharex="col", layout="constrained")
    titles = {"fe": r"(120,120)$\leftrightarrow$(190,50)", "ef": r"(120,120)$\leftrightarrow$(50,190)"}
    metrics = [("C_median", "C_lo", "C_hi", "C"),
               ("freq_median", "freq_lo", "freq_hi", "frequency (Hz)"),
               ("peak_err_median", "peak_err_lo", "peak_err_hi", "peak error (deg)")]
    for col, br in enumerate(("fe", "ef")):
        g = cells[cells.branch == br].copy()
        g["condition"] = pd.Categorical(g["condition"], order, ordered=True)
        g = g.sort_values("condition")
        x = np.arange(len(g))
        for row, (med, lo, hi, ylab) in enumerate(metrics):
            ax = axes[row, col]
            ax.errorbar(x, g[med], yerr=[g[med]-g[lo], g[hi]-g[med]], fmt="k.", capsize=3)
            ax.set_xticks(x)
            labs = [f"I={'old' if 'Iold' in c else 'new'}\nσ={'old' if 'Sold' in c else 'new'}" for c in g["condition"].astype(str)]
            ax.set_xticklabels(labs, fontsize=6)
            if col == 0:
                ax.set_ylabel(ylab)
            if row == 0:
                ax.set_title(titles[br], loc="left", fontsize=8)
            panel(ax, "abcdef"[row * 2 + col])
    src(run, "figF03_fact", cells)
    save_both(fig, run, "figF03_fact")
    save_journal(fig, run, "figF03_fact", 180, 150)
    plt.close(fig)
    ctrl_p = run / "06_statistics" / "factorial_noise_controls.csv"
    if ctrl_p.exists():
        ctrl = pd.read_csv(ctrl_p)
        fig, ax = plt.subplots(figsize=mm(140, 55), layout="constrained")
        x = np.arange(len(ctrl))
        ax.errorbar(x, ctrl["C_median"], yerr=[ctrl["C_median"]-ctrl["C_lo"], ctrl["C_hi"]-ctrl["C_median"]], fmt="k.", capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}\n({a:g},{b:g})" for s, a, b in zip(ctrl.get("stage", ctrl.get("mode_type")), ctrl.i_flex, ctrl.i_ext)],
                           fontsize=6, rotation=25, ha="right")
        ax.set_ylabel("C (σ=0 / σ=0.05)")
        ax.set_title("Zero and near-zero noise, not pooled with the 2×2", loc="left", fontsize=8)
        src(run, "figS_noise_controls", ctrl)
        save_both(fig, run, "figS_noise_controls", supplement=True)
        plt.close(fig)


def fig_early(run):
    p = run / "05_processed" / "switch_early_runs.csv"
    sw = pd.read_csv(run / "05_processed" / "switch_runs.csv", low_memory=False)
    want = ["onset_fwd", "boundary_fwd", "sym_asym_fe_fwd", "within_fwd"]
    reps = []
    for pair in want:
        g = sw[(sw.pair == pair) & (sw.sham.fillna(0).astype(int) == 0)]
        if g.empty:
            continue
        col = "early_C" if "early_C" in g.columns else None
        if col is None and p.exists():
            e = pd.read_csv(p)
            g = g.merge(e[["pair", "noise_seed", "early_C"]], on=["pair", "noise_seed"], how="left")
            col = "early_C"
        if col not in g.columns or not g[col].notna().any():
            r = g.sort_values("noise_seed").iloc[0]
        else:
            med = g[col].median()
            r = g.assign(dev=(g[col]-med).abs()).sort_values(["dev", "noise_seed"]).iloc[0]
        reps.append({"pair": pair, "noise_seed": int(r.noise_seed), "trace": r.trace,
                     "rule": "nearest median early_C, tie lower seed"})
    n = max(len(reps), 1)
    fig, axes = plt.subplots(2, 2, figsize=mm(180, 110), sharex=True, layout="constrained")
    axes = axes.ravel()
    parts = []
    win_ok = []
    for ax, r in zip(axes, reps):
        rec = load_npz(run, r["trace"])
        if rec is None:
            ax.set_title(f"{r['pair']} trace missing", loc="left", fontsize=8)
            continue
        t0 = T_SWITCH_MS
        m = (rec["t_ms"] >= t0 - 200) & (rec["t_ms"] <= t0 + 2500)
        t = rec["t_ms"][m] / 1000.0
        ax.plot(t, rec["F_flex"][m], color=FLEX_COLOR, lw=0.7, label=r"$F_F$")
        ax.plot(t, rec["F_ext"][m], color=EXT_COLOR, lw=0.7, label=r"$F_E$")
        ax.axvline(t0 / 1000.0, color="k", lw=0.8)
        ax.axvspan(t0 / 1000.0, (t0 + 400) / 1000.0, color="0.85", lw=0, zorder=0)
        n401 = int(((rec["t_ms"] >= t0) & (rec["t_ms"] <= t0 + 400)).sum())
        win_ok.append({"pair": r["pair"], "n_inclusive_400ms": n401, "expected": EARLY_N_AT_1MS})
        ax.set_ylabel("force")
        ax.set_title(f"{r['pair']}  seed={r['noise_seed']}", loc="left", fontsize=8)
        ax.text(t0 / 1000.0, ax.get_ylim()[1] if ax.get_ylim()[1] else 1.0, " switch",
                va="top", ha="left", fontsize=6)
        parts.append(pd.DataFrame({"pair": r["pair"], "seed": r["noise_seed"], "t_s": t,
                                   "F_flex": rec["F_flex"][m], "F_ext": rec["F_ext"][m],
                                   "n_window_401": n401}))
    axes[2].set_xlabel("time (s)")
    axes[3].set_xlabel("time (s)")
    fig.legend(handles=[Line2D([0], [0], color=FLEX_COLOR, label=r"$F_F$ flexor"),
                        Line2D([0], [0], color=EXT_COLOR, label=r"$F_E$ extensor"),
                        Patch(facecolor="0.85", label="0–400 ms inclusive (401 samples at 1 ms)")],
               loc="outside upper center", ncol=3, frameon=False, fontsize=7)
    if parts:
        src(run, "figF04_early", pd.concat(parts, ignore_index=True))
    json.dumps(reps)
    (run / "06_statistics" / "representative_switches.json").write_text(
        json.dumps({"points": reps, "rule": "nearest median early_C, tie lower seed",
                    "window_401": win_ok}, indent=2), encoding="utf-8")
    save_both(fig, run, "figF04_early")
    save_journal(fig, run, "figF04_early", 180, 110)
    plt.close(fig)


def fig_cycles(run):
    p = run / "06_statistics" / "switch_cycle_bands.csv"
    st = run / "06_statistics" / "stationary_endpoints.csv"
    proto_p = run / "06_statistics" / "switch_protocol.csv"
    if not p.exists() or not proto_p.exists():
        return
    bands = pd.read_csv(p)
    proto = pd.read_csv(proto_p)
    stat = pd.read_csv(st) if st.exists() else pd.DataFrame()
    pairs = [x for x in F05_PANELS]
    all_rows = []
    manifest = {"panels": [], "cycle_index_range": [0, 11], "sham_rule": "endpoint J + both sigma + sham intervention + metric"}
    fig, axes = plt.subplots(2, 4, figsize=mm(180, 100), layout="constrained")
    for col, pair in enumerate(pairs):
        info = match_sham_row(proto, pair)
        n_note = []
        for row, (metric, ylab) in enumerate((("C", "C"), ("period_ms", "period (ms)"))):
            ax = axes[row, col]
            plot_df, meta = select_plot_rows(bands, proto, stat, pair, metric, cycle_max=11)
            all_rows.append(plot_df)
            if row == 0:
                manifest["panels"].append(meta)
            g = plot_df[plot_df.series_role == "switch"]
            if len(g):
                ax.fill_between(g["cycle_index"], g["ci_lo"], g["ci_hi"], color="0.8", lw=0, label="switch 95% CI")
                ax.plot(g["cycle_index"], g["median"], "k-", label="switch")
                nuniq = sorted(set(int(x) for x in g["n_runs"].tolist()))
                n_note.append(f"{metric} n={nuniq}")
                ax.text(0.98, 0.02, f"n={nuniq[0] if len(nuniq)==1 else nuniq}", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=6)
            gs = plot_df[plot_df.series_role == "sham_end"]
            if len(gs):
                ax.plot(gs["cycle_index"], gs["median"], color=OKABE_ITO["sky"], lw=0.9, label="sham end")
            elif row == 0:
                ax.text(0.5, 0.55, "контроль недоступен", transform=ax.transAxes, ha="center",
                        fontsize=8, color=OKABE_ITO["vermillion"])
            gst = plot_df[plot_df.series_role == "stationary"]
            if len(gst):
                ax.axhline(float(gst["median"].iloc[0]), color=OKABE_ITO["green"], ls="--", lw=0.8,
                           label="stationary")
            if col == 0:
                ax.set_ylabel(ylab)
            if row == 0:
                sham = info["sham_pair"] if info["available"] else "нет"
                ax.set_title(f"{pair}\nsham={sham}", loc="left", fontsize=6.5)
        axes[-1, col].set_xlabel("cycle index 0–11")
    fig.legend(handles=[
        Patch(facecolor="0.8", label="switch 95% CI"),
        Line2D([0], [0], color="k", label="switch"),
        Line2D([0], [0], color=OKABE_ITO["sky"], label="sham end"),
        Line2D([0], [0], color=OKABE_ITO["green"], ls="--", label="stationary (matched I,σ,metric)"),
    ], loc="outside upper center", ncol=4, frameon=False, fontsize=6.5)
    plot = pd.concat([d for d in all_rows if len(d)], ignore_index=True) if all_rows else pd.DataFrame()
    plot.to_csv(run / "figure_data" / "figF05_plot_data.csv", index=False)
    plot.to_csv(run / "07_figure_source_data" / "figF05_plot_data.csv", index=False)
    (run / "figure_data" / "figF05_plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run / "07_figure_source_data" / "figF05_plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    src(run, "figF05_cycles", plot)
    save_both(fig, run, "figF05_cycles")
    save_journal(fig, run, "figF05_cycles", 180, 100)
    plt.close(fig)

    # supplement: longer dynamics with declining n
    fig, axes = plt.subplots(2, 4, figsize=mm(180, 100), layout="constrained")
    long_rows = []
    for col, pair in enumerate(pairs):
        for row, (metric, ylab) in enumerate((("C", "C"), ("period_ms", "period (ms)"))):
            ax = axes[row, col]
            g = bands[(bands.transition == pair) & (bands.control_type == "switch") & (bands.metric == metric)].sort_values("cycle_index")
            if len(g):
                ax.plot(g.cycle_index, g["median"], "k-", lw=0.7)
                ax.scatter(g.cycle_index, g["median"], c=g["n_runs"], s=8, cmap="viridis", zorder=3)
                long_rows.append(g.assign(panel_id=pair, series_role="switch"))
            if col == 0:
                ax.set_ylabel(ylab)
            if row == 0:
                ax.set_title(pair, loc="left", fontsize=7)
        axes[-1, col].set_xlabel("cycle index (n colour)")
    if long_rows:
        src(run, "figF05_cycles_long", pd.concat(long_rows, ignore_index=True))
    save_both(fig, run, "figF05_cycles_long", supplement=True)
    plt.close(fig)


def fig_supp(run):
    p = run / "04_numerics" / "dt_comparisons.csv"
    if p.exists():
        g = pd.read_csv(p)
        ids, decode = [], []
        for i, r in g.iterrows():
            sid = f"D{i+1:02d}"
            ids.append(sid)
            sig = ""
            if pd.notna(r.get("noise_sigma_flex")):
                sig = f" σ=({r.noise_sigma_flex:g},{r.noise_sigma_ext:g})"
            decode.append(f"{sid}: ({r.i_flex:g},{r.i_ext:g}) {r.noise_mode}{sig}  {r.dt_coarse:g} vs {r.dt_fine:g}")
        g = g.assign(short_id=ids, decode=decode)
        fig, (ax, ax_tab) = plt.subplots(2, 1, figsize=mm(180, 230), height_ratios=[0.55, 2.0],
                                         layout="constrained")
        x = np.arange(len(g))
        ymap = {"pass": 1.0, "pass_rest": 0.85, "N/A_rest": 0.7, "undefined": 0.5, "fail": 0.0, "not_tested": 0.25}
        ax.scatter(x - 0.12, [ymap.get(s, 0.5) for s in g.continuous_status],
                   marker="o", s=28, color=OKABE_ITO["blue"], label="continuous", zorder=3)
        ax.scatter(x + 0.12, [ymap.get(s, 0.5) for s in g.class_share_status],
                   marker="s", s=28, color=OKABE_ITO["vermillion"], label="class share", zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(g["short_id"], fontsize=6, rotation=90)
        ax.set_yticks([0, 0.25, 0.5, 0.85, 1])
        ax.set_yticklabels(["fail", "not_tested", "undefined", "pass_rest", "pass"])
        ax.set_ylim(-0.35, 1.35)
        ax.set_xlim(-1, len(g))
        ax.legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 1.02),
                  borderaxespad=0.0, ncol=2)
        ax.set_title("S01  dt statuses: circles=continuous, squares=class share", loc="left", fontsize=8)
        ax_tab.axis("off")
        cell = []
        for _, r in g.iterrows():
            sig = "rel"
            if pd.notna(r.get("noise_sigma_flex")):
                sig = f"({r.noise_sigma_flex:g},{r.noise_sigma_ext:g})"
            cell.append([r.short_id, f"({r.i_flex:g},{r.i_ext:g})", str(r.noise_mode)[:3], sig,
                         f"{r.dt_coarse:g}/{r.dt_fine:g}", str(r.continuous_status), str(r.class_share_status)])
        tab = ax_tab.table(cellText=cell,
                           colLabels=["ID", "J", "mode", "σ", "dt pair", "cont.", "class"],
                           loc="upper center", cellLoc="left")
        tab.auto_set_font_size(False)
        tab.set_fontsize(6.5)
        tab.scale(1.05, 1.28)
        src(run, "figS01_dt", g)
        save_both(fig, run, "figS01_dt", supplement=True)
        save_journal(fig, run, "figS01_dt", 180, 230, supplement=True)
        plt.close(fig)
    p2 = run / "03_tests" / "synthetic_tests.csv"
    if p2.exists():
        g = pd.read_csv(p2)
        fig, ax = plt.subplots(figsize=mm(140, 50), layout="constrained")
        ax.bar(np.arange(len(g)), g["pass"].astype(int), color="0.4")
        ax.set_xticks(np.arange(len(g)))
        ax.set_xticklabels(g["test"], rotation=40, ha="right", fontsize=6)
        src(run, "figS02_synth", g)
        save_both(fig, run, "figS02_synth", supplement=True)
        plt.close(fig)
    p3 = run / "06_statistics" / "threshold_sensitivity.csv"
    if p3.exists():
        g = pd.read_csv(p3)
        g["combo"] = [f"C={c:g}, pe={pe:g}" for c, pe in zip(g.C_max, g.peak_err_max)]
        fig, ax = plt.subplots(figsize=mm(145, 58), layout="constrained")
        x = np.arange(len(g))
        for col, lab, colr in (("share_high_overlap", "high_overlap", OKABE_ITO["yellow"]),
                               ("share_antiphase_peaks", "antiphase", OKABE_ITO["blue"]),
                               ("share_shifted_peaks", "shifted", OKABE_ITO["vermillion"]),
                               ("share_unilateral", "unilateral", OKABE_ITO["purple"]),
                               ("share_inactive", "inactive", OKABE_ITO["gray"])):
            if col in g.columns:
                ax.plot(x, g[col], ".-", color=colr, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels(g["combo"], rotation=40, ha="right", fontsize=6)
        ax.set_xlabel("threshold combination")
        ax.legend(frameon=False, fontsize=7, ncol=2)
        src(run, "figS03_sens", g)
        save_both(fig, run, "figS03_sens", supplement=True)
        plt.close(fig)


def write_captions(run):
    n_uni = n_inact = n_mixed = 0
    modes = {}
    cp = run / "05_processed" / "map_cells.csv"
    if cp.exists():
        cells = pd.read_csv(cp)
        n_uni = int((cells.mode_type == "unilateral").sum())
        n_inact = int((cells.mode_type == "inactive").sum())
        n_mixed = int((cells.mixed == 1).sum()) if "mixed" in cells.columns else 0
        modes = cells["mode_type"].value_counts().to_dict()
    text = f"""# Figure captions

Currents in model units. Map: 7520 trajectories in 232 measured points; seeds are reused across some conditions. Statistical unit for a cell is the trajectory at that point. CI: Wilson (shares), bootstrap of the median (unless a contrast is labelled as a difference of means). dt=0.0125 ms unless noted. Classes are operational thresholds, not bifurcations.

**Fig. F01** (180 mm). Modal operational class on measured (J_F, J_E) cells only (a 0–200; b low-current zoom). Six classes from 7520 trajectories in 232 measured points (seeds reused across some conditions). Modal counts: {modes}; inactive={n_inact} (only (0,0)); unilateral={n_uni}; mixed n={n_mixed}. Filled size = modal share; open square = mixed (p_mode<0.70). Survey n=20; dense n=100; four cells n=120 ((40,40), (80,200), (160,80), (200,80)). Unmeasured pairs blank. Operational class is not a bifurcation.

**Fig. F02** (85 mm). Diagonal 30–50: bootstrap 95% CI of the median of frequency, C, peak antiphase error. A point is dt_confirmed only if the production pair 0.0125 vs 0.00625 ms (relative noise) has overall PASS in dt_f02_status.csv or dt_choice.csv. Of seven new points, J=34,35,44,45 passed; J=37,43,46 failed on class shares. The black “dt confirmed” line joins only neighbouring integer J that both PASS; it is not drawn through 38–41 and 38–41 are not a confirmed boundary. Failed checks and unchecked J are plotted separately. Source: figF02_diag.csv joined to the status tables.

**Fig. F03** (180 mm). Factorial 2×2 per branch. Columns: (120,120)↔(190,50) and (120,120)↔(50,190). Rows: C, frequency, peak error. Four conditions: (I_old,σ_old), (I_new,σ_old), (I_old,σ_new), (I_new,σ_new), n=100. The (I_old,σ_old) series is the same 100 runs in both branches. Effects in factorial_effects.csv are differences of means, unadjusted descriptive 95% CI.

**Fig. F04** (180 mm). Example traces (nearest to median early C; tie = lower seed), including (0,0)→(20,20). Blue F_F, vermillion F_E. Vertical line = switch. Grey window = inclusive 0–400 ms (401 samples at 1 ms recording). Selection rule in representative_switches.json.

**Fig. F05** (180 mm). Cycle-index 0–11. n is printed on each panel. Cycle 0 starts after the first 400 ms post-switch (flexor-peak cycles with peak in (t_sw+400, t_end−400)). Black = switch; sky = sham joined on endpoint (J_F,J_E), both σ, protocol type and metric (from switch_protocol.csv, not a startswith heuristic). If no comparable sham exists the panel reads «контроль недоступен». Dashed green = stationary only if current, noise and metric match. Drawn series: figF05_plot_data.csv and figF05_plot_manifest.json. Longer declining-n dynamics are in supplement figF05_cycles_long, not mixed into F05.

F06 and settle times are omitted.

**S01** (180 mm). dt verdicts with short condition IDs; decode lists currents, actual σ for factorial/fixed-σ cells, and dt pair. Circles = continuous-metric status; squares = class-share status. **S02.** Synthetic tests. **S03.** Threshold combinations. Zero-noise control is a separate supplement figure.
"""
    (run / "08_figures_main" / "captions.md").write_text(text, encoding="utf-8")
    (run / "10_manuscript" / "figure_captions.md").write_text(text, encoding="utf-8")


def visual_check_sheet(run):
    """Compose journal-width PNG copies onto one sheet for visual inspection."""
    from matplotlib.image import imread
    items = [
        (run / "08_figures_main" / "journal_widths" / "figF01_map_180mm.png", "F01 180 mm"),
        (run / "08_figures_main" / "journal_widths" / "figF02_diag_85mm.png", "F02 85 mm"),
        (run / "08_figures_main" / "journal_widths" / "figF04_early_180mm.png", "F04 180 mm"),
        (run / "08_figures_main" / "journal_widths" / "figF05_cycles_180mm.png", "F05 180 mm"),
        (run / "09_figures_supplement" / "journal_widths" / "figS01_dt_180mm.png", "S01 180 mm"),
    ]
    present = [(p, t) for p, t in items if p.exists()]
    if not present:
        return
    fig, axes = plt.subplots(len(present), 1, figsize=(7.2, 3.2 * len(present)))
    if len(present) == 1:
        axes = [axes]
    notes = ["# Visual check sheet (journal column widths)", "",
             "One-column ≈ 85 mm; two-column ≈ 180 mm. Inspect labels, legend, switch mark, grey window.", ""]
    for ax, (p, title) in zip(axes, present):
        img = imread(p)
        ax.imshow(img)
        ax.set_title(title, loc="left", fontsize=9)
        ax.axis("off")
        notes.append(f"- {title}: file `{p.name}` ({p.stat().st_size} bytes)")
    out = run / "12_qa" / "visual_check_sheet.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    (run / "12_qa" / "visual_check_sheet.md").write_text("\n".join(notes) + "\n", encoding="utf-8")


def main() -> None:
    run = current_run()
    apply_style()
    pts = pd.read_csv(run / "05_processed" / "map_cells.csv") if (run / "05_processed" / "map_cells.csv").exists() else pd.DataFrame()
    ch = pd.read_csv(run / "04_numerics" / "dt_choice.csv") if (run / "04_numerics" / "dt_choice.csv").exists() else pd.DataFrame()
    if len(pts):
        fig_map(run, pts)
        fig_diag(run, pts, ch)
    fig_fact(run)
    fig_early(run)
    fig_cycles(run)
    fig_supp(run)
    write_captions(run)
    visual_check_sheet(run)
    append_log(run, "s06: figures")


if __name__ == "__main__":
    main()
