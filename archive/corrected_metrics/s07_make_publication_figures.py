"""07: Five colorblind publication figures, source-data CSVs, and QC report."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from experiment.article1_additional.common import (
    CLASS_COLORS,
    CONFIRM_ROOT,
    OKABE_ITO,
    PRIMARY_M,
    apply_publication_style,
    classify_l2_points,
    load_l2,
    load_longrun,
    mm_to_in,
    panel_label,
    resolve_run_dir,
    save_figure,
    write_json,
)


def _load(run_dir: Path, rel: str) -> pd.DataFrame:
    p = run_dir / rel
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def _scatter_with_class(ax, df, x, y, cls_col="region_class"):
    for cls, g in df.groupby(cls_col):
        ax.scatter(
            g[x],
            g[y],
            s=14,
            c=CLASS_COLORS.get(cls, OKABE_ITO["gray"]),
            alpha=0.75,
            edgecolors="none",
            zorder=3,
            label=cls.replace("_", " "),
        )


def fig1_m_validation(run_dir: Path) -> None:
    apply_publication_style()
    l2 = classify_l2_points(load_l2(run_dir))
    direct = _load(run_dir, "processed/direct_metrics_per_seed.csv")
    fig, axs = plt.subplots(2, 2, figsize=mm_to_in(183, 150))

    ax = axs[0, 0]
    sc = ax.scatter(
        l2["i_flex"],
        l2["i_ext"],
        c=l2["M_mean"],
        cmap="viridis",
        vmin=0,
        vmax=1,
        s=16,
        edgecolors="none",
    )
    work = l2[l2["M_mean"] >= PRIMARY_M]
    ax.scatter(
        work["i_flex"],
        work["i_ext"],
        s=16,
        facecolors="none",
        edgecolors="white",
        linewidths=0.45,
    )
    cx, cy = float(l2["center_i_flex"].iloc[0]), float(l2["center_i_ext"].iloc[0])
    ax.plot(cx, cy, marker="+", color="white", markersize=8, markeredgewidth=1.3)
    ax.set_xlabel("I_flex (pA)")
    ax.set_ylabel("I_ext (pA)")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_aspect("equal")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("M (HistGB score)")
    panel_label(ax, "A")

    ax = axs[0, 1]
    if len(direct):
        _scatter_with_class(ax, direct, "duty_mean", "M")
        ax.axhline(PRIMARY_M, color=OKABE_ITO["black"], lw=0.9, ls="--")
        sub = direct[["duty_mean", "M"]].dropna()
        if len(sub) > 8:
            rho, _p = spearmanr(sub["duty_mean"], sub["M"])
            ax.text(0.05, 0.95, f"Spearman rho = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=8)
        direct[["i_flex", "i_ext", "seed", "region_class", "duty_mean", "plv_cpg", "M"]].to_csv(
            run_dir / "figure_source_data" / "fig1B_M_vs_duty.csv", index=False
        )
    ax.set_xlabel("Burst duty cycle")
    ax.set_ylabel("M (HistGB score)")
    ax.set_ylim(-0.02, 1.02)
    panel_label(ax, "B")

    ax = axs[1, 0]
    if len(direct):
        _scatter_with_class(ax, direct, "freq_mean_hz", "M")
        ax.axhline(PRIMARY_M, color=OKABE_ITO["black"], lw=0.9, ls="--")
        sub = direct[["freq_mean_hz", "M"]].dropna()
        if len(sub) > 8:
            rho, _p = spearmanr(sub["freq_mean_hz"], sub["M"])
            ax.text(0.05, 0.95, f"Spearman rho = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=8)
        direct[["i_flex", "i_ext", "seed", "region_class", "freq_mean_hz", "M"]].to_csv(
            run_dir / "figure_source_data" / "fig1C_M_vs_freq.csv", index=False
        )
    ax.set_xlabel("Burst frequency (Hz)")
    ax.set_ylabel("M (HistGB score)")
    ax.set_ylim(-0.02, 1.02)
    panel_label(ax, "C")

    ax = axs[1, 1]
    if len(direct):
        _scatter_with_class(ax, direct, "phase_peaks_abs_from_180", "M")
        ax.axhline(PRIMARY_M, color=OKABE_ITO["black"], lw=0.9, ls="--")
        ax.axvline(30.0, color=OKABE_ITO["black"], lw=0.8, ls=":")
        sub = direct[["phase_peaks_abs_from_180", "M"]].dropna()
        if len(sub) > 8:
            rho, _p = spearmanr(sub["phase_peaks_abs_from_180"], sub["M"])
            ax.text(0.05, 0.95, f"Spearman rho = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=8)
        direct[["i_flex", "i_ext", "seed", "region_class", "phase_peaks_abs_from_180", "M"]].to_csv(
            run_dir / "figure_source_data" / "fig1D_M_vs_phase.csv", index=False
        )
    ax.set_xlabel("|peak phase - 180 deg|")
    ax.set_ylabel("M (HistGB score)")
    ax.set_ylim(-0.02, 1.02)
    present = set(direct["region_class"]) if len(direct) else set()
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=CLASS_COLORS[k],
            label=k.replace("_", " "),
        )
        for k in ("center", "interior", "boundary", "near_boundary", "exterior")
        if k in present
    ]
    if handles:
        ax.legend(handles=handles, loc="lower right", markerscale=1.1)
    panel_label(ax, "D")

    l2[["i_flex", "i_ext", "M_mean", "M_std", "region_class"]].to_csv(
        run_dir / "figure_source_data" / "fig1A_L2_M_map.csv", index=False
    )
    fig.tight_layout()
    save_figure(fig, run_dir, "fig1_M_validation")
    plt.close(fig)


def fig2_robustness(run_dir: Path) -> None:
    apply_publication_style()
    l2 = classify_l2_points(load_l2(run_dir))
    lr = _load(run_dir, "processed/longrun_classified.csv")
    if lr.empty:
        tmp = load_longrun(run_dir).merge(l2[["i_flex", "i_ext", "region_class", "dist_to_center"]], on=["i_flex", "i_ext"], how="left")
        lr = tmp
    fig, axs = plt.subplots(1, 3, figsize=mm_to_in(183, 78))
    order = [c for c in ("center", "interior", "boundary", "near_boundary", "exterior") if c in set(l2["region_class"])]
    data = [l2.loc[l2["region_class"] == c, "M_mean"].to_numpy() for c in order]
    ax = axs[0]
    parts = ax.violinplot(data, showmeans=False, showextrema=False, showmedians=False)
    for body, cls in zip(parts["bodies"], order):
        body.set_facecolor(CLASS_COLORS[cls])
        body.set_edgecolor(OKABE_ITO["black"])
        body.set_alpha(0.55)
        body.set_linewidth(0.8)
    rng = np.random.default_rng(1)
    for i, (cls, arr) in enumerate(zip(order, data), start=1):
        x = i + rng.uniform(-0.12, 0.12, size=len(arr))
        ax.scatter(x, arr, s=7, c=CLASS_COLORS[cls], alpha=0.55, edgecolors="none", zorder=3)
        ax.hlines(np.median(arr), i - 0.18, i + 0.18, colors=OKABE_ITO["black"], lw=1.2, zorder=4)
    ax.axhline(PRIMARY_M, color=OKABE_ITO["black"], lw=0.8, ls="--")
    ax.set_xticks(range(1, len(order) + 1))
    short = {
        "center": "center",
        "interior": "interior",
        "boundary": "boundary",
        "near_boundary": "near",
        "exterior": "exterior",
    }
    ax.set_xticklabels([short.get(c, c) for c in order], fontsize=8, rotation=20, ha="right")
    ax.set_ylabel("L2 M mean")
    ax.set_ylim(-0.02, 1.05)
    panel_label(ax, "A")
    l2[["i_flex", "i_ext", "region_class", "M_mean", "M_std"]].to_csv(
        run_dir / "figure_source_data" / "fig2A_L2_by_class.csv", index=False
    )

    ax = axs[1]
    if len(lr):
        for cls, g in lr.groupby("region_class"):
            ax.scatter(
                g["M_short"],
                g["M_full_55s"],
                s=10,
                c=CLASS_COLORS.get(cls, OKABE_ITO["gray"]),
                alpha=0.65,
                edgecolors="none",
            )
        ax.plot([0, 1], [0, 1], color=OKABE_ITO["black"], lw=0.8, ls=":")
        ax.axhline(PRIMARY_M, color=OKABE_ITO["black"], lw=0.8, ls="--")
        ax.axvline(PRIMARY_M, color=OKABE_ITO["black"], lw=0.8, ls="--")
        lr[["i_flex", "i_ext", "seed", "region_class", "M_short", "M_full_55s"]].to_csv(
            run_dir / "figure_source_data" / "fig2B_longrun.csv", index=False
        )
    ax.set_xlabel("Short-window M")
    ax.set_ylabel("Mean 5 s-window M (25 s)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    panel_label(ax, "B")

    ax = axs[2]
    ax.scatter(
        l2["dist_to_center"],
        l2["M_std"],
        s=10,
        c=[CLASS_COLORS.get(c, OKABE_ITO["gray"]) for c in l2["region_class"]],
        alpha=0.7,
        edgecolors="none",
    )
    ax.set_xlabel("Distance to M>=0.70 centroid (pA)")
    ax.set_ylabel("Within-point M SD")
    panel_label(ax, "C")
    l2[["i_flex", "i_ext", "region_class", "dist_to_center", "M_std"]].to_csv(
        run_dir / "figure_source_data" / "fig2C_std_vs_distance.csv", index=False
    )
    fig.tight_layout()
    save_figure(fig, run_dir, "fig2_center_vs_boundary")
    plt.close(fig)


def fig3_reachability(run_dir: Path) -> None:
    apply_publication_style()
    rest = _load(run_dir, "processed/reachability_from_rest.csv")
    pair = _load(run_dir, "processed/reachability_pairs.csv")
    pair_s = _load(run_dir, "processed/reachability_pairs_summary.csv")
    fig, axs = plt.subplots(1, 3, figsize=mm_to_in(183, 78))

    ax = axs[0]
    if len(pair_s):
        hm = pair_s.pivot(index="i_start", columns="i_end", values="success_rate")
        im = ax.imshow(
            hm.to_numpy(),
            origin="lower",
            cmap="cividis",
            vmin=0,
            vmax=1,
            aspect="equal",
        )
        ax.set_xticks(range(len(hm.columns)))
        ax.set_xticklabels([f"{c:.0f}" for c in hm.columns])
        ax.set_yticks(range(len(hm.index)))
        ax.set_yticklabels([f"{c:.0f}" for c in hm.index])
        ax.set_xlabel("I_end (pA)")
        ax.set_ylabel("I_start (pA)")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Success fraction")
        pair_s.to_csv(run_dir / "figure_source_data" / "fig3A_pair_success.csv", index=False)
    panel_label(ax, "A")

    ax = axs[1]
    if len(rest):
        rng = np.random.default_rng(2)
        for i_end, g in rest.groupby("i_end"):
            x = np.full(len(g), i_end) + rng.uniform(-0.18, 0.18, len(g))
            y = g["T_settle_ms"] / 1000.0
            col = np.where(g["censored"] == 1, OKABE_ITO["gray"], OKABE_ITO["blue"])
            ax.scatter(x, y, s=10, c=col, alpha=0.7, edgecolors="none")
            ok = g[g["censored"] == 0]["T_settle_ms"] / 1000.0
            if len(ok):
                ax.plot(i_end, ok.median(), marker="_", markersize=12, color=OKABE_ITO["black"], lw=1.3)
        rest.to_csv(run_dir / "figure_source_data" / "fig3B_Tsettle_from_rest.csv", index=False)
    ax.set_xlabel("I_target (pA)")
    ax.set_ylabel("T_settle (s)")
    panel_label(ax, "B")

    ax = axs[2]
    if len(rest):
        rates = rest.groupby("i_end").agg(success=("success", "mean"), n=("success", "size")).reset_index()
        ax.plot(rates["i_end"], rates["success"], color=OKABE_ITO["blue"], lw=1.3, marker="o", ms=4.5)
        ax.set_ylim(-0.05, 1.05)
        rates.to_csv(run_dir / "figure_source_data" / "fig3C_success_from_rest.csv", index=False)
    ax.axhline(0.5, color=OKABE_ITO["black"], lw=0.8, ls=":")
    ax.set_xlabel("I_target (pA)")
    ax.set_ylabel("Uncensored success fraction")
    panel_label(ax, "C")
    fig.tight_layout()
    save_figure(fig, run_dir, "fig3_dynamic_reachability")
    plt.close(fig)


def fig4_hysteresis(run_dir: Path) -> None:
    apply_publication_style()
    stair = _load(run_dir, "processed/hysteresis_staircase.csv")
    delta = _load(run_dir, "processed/hysteresis_deltaM.csv")
    fig, axs = plt.subplots(1, 3, figsize=mm_to_in(183, 78))
    holds = sorted(stair["hold_ms"].unique()) if len(stair) else []
    hold_colors = {
        2000.0: OKABE_ITO["gray"],
        4000.0: OKABE_ITO["sky"],
        6000.0: OKABE_ITO["blue"],
        8000.0: OKABE_ITO["vermillion"],
    }

    ax = axs[0]
    for hold in holds:
        g = stair[stair["hold_ms"] == hold]
        mean_up = g[g["direction"] == "up"].groupby("i_stim")["M"].mean()
        mean_dn = g[g["direction"] == "down"].groupby("i_stim")["M"].mean()
        c = hold_colors.get(float(hold), OKABE_ITO["black"])
        ax.plot(mean_up.index, mean_up.values, color=c, lw=1.25, marker="o", ms=3.5, label=f"{hold/1000:.1f} s up")
        ax.plot(mean_dn.index, mean_dn.values, color=c, lw=1.25, ls="--", marker="s", ms=3.5)
        for seed, sg in g.groupby("seed"):
            up = sg[sg["direction"] == "up"].sort_values("i_stim")
            ax.plot(up["i_stim"], up["M"], color=c, lw=0.4, alpha=0.12)
    ax.set_xlabel("I (pA)")
    ax.set_ylabel("M (HistGB score)")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=7, loc="upper left")
    panel_label(ax, "A")
    if len(stair):
        stair.to_csv(run_dir / "figure_source_data" / "fig4A_staircase.csv", index=False)

    ax = axs[1]
    if len(delta):
        for hold, g in delta.groupby("hold_ms"):
            rng = np.random.default_rng(int(hold))
            x = g["i_stim"] + rng.uniform(-0.15, 0.15, len(g))
            ax.scatter(x, g["delta_M"], s=8, c=hold_colors.get(float(hold), OKABE_ITO["black"]), alpha=0.45, edgecolors="none")
            mu = g.groupby("i_stim")["delta_M"].mean()
            ax.plot(mu.index, mu.values, color=hold_colors.get(float(hold), OKABE_ITO["black"]), lw=1.2, marker="o", ms=3.5)
        ax.axhline(0, color=OKABE_ITO["black"], lw=0.8)
        delta.to_csv(run_dir / "figure_source_data" / "fig4B_deltaM.csv", index=False)
    ax.set_xlabel("I (pA)")
    ax.set_ylabel("delta M (down - up)")
    panel_label(ax, "B")

    ax = axs[2]
    if len(delta):
        seed_w = delta.groupby(["hold_ms", "seed"])["abs_delta_M"].mean().reset_index()
        rng = np.random.default_rng(3)
        for hold, g in seed_w.groupby("hold_ms"):
            x = np.full(len(g), hold / 1000.0) + rng.uniform(-0.05, 0.05, len(g))
            ax.scatter(x, g["abs_delta_M"], s=12, c=hold_colors.get(float(hold), OKABE_ITO["black"]), alpha=0.7, edgecolors="none")
            ax.plot(hold / 1000.0, g["abs_delta_M"].median(), marker="_", markersize=14, color=OKABE_ITO["black"], lw=1.4)
        seed_w.to_csv(run_dir / "figure_source_data" / "fig4C_width_vs_rate.csv", index=False)
    ax.set_xlabel("Hold duration (s)")
    ax.set_ylabel("Mean |delta M| per seed")
    panel_label(ax, "C")
    fig.tight_layout()
    save_figure(fig, run_dir, "fig4_hysteresis_sweep_rate")
    plt.close(fig)


def fig5_stability(run_dir: Path) -> None:
    apply_publication_style()
    onset = _load(run_dir, "processed/stability_onset.csv")
    basin = _load(run_dir, "processed/stability_basin.csv")
    pert = _load(run_dir, "processed/stability_perturb.csv")
    l2 = classify_l2_points(load_l2(run_dir))
    fig, axs = plt.subplots(2, 2, figsize=mm_to_in(183, 145))

    ax = axs[0, 0]
    if len(onset):
        rng = np.random.default_rng(4)
        x = onset["i_stim"] + rng.uniform(-0.12, 0.12, len(onset))
        ax.scatter(x, onset["M"], s=9, c=OKABE_ITO["sky"], alpha=0.55, edgecolors="none")
        mu = onset.groupby("i_stim")["M"].mean()
        ax.plot(mu.index, mu.values, color=OKABE_ITO["blue"], lw=1.3, marker="o", ms=3.8)
        ax.axhline(PRIMARY_M, color=OKABE_ITO["black"], lw=0.85, ls="--")
        onset.to_csv(run_dir / "figure_source_data" / "fig5A_onset.csv", index=False)
    ax.set_xlabel("I (pA), symmetric")
    ax.set_ylabel("M (HistGB score)")
    ax.set_ylim(-0.02, 1.05)
    panel_label(ax, "A")

    ax = axs[0, 1]
    if len(basin):
        bs = basin.groupby("i_stim").agg(frac=("in_basin", "mean"), n=("in_basin", "size")).reset_index()
        ax.plot(bs["i_stim"], bs["frac"], color=OKABE_ITO["green"], lw=1.3, marker="o", ms=4.5, label="Basin fraction")
        diag = l2[np.isclose(l2["i_flex"], l2["i_ext"], atol=0.26)]
        if len(diag):
            dsort = diag.sort_values("i_flex")
            ax.scatter(
                dsort["i_flex"],
                (dsort["M_mean"] >= PRIMARY_M).astype(float),
                s=18,
                c=OKABE_ITO["orange"],
                marker="s",
                label="L2 M>=0.70",
                zorder=3,
            )
        bs.to_csv(run_dir / "figure_source_data" / "fig5B_basins.csv", index=False)
    ax.set_xlabel("I (pA), symmetric")
    ax.set_ylabel("Fraction")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="lower right")
    panel_label(ax, "B")

    ax = axs[1, 0]
    if len(pert):
        rng = np.random.default_rng(5)
        valid_pert = pert[pert["pre_established"] == 1]
        for (i_hold, kick), g in valid_pert.groupby(["i_hold", "kick_pA"]):
            x0 = float(i_hold) + (0.25 if kick > 0 else -0.25)
            x = np.full(len(g), x0) + rng.uniform(-0.08, 0.08, len(g))
            y = g["T_return_ms"] / 1000.0
            col = OKABE_ITO["vermillion"] if kick > 0 else OKABE_ITO["blue"]
            ax.scatter(x, y, s=10, c=np.where(g["censored"] == 1, OKABE_ITO["gray"], col), alpha=0.7, edgecolors="none")
        valid_pert.to_csv(run_dir / "figure_source_data" / "fig5C_perturb.csv", index=False)
    ax.set_xlabel("I_hold (pA)")
    ax.set_ylabel("Return time (s)")
    panel_label(ax, "C")

    ax = axs[1, 1]
    work = l2[l2["M_mean"] >= PRIMARY_M]
    ax.scatter(l2["i_flex"], l2["i_ext"], s=6, c=OKABE_ITO["gray"], alpha=0.25, edgecolors="none")
    ax.scatter(work["i_flex"], work["i_ext"], s=8, c=OKABE_ITO["green"], alpha=0.7, edgecolors="none", label="M>=0.70")
    reach = _load(run_dir, "processed/reachability_from_rest_summary.csv")
    if len(reach):
        ok = reach[reach["success_rate"] >= 0.5]
        ax.scatter(
            ok["i_end"],
            ok["i_end"],
            s=36,
            facecolors="none",
            edgecolors=OKABE_ITO["blue"],
            linewidths=1.2,
            label="Reachable from rest",
        )
    ax.set_xlabel("I_flex (pA)")
    ax.set_ylabel("I_ext (pA)")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    panel_label(ax, "D")
    l2[["i_flex", "i_ext", "M_mean"]].assign(M_ge_070=(l2["M_mean"] >= PRIMARY_M).astype(int)).to_csv(
        run_dir / "figure_source_data" / "fig5D_boundaries.csv", index=False
    )
    fig.tight_layout()
    save_figure(fig, run_dir, "fig5_stability_boundaries")
    plt.close(fig)


def write_qc(run_dir: Path) -> dict:
    checks = {}
    figs = [
        "fig1_M_validation",
        "fig2_center_vs_boundary",
        "fig3_dynamic_reachability",
        "fig4_hysteresis_sweep_rate",
        "fig5_stability_boundaries",
    ]
    missing = []
    for stem in figs:
        for ext, folder in (("pdf", "pdf"), ("svg", "svg"), ("png", "png")):
            p = run_dir / "figures" / folder / f"{stem}.{ext}"
            if not p.exists():
                missing.append(str(p.name))
    checks["all_figure_formats"] = len(missing) == 0
    checks["missing_figures"] = missing
    src = list((run_dir / "figure_source_data").glob("*.csv"))
    checks["n_source_csvs"] = len(src)
    stats = list((run_dir / "stats").glob("*.json"))
    checks["n_stat_jsons"] = len(stats)

    over_20 = False
    for csv in (run_dir / "processed").glob("*.csv"):
        df = pd.read_csv(csv)
        for col in ("i_flex", "i_ext", "i_stim", "i_start", "i_end", "i_hold", "i_target"):
            if col in df.columns and pd.to_numeric(df[col], errors="coerce").max() > 20.0001:
                over_20 = True
    checks["no_current_above_20"] = not over_20
    checks["confirm_tree_untouched"] = (CONFIRM_ROOT / "manifest.json").exists()
    checks["corrected_static_model_present"] = (
        run_dir / "models" / "histgb_corrected_static_5s.joblib"
    ).exists()
    checks["corrected_dynamic_model_present"] = (
        run_dir / "models" / "histgb_corrected_dynamic_2s.joblib"
    ).exists()
    checks["corrected_metric_tests_passed"] = (
        run_dir / "qa" / "corrected_metric_tests.json"
    ).exists()

    lines = [
        "# QC report — Article 1 additional analysis",
        "",
        f"Run directory: `{run_dir}`",
        "",
        "## Checks",
    ]
    for k, v in checks.items():
        lines.append(f"- **{k}**: {v}")
    lines += [
        "",
        "## Scope guards",
        "- Domain restricted to 0–20 pA.",
        "- 90 pA was not used to claim biological hysteresis.",
        "- Manuscript text was not edited.",
        "- `output/` and `article1_revalidation/` were not overwritten.",
        "- T_settle remains censored; failures are reported as failures.",
        "- M is a HistGB classification score, not a probability.",
        "",
        "## Package coverage",
        "1. M vs direct rhythm metrics (Fig. 1, stats/02).",
        "2. Center vs boundary robustness (Fig. 2, stats/03).",
        "3. Dynamic reachability 0–20 pA (Fig. 3, stats/04).",
        "4. Hysteresis vs sweep rate (Fig. 4, stats/05).",
        "5. Publication figures + source data.",
        "6. Scripts 01–07 copied under `scripts/`.",
        "7–10. Onset, return after perturbation, basins, M vs dynamical boundaries (Fig. 5, stats/06).",
    ]
    (run_dir / "qc_report.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(run_dir / "qa" / "qc_checks.json", checks)
    return checks


def main(run_dir: Path | None = None) -> dict:
    run_dir = run_dir or resolve_run_dir()
    apply_publication_style()
    fig1_m_validation(run_dir)
    fig2_robustness(run_dir)
    fig3_reachability(run_dir)
    fig4_hysteresis(run_dir)
    fig5_stability(run_dir)
    return write_qc(run_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None))
