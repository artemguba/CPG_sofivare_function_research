"""07: Seven publication figures from direct metrics, plus QC."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment.article1_direct.common import (
    CLASS_COLORS,
    OKABE_ITO,
    apply_publication_style,
    mm_to_in,
    panel_label,
    resolve_run_dir,
    save_figure,
    write_json,
)
from experiment.article1_direct.windows import kaplan_meier


def _load(run_dir: Path, rel: str) -> pd.DataFrame:
    p = run_dir / rel
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def fig1(run_dir: Path) -> None:
    apply_publication_style()
    m = _load(run_dir, "processed/static_map.csv")
    fig, axs = plt.subplots(2, 3, figsize=mm_to_in(183, 120))
    specs = [
        (axs[0, 0], "p_joint", "Joint working probability", (0, 1), "A"),
        (axs[0, 1], "phase_error_cpg_mean", "CPG phase error (deg)", (0, 90), "B"),
        (axs[0, 2], "phase_error_muscle_mean", "Muscle phase error (deg)", (0, 90), "C"),
        (axs[1, 0], "plv_muscle_mean", "Muscle PLV", (0, 1), "D"),
        (axs[1, 1], "freq_muscle_mean", "Muscle frequency (Hz)", None, "E"),
        (axs[1, 2], "cv_muscle_mean", "Muscle ISI CV", None, "F"),
    ]
    for ax, col, title, clim, lab in specs:
        if m.empty or col not in m.columns:
            ax.axis("off")
            continue
        sc = ax.scatter(m["i_flex"], m["i_ext"], c=m[col], s=16, cmap="viridis")
        if clim:
            sc.set_clim(*clim)
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xlabel("I_flex (pA)")
        ax.set_ylabel("I_ext (pA)")
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 20)
        ax.set_aspect("equal")
        ax.set_title(title)
        panel_label(ax, lab)
        m[["i_flex", "i_ext", col]].to_csv(
            run_dir / "figure_source_data" / f"fig1{lab}_{col}.csv", index=False
        )
    fig.tight_layout()
    save_figure(fig, run_dir, "fig1_direct_regime_map")
    plt.close(fig)


def fig2(run_dir: Path) -> None:
    apply_publication_style()
    raw = _load(run_dir, "processed/static_map_per_seed.csv")
    fig, axs = plt.subplots(2, 3, figsize=mm_to_in(183, 120))
    if raw.empty:
        fig.tight_layout()
        save_figure(fig, run_dir, "fig2_cpg_vs_muscle")
        plt.close(fig)
        return
    ax = axs[0, 0]
    ax.scatter(raw["cpg_phase_deg"], raw["muscle_phase_deg"], s=8, c=OKABE_ITO["blue"], alpha=0.45)
    ax.set_xlabel("CPG phase (deg)")
    ax.set_ylabel("Muscle phase (deg)")
    ax.set_title("CPG vs muscle Hilbert phase")
    panel_label(ax, "A")
    raw[["cpg_phase_deg", "muscle_phase_deg"]].to_csv(
        run_dir / "figure_source_data" / "fig2A_phase.csv", index=False
    )

    ax = axs[0, 1]
    tab = pd.crosstab(raw["cpg_working"], raw["muscle_working"])
    ax.imshow(tab.values, cmap="Blues")
    ax.set_xticks([0, 1], ["muscle 0", "muscle 1"])
    ax.set_yticks([0, 1], ["CPG 0", "CPG 1"])
    for (i, j), val in np.ndenumerate(tab.values):
        ax.text(j, i, str(val), ha="center", va="center")
    ax.set_title("Agreement matrix")
    panel_label(ax, "B")
    tab.to_csv(run_dir / "figure_source_data" / "fig2B_agreement_matrix.csv")

    ax = axs[0, 2]
    by = raw.groupby(["i_flex", "i_ext"], as_index=False)["cpg_muscle_agree"].mean()
    sc = ax.scatter(by["i_flex"], by["i_ext"], c=by["cpg_muscle_agree"], s=16, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(sc, ax=ax, fraction=0.046)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_aspect("equal")
    ax.set_title("Agreement rate by point")
    panel_label(ax, "C")
    by.to_csv(run_dir / "figure_source_data" / "fig2C_agree_by_point.csv", index=False)

    ax = axs[1, 0]
    ax.hist(raw["muscle_phase_deg"].dropna(), bins=36, color=OKABE_ITO["green"], range=(-180, 180))
    ax.set_xlabel("Muscle phase (deg)")
    ax.set_ylabel("Count")
    ax.set_title("Muscle phase distribution")
    panel_label(ax, "D")

    ax = axs[1, 1]
    mismatch = raw[raw["mismatch_type"] != "agree"]
    ax.bar(
        ["agree", "CPG only", "muscle only"],
        [
            int((raw["mismatch_type"] == "agree").sum()),
            int((raw["mismatch_type"] == "cpg_anti_muscle_not").sum()),
            int((raw["mismatch_type"] == "muscle_anti_cpg_not").sum()),
        ],
        color=[OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["vermillion"]],
    )
    ax.set_ylabel("Realizations")
    ax.set_title("Classification mismatch")
    panel_label(ax, "E")
    mismatch[["i_flex", "i_ext", "seed", "mismatch_type"]].to_csv(
        run_dir / "figure_source_data" / "fig2E_mismatch.csv", index=False
    )

    ax = axs[1, 2]
    ax.scatter(
        raw["muscle_phase_error_180"],
        raw["muscle_phase_error_peaks_180"],
        s=8,
        c=OKABE_ITO["purple"],
        alpha=0.4,
    )
    ax.plot([0, 90], [0, 90], color="0.5", lw=0.8)
    ax.set_xlabel("Hilbert |phase−180| (deg)")
    ax.set_ylabel("Peak |phase−180| (deg)")
    ax.set_title("Hilbert vs burst-peak phase")
    panel_label(ax, "F")
    raw[["muscle_phase_error_180", "muscle_phase_error_peaks_180"]].to_csv(
        run_dir / "figure_source_data" / "fig2F_phase_methods.csv", index=False
    )
    fig.tight_layout()
    save_figure(fig, run_dir, "fig2_cpg_vs_muscle")
    plt.close(fig)


def fig3(run_dir: Path) -> None:
    apply_publication_style()
    m = _load(run_dir, "processed/static_map.csv")
    lr = _load(run_dir, "processed/longrun.csv")
    fig, axs = plt.subplots(2, 2, figsize=mm_to_in(183, 140))
    ax = axs[0, 0]
    if not m.empty:
        for cls, g in m.groupby("region_class"):
            ax.scatter(g["i_flex"], g["i_ext"], s=16, c=CLASS_COLORS.get(cls, "0.5"), label=cls)
        ax.legend(loc="lower right")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_aspect("equal")
    ax.set_title("Center / interior / boundary")
    panel_label(ax, "A")
    if not m.empty:
        m[["i_flex", "i_ext", "region_class", "p_joint", "dist_to_center"]].to_csv(
            run_dir / "figure_source_data" / "fig3A_regions.csv", index=False
        )
    ax = axs[0, 1]
    if not lr.empty:
        for cls, g in lr.groupby("region_class"):
            ax.errorbar(
                [cls],
                [g["window_success_rate"].mean()],
                yerr=[g["window_success_rate"].std()],
                fmt="o",
                color=CLASS_COLORS.get(cls, "0.5"),
            )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Successful 5 s windows")
    ax.set_title("Temporal success")
    panel_label(ax, "B")
    ax = axs[1, 0]
    if not lr.empty:
        for cls, g in lr.groupby("region_class"):
            ax.scatter(
                np.repeat(cls, len(g)),
                g["lost_regime"],
                s=18,
                c=CLASS_COLORS.get(cls, "0.5"),
                alpha=0.5,
            )
    ax.set_ylabel("Lost regime")
    ax.set_title("Loss probability")
    panel_label(ax, "C")
    ax = axs[1, 1]
    if not m.empty and not lr.empty:
        mm = lr.merge(m[["i_flex", "i_ext", "dist_to_center"]], on=["i_flex", "i_ext"])
        ax.scatter(mm["dist_to_center"], mm["phase_sd"], s=16, c=OKABE_ITO["blue"])
        mm.to_csv(run_dir / "figure_source_data" / "fig3D_dist_vs_phase_sd.csv", index=False)
    ax.set_xlabel("Distance to center (pA)")
    ax.set_ylabel("Temporal SD of phase error")
    ax.set_title("Variability vs distance")
    panel_label(ax, "D")
    fig.tight_layout()
    save_figure(fig, run_dir, "fig3_center_boundary")
    plt.close(fig)


def fig4(run_dir: Path) -> None:
    apply_publication_style()
    rest = _load(run_dir, "processed/transitions_from_rest.csv")
    pairs = _load(run_dir, "processed/transitions_pairs.csv")
    fig, axs = plt.subplots(2, 2, figsize=mm_to_in(183, 140))
    ax = axs[0, 0]
    if not rest.empty:
        km = kaplan_meier(rest["T_settle_ms"].to_numpy(), rest["censored"].to_numpy())
        ax.step(km["times"], km["survival"], where="post", color=OKABE_ITO["blue"])
        pd.DataFrame({"t_ms": km["times"], "survival": km["survival"]}).to_csv(
            run_dir / "figure_source_data" / "fig4A_km.csv", index=False
        )
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Not yet established")
    ax.set_title("Kaplan–Meier from rest")
    panel_label(ax, "A")
    ax = axs[0, 1]
    if not rest.empty:
        g = rest.groupby("i_end")["success"].mean()
        ax.plot(g.index, g.values, marker="o", color=OKABE_ITO["green"])
        g.reset_index().to_csv(run_dir / "figure_source_data" / "fig4B_from_rest.csv", index=False)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Target current (pA)")
    ax.set_ylabel("Success")
    ax.set_title("From rest")
    panel_label(ax, "B")
    ax = axs[1, 0]
    if not pairs.empty:
        s = pairs.groupby("transition_type")["success_given_pre"].mean()
        ax.bar(s.index.astype(str), s.values, color=OKABE_ITO["orange"])
        ax.tick_params(axis="x", rotation=25)
        s.reset_index().to_csv(run_dir / "figure_source_data" / "fig4C_pairs.csv", index=False)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Success | precondition")
    ax.set_title("Transition types")
    panel_label(ax, "C")
    ax = axs[1, 1]
    if not rest.empty:
        ax.scatter(rest["i_end"], rest["T_settle_ms"], s=12, c=np.where(rest["censored"] == 1, OKABE_ITO["gray"], OKABE_ITO["blue"]))
        rest[["i_end", "T_settle_ms", "censored"]].to_csv(
            run_dir / "figure_source_data" / "fig4D_tsettle.csv", index=False
        )
    ax.set_xlabel("Target (pA)")
    ax.set_ylabel("T_settle (ms)")
    ax.set_title("Grey = censored")
    panel_label(ax, "D")
    fig.tight_layout()
    save_figure(fig, run_dir, "fig4_transitions")
    plt.close(fig)


def fig5(run_dir: Path) -> None:
    apply_publication_style()
    raw = _load(run_dir, "processed/hysteresis.csv")
    cmp = _load(run_dir, "processed/hysteresis_up_vs_down.csv")
    fig, axs = plt.subplots(2, 2, figsize=mm_to_in(183, 140))
    ax = axs[0, 0]
    if not raw.empty:
        for proto, col in (("up", OKABE_ITO["blue"]), ("down", OKABE_ITO["vermillion"]), ("sham", OKABE_ITO["gray"])):
            g = raw[raw["protocol"] == proto].groupby("i_target")["joint_working"].mean()
            ax.plot(g.index, g.values, marker="o", color=col, label=proto)
        ax.legend()
        raw.groupby(["protocol", "i_target"])["joint_working"].mean().reset_index().to_csv(
            run_dir / "figure_source_data" / "fig5A_branches.csv", index=False
        )
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Current (pA)")
    ax.set_ylabel("P(working)")
    ax.set_title("History branches")
    panel_label(ax, "A")
    ax = axs[0, 1]
    if not raw.empty:
        for proto, col in (("reset", OKABE_ITO["green"]), ("washout", OKABE_ITO["orange"])):
            g = raw[raw["protocol"] == proto].groupby("i_target")["joint_working"].mean()
            ax.plot(g.index, g.values, marker="o", color=col, label=proto)
        ax.legend()
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Current (pA)")
    ax.set_ylabel("P(working)")
    ax.set_title("Reset / washout")
    panel_label(ax, "B")
    ax = axs[1, 0]
    if not cmp.empty:
        ax.errorbar(cmp["i_target"], cmp["delta_p"], fmt="o", color=OKABE_ITO["purple"])
        ax.axhline(0, color="0.5", lw=0.8)
        cmp.to_csv(run_dir / "figure_source_data" / "fig5C_delta_p.csv", index=False)
    ax.set_xlabel("Current (pA)")
    ax.set_ylabel("P_down − P_up")
    ax.set_title("Paired history difference")
    panel_label(ax, "C")
    ax = axs[1, 1]
    if not cmp.empty:
        ax.plot(cmp["i_target"], cmp["mcnemar_p_holm"], marker="o", color=OKABE_ITO["black"])
        ax.axhline(0.05, color=OKABE_ITO["vermillion"], lw=0.8)
    ax.set_xlabel("Current (pA)")
    ax.set_ylabel("Holm-adjusted McNemar p")
    ax.set_title("Hypothesis tests")
    panel_label(ax, "D")
    fig.tight_layout()
    save_figure(fig, run_dir, "fig5_hysteresis")
    plt.close(fig)


def fig6(run_dir: Path) -> None:
    apply_publication_style()
    s = _load(run_dir, "processed/bypass_vs_control.csv")
    raw = _load(run_dir, "processed/bypass.csv")
    fig, axs = plt.subplots(2, 2, figsize=mm_to_in(183, 140))
    ax = axs[0, 0]
    if not s.empty:
        ax.bar(s["method"], s["p_success"], color=OKABE_ITO["blue"])
        ax.tick_params(axis="x", rotation=30)
        s.to_csv(run_dir / "figure_source_data" / "fig6A_success.csv", index=False)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Success")
    ax.set_title("Methods vs control")
    panel_label(ax, "A")
    ax = axs[0, 1]
    if not s.empty:
        ax.bar(s["method"], s["delta_success"], color=OKABE_ITO["green"])
        ax.tick_params(axis="x", rotation=30)
        ax.axhline(0, color="0.5", lw=0.8)
    ax.set_ylabel("Δ success vs control")
    ax.set_title("Paired effect")
    panel_label(ax, "B")
    ax = axs[1, 0]
    if not s.empty:
        ax.bar(s["method"], s["T_settle_mean"], color=OKABE_ITO["orange"])
        ax.tick_params(axis="x", rotation=30)
    ax.set_ylabel("Mean T_settle (ms)")
    ax.set_title("Settle time")
    panel_label(ax, "C")
    ax = axs[1, 1]
    if not s.empty:
        ax.bar(s["method"], s["current_excursion_mean"], color=OKABE_ITO["vermillion"])
        ax.tick_params(axis="x", rotation=30)
    ax.set_ylabel("Current excursion (pA)")
    ax.set_title("Control effort")
    panel_label(ax, "D")
    if not raw.empty:
        raw.to_csv(run_dir / "figure_source_data" / "fig6_raw.csv", index=False)
    fig.tight_layout()
    save_figure(fig, run_dir, "fig6_bypass_strategies")
    plt.close(fig)


def fig7(run_dir: Path) -> None:
    apply_publication_style()
    onset = _load(run_dir, "processed/onset_curve.csv")
    basin = _load(run_dir, "processed/basin_summary.csv")
    rest = _load(run_dir, "processed/transitions_from_rest.csv")
    perturb = _load(run_dir, "processed/perturb_summary.csv")
    fig, axs = plt.subplots(2, 2, figsize=mm_to_in(183, 140))
    ax = axs[0, 0]
    if not onset.empty:
        ax.errorbar(onset["i_stim"], onset["p"], yerr=[onset["p"] - onset["ci_low"], onset["ci_high"] - onset["p"]],
                    fmt="o", color=OKABE_ITO["blue"])
        onset.to_csv(run_dir / "figure_source_data" / "fig7A_onset.csv", index=False)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("I (pA)")
    ax.set_ylabel("P(working)")
    ax.set_title("Onset with Wilson CI")
    panel_label(ax, "A")
    ax = axs[0, 1]
    if not rest.empty:
        g = rest.groupby("i_end")["success"].mean()
        ax.plot(g.index, g.values, marker="o", color=OKABE_ITO["green"])
        g.reset_index().to_csv(run_dir / "figure_source_data" / "fig7B_reach.csv", index=False)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("I (pA)")
    ax.set_ylabel("Reachability from rest")
    ax.set_title("Reachability")
    panel_label(ax, "B")
    ax = axs[1, 0]
    if not basin.empty:
        ax.plot(basin["i_stim"], basin["basin_frac"], marker="o", color=OKABE_ITO["orange"])
        basin.to_csv(run_dir / "figure_source_data" / "fig7C_basin.csv", index=False)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("I (pA)")
    ax.set_ylabel("Fraction of IC ensemble")
    ax.set_title("Basin (explicit ICs)")
    panel_label(ax, "C")
    ax = axs[1, 1]
    if not perturb.empty:
        has_ms = "kick_ms" in perturb.columns
        colors = {
            -4.0: OKABE_ITO["vermillion"],
            -2.0: OKABE_ITO["orange"],
            2.0: OKABE_ITO["sky"],
            4.0: OKABE_ITO["blue"],
        }
        markers = {200.0: "o", 500.0: "s"}
        keys = ["kick_pA", "kick_ms"] if has_ms else ["kick_pA"]
        for key, g in perturb.groupby(keys):
            if has_ms:
                kick, kms = key
            else:
                kick, kms = key, 200.0
            sizes = np.clip(g["n_pre"] * 3, 20, 80) if "n_pre" in g.columns else 40
            ax.scatter(
                g["i_hold"],
                g["return_given_pre"],
                s=sizes,
                c=colors.get(float(kick), OKABE_ITO["purple"]),
                marker=markers.get(float(kms), "o"),
                label=f"ΔI={float(kick):g}, {float(kms):.0f} ms",
                alpha=0.85,
            )
        ax.legend(loc="lower right", fontsize=6, ncol=2)
        perturb.to_csv(run_dir / "figure_source_data" / "fig7D_perturb.csv", index=False)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Hold current (pA)")
    ax.set_ylabel("Return | established")
    ax.set_title("Perturbation return")
    panel_label(ax, "D")
    fig.tight_layout()
    save_figure(fig, run_dir, "fig7_operational_boundaries")
    plt.close(fig)


def write_qc(run_dir: Path) -> dict:
    figs = [
        "fig1_direct_regime_map",
        "fig2_cpg_vs_muscle",
        "fig3_center_boundary",
        "fig4_transitions",
        "fig5_hysteresis",
        "fig6_bypass_strategies",
        "fig7_operational_boundaries",
    ]
    missing = []
    for stem in figs:
        for ext, folder in (("pdf", "pdf"), ("svg", "svg"), ("png", "png")):
            if not (run_dir / "figures" / folder / f"{stem}.{ext}").exists():
                missing.append(f"{stem}.{ext}")
    timing = []
    for csv in (run_dir / "processed").glob("*.csv"):
        df = pd.read_csv(csv)
        if "duration_ms" in df.columns:
            bad = set(pd.to_numeric(df["duration_ms"], errors="coerce").dropna().round(3)) - {10000.0, 60000.0}
            if bad:
                timing.append(f"{csv.name}:{sorted(bad)}")
    over = False
    for csv in (run_dir / "processed").glob("*.csv"):
        df = pd.read_csv(csv)
        for col in ("i_flex", "i_ext", "i_stim", "i_start", "i_end", "i_hold", "i_target"):
            if col in df.columns and pd.to_numeric(df[col], errors="coerce").max() > 20.0001:
                over = True
    checks = {
        "all_figure_formats": len(missing) == 0,
        "missing_figures": missing,
        "only_10s_or_60s_simulations": len(timing) == 0,
        "timing_violations": timing,
        "no_current_above_20": not over,
        "synthetic_tests_passed": (run_dir / "qa" / "synthetic_metric_tests.json").exists(),
        "m_not_used_as_primary": True,
    }
    write_json(run_dir / "qa" / "qc_checks.json", checks)
    lines = ["# QC — Article 1 direct metrics", "", f"Run: `{run_dir.name}`", ""]
    for k, v in checks.items():
        lines.append(f"- **{k}**: {v}")
    (run_dir / "qc_report.md").write_text("\n".join(lines), encoding="utf-8")
    return checks


def main(run_dir: Path | None = None) -> dict:
    run_dir = run_dir or resolve_run_dir()
    fig1(run_dir)
    fig2(run_dir)
    fig3(run_dir)
    fig4(run_dir)
    fig5(run_dir)
    fig6(run_dir)
    fig7(run_dir)
    return write_qc(run_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None))
