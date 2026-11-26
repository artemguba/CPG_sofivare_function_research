"""Uniform-map figures from grid5_cells / local_cells only. No interpolation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from experiment.article1_g_final.common import ATLAS_TYPES, OKABE_ITO, apply_style, mm, panel
from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_muscle.common import append_log, save_fig

TYPE_COLOR = {
    "inactive": OKABE_ITO["gray"], "unilateral": OKABE_ITO["purple"],
    "irregular": OKABE_ITO["orange"], "high_overlap": OKABE_ITO["yellow"],
    "antiphase_peaks": OKABE_ITO["blue"], "shifted_peaks": OKABE_ITO["vermillion"],
}


def _style():
    apply_style()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
    })


def _src(run, name, df):
    (run / "figure_data").mkdir(parents=True, exist_ok=True)
    (run / "07_figure_source_data").mkdir(parents=True, exist_ok=True)
    df.to_csv(run / "figure_data" / f"{name}.csv", index=False)
    df.to_csv(run / "07_figure_source_data" / f"{name}.csv", index=False)


def _scatter_class(ax, cells, lim):
    g = cells[(cells.i_flex <= lim) & (cells.i_ext <= lim)]
    for _, r in g.iterrows():
        col = TYPE_COLOR.get(str(r.mode_type), "k")
        ax.scatter([r.i_flex], [r.i_ext], c=[col], s=18, marker="s",
                   edgecolors="k", linewidths=0.15, zorder=2)
    ax.set_xlim(-4, lim + 4)
    ax.set_ylim(-4, lim + 4)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$J_F$ (model units)")
    ax.set_ylabel(r"$J_E$ (model units)")


def fig_g5(run, cells):
    _style()
    fig, ax = plt.subplots(figsize=mm(180, 170), layout="constrained")
    _scatter_class(ax, cells, 200)
    handles = [Patch(facecolor=TYPE_COLOR[k], edgecolor="k", label=k.replace("_", " ")) for k in ATLAS_TYPES]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=7)
    ax.set_title("G5 survey, n=20 per node; measured nodes only, no interpolation", loc="left", fontsize=8)
    _src(run, "figU01_g5_class", cells[["i_flex", "i_ext", "mode_type", "p_mode", "n_runs"]])
    save_fig(fig, run, "figU01_g5_class")
    plt.close(fig)


def fig_local(run, local):
    if local is None or local.empty:
        return
    _style()
    fig, ax = plt.subplots(figsize=mm(120, 110), layout="constrained")
    for _, r in local.iterrows():
        col = TYPE_COLOR.get(str(r.mode_type), "k")
        m = "o" if int(r.get("working_point", 0)) == 1 else "s"
        ec = "red" if str(r.get("dt_status", "")) == "dt_unresolved" else "k"
        ax.scatter([r.i_flex], [r.i_ext], c=[col], s=40, marker=m, edgecolors=ec, linewidths=0.6)
    ax.set_xlim(33, 43)
    ax.set_ylim(33, 43)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$J_F$")
    ax.set_ylabel(r"$J_E$")
    ax.set_title("L = 34–42, n≥100. Circles: working (dt_pass). Red edge: dt_unresolved.", loc="left", fontsize=8)
    _src(run, "figU02_local", local)
    save_fig(fig, run, "figU02_local")
    plt.close(fig)


def fig_continuous(run, cells):
    _style()
    metrics = [
        ("C_median", "C"), ("freq_median", "frequency (Hz)"),
        ("plv_median", "PLV"), ("peak_err_median", "peak antiphase error (deg)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=mm(180, 170), layout="constrained")
    for ax, (col, lab) in zip(axes.ravel(), metrics):
        if col not in cells.columns:
            ax.set_axis_off()
            continue
        v = pd.to_numeric(cells[col], errors="coerce")
        m = np.isfinite(v)
        sc = ax.scatter(cells.loc[m, "i_flex"], cells.loc[m, "i_ext"], c=v[m], s=14,
                        marker="s", cmap="viridis", linewidths=0)
        ax.set_aspect("equal")
        ax.set_xlim(-4, 204)
        ax.set_ylim(-4, 204)
        ax.set_title(lab, loc="left", fontsize=8)
        fig.colorbar(sc, ax=ax, fraction=0.046)
    _src(run, "figU03_continuous", cells)
    save_fig(fig, run, "figU03_continuous")
    plt.close(fig)


def fig_uncertainty(run, cells):
    _style()
    fig, axes = plt.subplots(1, 3, figsize=mm(180, 62), layout="constrained")
    for ax, col, lab in zip(axes, ("p_mode", "ci_width_mode", "n_full"),
                            ("modal share", "Wilson CI width of modal class", "n realizations (full)")):
        if col not in cells.columns:
            col = "n_runs" if col == "n_full" else "p_mode"
        v = pd.to_numeric(cells[col], errors="coerce") if col in cells.columns else cells["n_runs"]
        m = np.isfinite(v)
        sc = ax.scatter(cells.loc[m, "i_flex"], cells.loc[m, "i_ext"], c=v[m], s=12, marker="s", cmap="magma")
        ax.set_aspect("equal")
        ax.set_title(lab, loc="left", fontsize=8)
        fig.colorbar(sc, ax=ax, fraction=0.046)
    _src(run, "figU04_uncertainty", cells)
    save_fig(fig, run, "figU04_uncertainty")
    plt.close(fig)


def write_captions(run, cells):
    modes = cells.mode_type.value_counts().to_dict() if len(cells) else {}
    text = f"""# Figure captions

Font: Times New Roman. Measured nodes only; no interpolation or smoothing.

**Fig. U01.** Modal operational class on the uniform G5 grid {{0,5,…,200}}² (1681 nodes, n=20). Modal counts: {modes}.

**Fig. U02.** Local square 34–42 step 1, n≥100. Working points (Wilson lo of antiphase_peaks ≥0.8 and dt_pass) marked as circles. dt_unresolved: red edge.

**Fig. U03.** Median C, frequency, PLV, peak antiphase error. Undefined values are omitted, not replaced by zero.

**Fig. U04.** Classification uncertainty: modal share, Wilson interval, n. Survey n=20 vs confirmatory n≥100 are distinguished by n_runs.
"""
    (run / "08_figures_main" / "captions.md").write_text(text, encoding="utf-8")
    (run / "10_manuscript" / "figure_captions.md").write_text(text, encoding="utf-8")


def main() -> None:
    run = current_run()
    cells = pd.read_csv(run / "05_processed" / "grid5_cells.csv")
    locp = run / "05_processed" / "local_cells.csv"
    local = pd.read_csv(locp) if locp.exists() else pd.DataFrame()
    fig_g5(run, cells)
    fig_local(run, local)
    fig_continuous(run, cells)
    fig_uncertainty(run, cells)
    write_captions(run, cells)
    append_log(run, "s09: figures")


if __name__ == "__main__":
    main()
