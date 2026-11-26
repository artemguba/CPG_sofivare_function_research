"""Replot four final Article 1 supplement figures without changing their data."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parent
ARCHIVE = Path(
    r"C:\Users\vvguba\Downloads\Telegram Desktop\20261016_154317_b6e22e42d245_tables_code_figures.zip"
)
PREFIX = "20261016_154317_b6e22e42d245/07_figure_source_data/"
OUT = ROOT / "_article1_supp_20261022_figures"
OUT.mkdir(exist_ok=True)

BLUE = "#0072B2"
VERMILION = "#D55E00"
PURPLE = "#7B4FA3"
GOLD = "#A87900"
GRAY = "#6A6A6A"

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def source(name: str) -> pd.DataFrame:
    with zipfile.ZipFile(ARCHIVE) as package:
        raw = package.read(PREFIX + name)
    return pd.read_csv(io.BytesIO(raw))


def save(fig: plt.Figure, stem: str) -> None:
    dest = OUT / f"{stem}.png"
    fig.savefig(dest, dpi=300, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)
    print(dest, dest.stat().st_size)


def fmt_current(row: pd.Series) -> str:
    return f"({row.i_flex:g}, {row.i_ext:g})"


def fig_s01() -> None:
    d = source("figS01_dt.csv")
    assert len(d) == 32
    assert d["overall"].value_counts().to_dict() == {"pass": 19, "fail": 13}
    assert set(d["continuous_status"]) == {"pass", "fail", "N/A_rest"}

    fig = plt.figure(figsize=(7.25, 10.85), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[2.45, 7.75], hspace=0.16)
    ax = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])

    x = np.arange(1, len(d) + 1)
    levels = {"fail": 0.0, "N/A_rest": 0.5, "pass": 1.0}
    ax.axhline(0.5, color="#D9D9D9", lw=0.65)
    ax.scatter(
        x - 0.15,
        [levels[s] for s in d["continuous_status"]],
        marker="o",
        s=48,
        color=BLUE,
        edgecolors="white",
        linewidths=0.45,
        label="Continuous metrics",
        zorder=3,
    )
    ax.scatter(
        x + 0.15,
        [levels[s] for s in d["class_share_status"]],
        marker="s",
        s=47,
        color=VERMILION,
        edgecolors="white",
        linewidths=0.45,
        label="Class shares",
        zorder=3,
    )
    ax.set_xlim(0.35, 32.7)
    ax.set_ylim(-0.14, 1.19)
    ax.set_yticks([0, 0.5, 1], ["Fail", "N/A for rest", "Pass"])
    ax.set_xticks(x, d["short_id"], rotation=65, ha="right", fontsize=8.0)
    ax.set_xlabel("Numerical-step comparison ID")
    ax.set_title("Selected numerical-step comparisons", loc="left", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False)
    ax.grid(axis="y", color="#E8E8E8", lw=0.6)
    ax.set_axisbelow(True)

    rows = []
    for _, r in d.iterrows():
        if pd.notna(r.get("noise_sigma_flex")):
            noise = f"fixed ({r.noise_sigma_flex:g}, {r.noise_sigma_ext:g})"
        else:
            noise = "relative"
        rows.append(
            [
                r.short_id,
                fmt_current(r),
                noise,
                f"{r.dt_coarse:g} / {r.dt_fine:g}",
                "N/A rest" if r.continuous_status == "N/A_rest" else r.continuous_status,
                r.class_share_status,
                r.overall,
            ]
        )
    ax_tbl.axis("off")
    tbl = ax_tbl.table(
        cellText=rows,
        colLabels=["ID", "Current pair", "Noise", "dt pair (ms)", "Continuous", "Class", "Overall"],
        colWidths=[0.075, 0.155, 0.19, 0.205, 0.135, 0.105, 0.105],
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.015, 1.0, 0.98],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.05)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_linewidth(0.35)
        cell.set_edgecolor("#D0D0D0")
        if row == 0:
            cell.set_facecolor("#E8EFF5")
            cell.get_text().set_weight("bold")
        elif row % 2 == 0:
            cell.set_facecolor("#F7F7F7")
    fig.text(
        0.5,
        -0.005,
        "Selected earlier conditions; this is not a convergence map for every node of the uniform G5 atlas.",
        ha="center",
        va="top",
        fontsize=8.8,
    )
    save(fig, "figS01_dt_english_tnr")


def fig_s02() -> None:
    d = source("figS02_synth.csv")
    assert len(d) == 15 and d["pass"].astype(str).str.lower().eq("true").all()
    fig, ax = plt.subplots(figsize=(7.1, 5.0), layout="constrained")
    y = np.arange(len(d))
    ax.barh(y, d["pass"].astype(int), height=0.66, color=BLUE, edgecolor="white")
    ax.set_yticks(y, [str(s).replace("_", " ") for s in d["test"]])
    ax.invert_yaxis()
    ax.set_ylim(len(d) - 0.3, -1.35)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 1], ["Fail (0)", "Pass (1)"])
    ax.set_xlabel("Test result")
    ax.set_title("Synthetic validation of the muscle-output classifier: 15/15 passed", loc="left", pad=8)
    ax.legend(handles=[Patch(facecolor=BLUE, edgecolor="white", label="Passed synthetic test")],
              loc="upper right", frameon=False)
    ax.grid(axis="x", color="#E5E5E5", lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "figS02_synth_english_tnr")


def fig_s03() -> None:
    d = source("figS03_sens.csv")
    assert len(d) == 9
    fig, ax = plt.subplots(figsize=(7.1, 4.65), layout="constrained")
    x = np.arange(len(d))
    series = [
        ("share_high_overlap", "High overlap", GOLD),
        ("share_antiphase_peaks", "Antiphase peaks", BLUE),
        ("share_shifted_peaks", "Shifted peaks", VERMILION),
        ("share_unilateral", "Unilateral", PURPLE),
        ("share_inactive", "Inactive", GRAY),
    ]
    for name, label, color in series:
        ax.plot(x, d[name], marker="o", markersize=4.9, linewidth=1.8, color=color, label=label)
    for boundary in (2.5, 5.5):
        ax.axvline(boundary, color="#B8B8B8", lw=0.7, ls="--", zorder=0)
    ax.set_xticks(
        x,
        [f"C≤{r.C_max:.2f}\nε≤{r.peak_err_max:g}°" for _, r in d.iterrows()],
        rotation=0,
        fontsize=8.4,
    )
    ax.set_ylim(-0.015, 1.015)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("Share of classified trajectories")
    ax.set_xlabel("Classification thresholds (ε = peak-phase error limit)")
    ax.set_title("Sensitivity of operational classes to thresholds", loc="left", pad=7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, frameon=False)
    ax.grid(axis="y", color="#E5E5E5", lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "figS03_sens_english_tnr")


def fig_noise() -> None:
    d = source("figS_noise_controls.csv")
    assert len(d) == 6
    assert set(d["stage"]) == {"sens_abs005", "sens_off"}
    assert d["n_runs"].eq(40).all()
    pairs = [(50.0, 190.0), (120.0, 120.0), (190.0, 50.0)]
    fig, ax = plt.subplots(figsize=(7.1, 3.35), layout="constrained")
    for stage, offset, label, color, marker in [
        ("sens_off", -0.12, "No noise (σ = 0)", BLUE, "o"),
        ("sens_abs005", 0.12, "Fixed noise (σ = 0.05)", VERMILION, "s"),
    ]:
        g = d[d["stage"] == stage].copy()
        g["order"] = [pairs.index((float(a), float(b))) for a, b in zip(g.i_flex, g.i_ext)]
        g = g.sort_values("order")
        y = g["order"].to_numpy(dtype=float) + offset
        med = g["C_median"].to_numpy(dtype=float)
        lo = g["C_lo"].to_numpy(dtype=float)
        hi = g["C_hi"].to_numpy(dtype=float)
        assert np.all(lo <= med) and np.all(med <= hi)
        ax.errorbar(
            med,
            y,
            xerr=[med - lo, hi - med],
            fmt=marker,
            color=color,
            ecolor=color,
            capsize=3.0,
            markersize=6,
            linewidth=1.35,
            label=label,
        )
    ax.set_yticks(range(3), [f"({a:g}, {b:g})" for a, b in pairs])
    ax.invert_yaxis()
    ax.set_ylim(2.6, -0.6)
    ax.set_xlabel("Median muscle-force overlap C (95% bootstrap CI)")
    ax.set_ylabel("Current pair (flexor, extensor)")
    ax.set_title("Zero- and near-zero-noise controls (n = 40 per condition)", loc="left", pad=7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.23), ncol=2, frameon=False)
    ax.grid(axis="x", color="#E5E5E5", lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "figS_noise_controls_english_tnr")


if __name__ == "__main__":
    fig_s01()
    fig_s02()
    fig_s03()
    fig_noise()
