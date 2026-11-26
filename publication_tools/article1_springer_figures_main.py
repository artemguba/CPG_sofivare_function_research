from __future__ import annotations

from io import BytesIO
from pathlib import Path
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
if SCRIPT_DIR.name == "article1_springer_figures_EN_20261020":
    ROOT = SCRIPT_DIR.parent
    OUT = SCRIPT_DIR
else:
    ROOT = SCRIPT_DIR
    OUT = ROOT / "article1_springer_figures_EN_20261020"
OUT.mkdir(exist_ok=True)
DATA_DIR = OUT / "source_data"
ARCHIVE = Path(
    r"C:\Users\vvguba\Downloads\Telegram Desktop\20261016_154317_b6e22e42d245_tables_code_figures.zip"
)
PREFIX = "20261016_154317_b6e22e42d245/07_figure_source_data/"

MM = 1 / 25.4
FULL_WIDTH = 174 * MM
BLUE = "#0072B2"
ORANGE = "#D55E00"
GRAY = "#555555"
PALE = "#E7E7E7"
BLACK = "#171717"

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "lines.linewidth": 1.15,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def source_csv(name: str) -> pd.DataFrame:
    local = DATA_DIR / name
    if local.exists():
        return pd.read_csv(local)
    with zipfile.ZipFile(ARCHIVE) as archive:
        raw = archive.read(PREFIX + name)
    DATA_DIR.mkdir(exist_ok=True)
    local.write_bytes(raw)
    return pd.read_csv(BytesIO(raw))


def style_axis(ax: plt.Axes, *, xgrid: bool = False, ygrid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=2.6, pad=2.5)
    if xgrid:
        ax.grid(axis="x", color="#D6D6D6", linewidth=0.4)
    if ygrid:
        ax.grid(axis="y", color="#E2E2E2", linewidth=0.4)
    ax.set_axisbelow(True)


def label_panel(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.11,
        1.02,
        label,
        transform=ax.transAxes,
        weight="bold",
        fontsize=9,
        ha="left",
        va="bottom",
        clip_on=False,
    )


def export_figure(fig: plt.Figure, name: str) -> None:
    eps = OUT / f"{name}.eps"
    pdf = OUT / f"{name}.pdf"
    png = OUT / f"{name}.png"
    tif = OUT / f"{name}.tif"
    fig.savefig(eps, format="eps")
    fig.savefig(pdf, format="pdf")
    fig.savefig(png, format="png", dpi=600)
    with Image.open(png) as img:
        img.convert("RGB").save(tif, format="TIFF", compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    print(name, eps.stat().st_size, pdf.stat().st_size, tif.stat().st_size)


def figure2_map() -> None:
    d = source_csv("figF01_map.csv")
    assert len(d) == 232 and int(d.n_runs.sum()) == 7520
    categories = [
        ("inactive", "Inactive", "s", "#555555"),
        ("unilateral", "Unilateral", "D", "#88419D"),
        ("irregular", "Irregular", "X", "#6B6B6B"),
        ("high_overlap", "High overlap", "o", "#A36E00"),
        ("antiphase_peaks", "Near-antiphase peaks", "^", BLUE),
        ("shifted_peaks", "Shifted peaks", "v", ORANGE),
    ]
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(FULL_WIDTH, 112 * MM),
        gridspec_kw={"width_ratios": [1.23, 1]},
    )
    for ax, label, limits in zip(axs, ("a", "b"), ((-4, 204, -4, 204), (-2, 52, -2, 52))):
        for key, _name, marker, color in categories:
            rows = d[d.mode_type == key]
            for mixed in (False, True):
                part = rows[rows.mixed.astype(bool) == mixed]
                if part.empty:
                    continue
                ax.scatter(
                    part.i_flex,
                    part.i_ext,
                    s=22 + 25 * part.p_mode,
                    marker=marker,
                    facecolors="white" if mixed else color,
                    edgecolors=color if mixed else BLACK,
                    linewidths=0.9 if mixed else 0.35,
                    zorder=3,
                )
        ax.set_xlim(limits[0], limits[1])
        ax.set_ylim(limits[2], limits[3])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Flexor current (model units)")
        ax.set_ylabel("Extensor current (model units)")
        ax.set_xticks(np.arange(0, 201, 40) if label == "a" else np.arange(0, 51, 10))
        ax.set_yticks(np.arange(0, 201, 40) if label == "a" else np.arange(0, 51, 10))
        style_axis(ax)
        label_panel(ax, label)
    handles = [
        Line2D([], [], linestyle="none", marker=marker, markersize=5.5,
               markerfacecolor=color, markeredgecolor=BLACK, markeredgewidth=0.4, label=name)
        for _key, name, marker, color in categories
    ]
    handles.append(
        Line2D([], [], linestyle="none", marker="o", markersize=5.5,
               markerfacecolor="white", markeredgecolor=BLACK, label="Open: modal share < 0.70")
    )
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=4, frameon=False, columnspacing=1.4, handletextpad=0.45)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.97, bottom=0.19, wspace=0.25)
    export_figure(fig, "Fig2")


def figure3_diagonal() -> None:
    d = source_csv("figF02_diag.csv")
    metrics = [
        ("freq", "Frequency (Hz)", (4.7, 7.0)),
        ("C", "Overlap index C", (0.17, 0.275)),
        ("peak_err", "Peak antiphase error (deg)", (0, 21)),
    ]
    fig, axs = plt.subplots(3, 1, figsize=(FULL_WIDTH, 130 * MM), sharex=True)
    for ax, (metric, ylabel, ylim), label in zip(axs, metrics, ("a", "b", "c")):
        r = d[d.metric == metric].sort_values("i_flex")
        assert len(r) == 13
        ax.axvspan(37.5, 41.5, color="#F0F0F0", zorder=0)
        for segment, group in r[r.dt_confirmed.eq(1)].groupby("line_segment_id"):
            ordered = group.sort_values("i_flex")
            if len(ordered) > 1:
                ax.plot(ordered.i_flex, ordered["median"], color=BLACK, linewidth=1.0, zorder=2)
        for confirmed, marker, face, edge in (
            (True, "o", BLACK, BLACK),
            (False, "s", "white", ORANGE),
        ):
            p = r[r.dt_confirmed.eq(int(confirmed))]
            if p.empty:
                continue
            y = p["median"].to_numpy()
            err = np.vstack([y - p.ci_lo.to_numpy(), p.ci_hi.to_numpy() - y])
            ax.errorbar(p.i_flex, y, yerr=err, fmt=marker, markersize=4.0,
                        markerfacecolor=face, markeredgecolor=edge, markeredgewidth=0.8,
                        ecolor=edge, capsize=2.0, elinewidth=0.7, linestyle="none", zorder=3)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_xlim(33.5, 46.5)
        style_axis(ax, ygrid=True)
        label_panel(ax, label)
    axs[-1].set_xticks(np.arange(34, 47, 2))
    axs[-1].set_xlabel("Equal currents, JF = JE (model units)")
    legend = [
        Line2D([], [], marker="o", linestyle="-", color=BLACK, markersize=4,
               label="Step check passed"),
        Line2D([], [], marker="s", linestyle="none", markerfacecolor="white",
               markeredgecolor=ORANGE, color=ORANGE, markersize=4, label="Class-share check not passed"),
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               frameon=False, ncol=2, handlelength=1.8)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.91, bottom=0.11, hspace=0.32)
    export_figure(fig, "Fig3")


def figure5_factorial() -> None:
    d = source_csv("figF03_fact.csv")
    assert len(d) == 8
    metrics = [
        ("C_mean", "C_mean_lo", "C_mean_hi", "Mean overlap C", (0.205, 0.29)),
        ("freq_mean", "freq_mean_lo", "freq_mean_hi", "Frequency (Hz)", (4.65, 6.05)),
        ("peak_err_mean", "peak_err_mean_lo", "peak_err_mean_hi", "Peak antiphase error (deg)", (5, 67)),
    ]
    conditions = ["Iold_Sold", "Inew_Sold", "Iold_Snew", "Inew_Snew"]
    tick_labels = ["old J\nold σ", "new J\nold σ", "old J\nnew σ", "new J\nnew σ"]
    fig, axs = plt.subplots(3, 2, figsize=(FULL_WIDTH, 139 * MM), sharex="col")
    letters = "abcdef"
    for row, (metric, lo, hi, ylabel, ylim) in enumerate(metrics):
        for col, branch in enumerate(("fe", "ef")):
            ax = axs[row, col]
            subset = d[d.branch == branch].set_index("condition").loc[conditions]
            for x, (_, r) in enumerate(subset.iterrows()):
                marker = "o" if x in (0, 2) else "s"
                color = BLACK if x in (0, 2) else BLUE
                ax.errorbar(x, r[metric], yerr=[[r[metric] - r[lo]], [r[hi] - r[metric]]],
                            fmt=marker, color=color, markeredgecolor=color,
                            markerfacecolor="white" if x >= 2 else color,
                            markeredgewidth=0.9, markersize=4.5, capsize=2.3,
                            elinewidth=0.75, zorder=3)
            ax.axvline(1.5, color="#C6C6C6", linewidth=0.6)
            ax.set_xlim(-0.55, 3.55)
            ax.set_ylim(*ylim)
            ax.set_ylabel(ylabel if col == 0 else "")
            ax.set_xticks(range(4), tick_labels if row == 2 else ["", "", "", ""])
            style_axis(ax, ygrid=True)
            ax.text(0.015, 0.98, letters[row * 2 + col], transform=ax.transAxes,
                    weight="bold", fontsize=9, ha="left", va="top")
    fig.text(0.30, 0.985, "J: (120, 120) → (190, 50)", ha="center", va="top", fontsize=9)
    fig.text(0.75, 0.985, "J: (120, 120) → (50, 190)", ha="center", va="top", fontsize=9)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.93, bottom=0.145, hspace=0.27, wspace=0.17)
    export_figure(fig, "Fig5")


def figure6_switch_traces() -> None:
    d = source_csv("figF04_early.csv")
    pairs = ["onset_fwd", "boundary_fwd", "sym_asym_fe_fwd", "within_fwd"]
    assert set(d.pair) == set(pairs)
    fig, axs = plt.subplots(2, 2, figsize=(FULL_WIDTH, 108 * MM), sharex=True)
    for ax, pair, label in zip(axs.flat, pairs, "abcd"):
        r = d[d.pair == pair].sort_values("t_s")
        ax.axvspan(8.0, 8.4, color=PALE, zorder=0)
        ax.plot(r.t_s, r.F_flex, color=BLUE, linewidth=0.9, label="Flexor", zorder=2)
        ax.plot(r.t_s, r.F_ext, color=ORANGE, linewidth=0.9,
                linestyle=(0, (4, 2)), label="Extensor", zorder=2)
        ax.axvline(8.0, color=BLACK, linewidth=0.7, linestyle=":", zorder=3)
        ax.set_xlim(7.8, 10.5)
        ax.set_ylim(-0.15, max(r.F_flex.max(), r.F_ext.max()) * 1.13)
        ax.set_ylabel("Force (model units)")
        style_axis(ax)
        label_panel(ax, label)
    for ax in axs[-1]:
        ax.set_xlabel("Time (s)")
    fig.legend(handles=[
        Line2D([], [], color=BLUE, label="Flexor"),
        Line2D([], [], color=ORANGE, linestyle=(0, (4, 2)), label="Extensor"),
        Line2D([], [], color=BLACK, linestyle=":", label="Current switch"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.09, right=0.965, top=0.90, bottom=0.12, hspace=0.27, wspace=0.17)
    export_figure(fig, "Fig6")


def figure7_cycle_response() -> None:
    d = source_csv("figF05_plot_data.csv")
    panels = ["boundary_fwd", "fixsig_fwd", "onset_fwd", "sym_asym_ef_fwd"]
    metrics = [("C", "Overlap C", (0.045, 0.39)),
               ("period_ms", "Period (ms)", (125, 310))]
    assert set(d.panel_id) == set(panels)
    fig, axs = plt.subplots(4, 2, figsize=(FULL_WIDTH, 181 * MM), sharex=True)
    for row, panel in enumerate(panels):
        for col, (metric, ylabel, ylim) in enumerate(metrics):
            ax = axs[row, col]
            part = d[(d.panel_id == panel) & (d.metric == metric)]
            switch = part[part.series_role == "switch"].sort_values("cycle_index")
            sham = part[part.series_role == "sham_end"].sort_values("cycle_index")
            assert len(switch) == len(sham) == 12
            x = switch.cycle_index.to_numpy()
            ax.fill_between(x, switch.ci_lo.to_numpy(), switch.ci_hi.to_numpy(),
                            color=PALE, linewidth=0, zorder=1)
            ax.plot(x, switch["median"].to_numpy(), color=BLACK, marker="o", markersize=2.2,
                    linewidth=1.0, label="Switch", zorder=3)
            ax.plot(sham.cycle_index, sham["median"], color=BLUE, linestyle=(0, (4, 2)),
                    linewidth=1.0, label="Matched sham", zorder=2)
            stationary = part[part.series_role == "stationary"].sort_values("cycle_index")
            if len(stationary):
                ax.plot(stationary.cycle_index, stationary["median"], color=ORANGE,
                        linestyle=":", linewidth=0.9, label="Stationary", zorder=2)
            ax.set_xlim(-0.2, 11.2)
            ax.set_ylim(*ylim)
            ax.set_ylabel(ylabel)
            ax.set_xticks([0, 3, 6, 9, 11])
            style_axis(ax)
            label_panel(ax, chr(97 + 2 * row + col))
    for ax in axs[-1]:
        ax.set_xlabel("Cycle after first 400 ms")
    fig.legend(handles=[
        Line2D([], [], color=BLACK, marker="o", markersize=3, label="Switch, 95% CI shaded"),
        Line2D([], [], color=BLUE, linestyle=(0, (4, 2)), label="Matched sham"),
        Line2D([], [], color=ORANGE, linestyle=":", label="Stationary"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.998), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.93, bottom=0.085, hspace=0.34, wspace=0.21)
    export_figure(fig, "Fig7")


if __name__ == "__main__":
    figure2_map()
    figure3_diagonal()
    figure5_factorial()
    figure6_switch_traces()
    figure7_cycle_response()
