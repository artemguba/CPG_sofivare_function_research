"""Rebuild Article 1 Figures 5–7 with larger Times New Roman panel legends."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

import build_fig2_fig3_fig5_fig6_fig7 as source


MM = 1 / 25.4
WIDTH = 174 * MM
BLUE = source.BLUE
ORANGE = source.ORANGE
BLACK = source.BLACK
PALE = source.PALE

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 10.5,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.7,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(
        0.012,
        0.975,
        letter,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11,
        fontweight="bold",
        zorder=10,
    )


def panel_legend(ax: plt.Axes, handles: list, *, ncol: int = 2) -> None:
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        bbox_transform=ax.transAxes,
        ncol=ncol,
        frameon=False,
        borderaxespad=0,
        columnspacing=0.55,
        handlelength=1.25,
        handletextpad=0.3,
        labelspacing=0.22,
        fontsize=9.7,
    )


def figure5() -> None:
    d = source.source_csv("figF03_fact.csv")
    assert len(d) == 8
    metrics = [
        ("C_mean", "C_mean_lo", "C_mean_hi", "Mean overlap C", (0.205, 0.29)),
        ("freq_mean", "freq_mean_lo", "freq_mean_hi", "Frequency (Hz)", (4.65, 6.05)),
        ("peak_err_mean", "peak_err_mean_lo", "peak_err_mean_hi", "Peak antiphase error (deg)", (5, 67)),
    ]
    conditions = ["Iold_Sold", "Inew_Sold", "Iold_Snew", "Inew_Snew"]
    tick_labels = ["old J\nold σ", "new J\nold σ", "old J\nnew σ", "new J\nnew σ"]
    legend_handles = [
        Line2D([], [], marker="o", linestyle="none", color=BLACK,
               markerfacecolor=BLACK, markersize=5.5, label="Old J, old σ"),
        Line2D([], [], marker="s", linestyle="none", color=BLUE,
               markerfacecolor=BLUE, markersize=5.5, label="New J, old σ"),
        Line2D([], [], marker="o", linestyle="none", color=BLACK,
               markerfacecolor="white", markersize=5.5, label="Old J, new σ"),
        Line2D([], [], marker="s", linestyle="none", color=BLUE,
               markerfacecolor="white", markersize=5.5, label="New J, new σ"),
    ]
    fig, axs = plt.subplots(3, 2, figsize=(WIDTH, 175 * MM), sharex="col")
    for row, (metric, lo, hi, ylabel, ylim) in enumerate(metrics):
        for col, branch in enumerate(("fe", "ef")):
            ax = axs[row, col]
            subset = d[d.branch == branch].set_index("condition").loc[conditions]
            for x, (_, rec) in enumerate(subset.iterrows()):
                marker = "o" if x in (0, 2) else "s"
                color = BLACK if x in (0, 2) else BLUE
                ax.errorbar(
                    x,
                    rec[metric],
                    yerr=[[rec[metric] - rec[lo]], [rec[hi] - rec[metric]]],
                    fmt=marker,
                    color=color,
                    markeredgecolor=color,
                    markerfacecolor="white" if x >= 2 else color,
                    markeredgewidth=1.0,
                    markersize=5.5,
                    capsize=2.8,
                    elinewidth=0.9,
                    zorder=3,
                )
            ax.axvline(1.5, color="#C6C6C6", linewidth=0.65)
            ax.set_xlim(-0.55, 3.55)
            ax.set_ylim(*ylim)
            ax.set_ylabel(ylabel if col == 0 else "")
            ax.set_xticks(range(4), tick_labels if row == 2 else ["", "", "", ""])
            source.style_axis(ax, ygrid=True)
            panel_letter(ax, chr(97 + 2 * row + col))
            panel_legend(ax, legend_handles)
    fig.text(0.30, 0.982, "J: (120, 120) → (190, 50)", ha="center", va="top", fontsize=11)
    fig.text(0.745, 0.982, "J: (120, 120) → (50, 190)", ha="center", va="top", fontsize=11)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.86, bottom=0.135,
                        hspace=0.60, wspace=0.20)
    source.export_figure(fig, "Fig5")


def figure6() -> None:
    d = source.source_csv("figF04_early.csv")
    pairs = ["onset_fwd", "boundary_fwd", "sym_asym_fe_fwd", "within_fwd"]
    assert set(d.pair) == set(pairs)
    handles = [
        Line2D([], [], color=BLUE, linewidth=1.4, label="Flexor"),
        Line2D([], [], color=ORANGE, linewidth=1.4, linestyle=(0, (4, 2)), label="Extensor"),
        Line2D([], [], color=BLACK, linewidth=1.0, linestyle=":", label="Switch"),
        Patch(facecolor=PALE, edgecolor="none", label="0–400 ms"),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 135 * MM), sharex=True)
    for ax, pair, letter in zip(axs.flat, pairs, "abcd"):
        rec = d[d.pair == pair].sort_values("t_s")
        ax.axvspan(8.0, 8.4, color=PALE, zorder=0)
        ax.plot(rec.t_s, rec.F_flex, color=BLUE, linewidth=1.0, zorder=2)
        ax.plot(rec.t_s, rec.F_ext, color=ORANGE, linewidth=1.0,
                linestyle=(0, (4, 2)), zorder=2)
        ax.axvline(8.0, color=BLACK, linewidth=0.85, linestyle=":", zorder=3)
        ax.set_xlim(7.8, 10.5)
        ax.set_ylim(-0.15, max(rec.F_flex.max(), rec.F_ext.max()) * 1.13)
        ax.set_ylabel("Force (model units)")
        source.style_axis(ax)
        panel_letter(ax, letter)
        panel_legend(ax, handles)
    for ax in axs[-1]:
        ax.set_xlabel("Time (s)")
    fig.subplots_adjust(left=0.11, right=0.965, top=0.84, bottom=0.11,
                        hspace=0.56, wspace=0.25)
    source.export_figure(fig, "Fig6")


def figure7() -> None:
    d = source.source_csv("figF05_plot_data.csv")
    panels = ["boundary_fwd", "fixsig_fwd", "onset_fwd", "sym_asym_ef_fwd"]
    metrics = [("C", "Overlap C", (0.045, 0.39)),
               ("period_ms", "Period (ms)", (125, 310))]
    assert set(d.panel_id) == set(panels)
    fig, axs = plt.subplots(4, 2, figsize=(WIDTH, 225 * MM), sharex=True)
    for row, panel in enumerate(panels):
        for col, (metric, ylabel, ylim) in enumerate(metrics):
            ax = axs[row, col]
            part = d[(d.panel_id == panel) & (d.metric == metric)]
            switch = part[part.series_role == "switch"].sort_values("cycle_index")
            sham = part[part.series_role == "sham_end"].sort_values("cycle_index")
            stationary = part[part.series_role == "stationary"].sort_values("cycle_index")
            assert len(switch) == len(sham) == 12
            x = switch.cycle_index.to_numpy()
            ax.fill_between(x, switch.ci_lo.to_numpy(), switch.ci_hi.to_numpy(),
                            color=PALE, linewidth=0, zorder=1)
            ax.plot(x, switch["median"].to_numpy(), color=BLACK,
                    marker="o", markersize=3.0, linewidth=1.15, zorder=3)
            ax.plot(sham.cycle_index, sham["median"], color=BLUE,
                    linestyle=(0, (4, 2)), linewidth=1.15, zorder=2)
            if len(stationary):
                ax.plot(stationary.cycle_index, stationary["median"],
                        color=ORANGE, linestyle=":", linewidth=1.0, zorder=2)
            handles = [
                Line2D([], [], color=BLACK, marker="o", markersize=3.0,
                       linewidth=1.15, label="Switch"),
                Line2D([], [], color=BLUE, linestyle=(0, (4, 2)),
                       linewidth=1.15, label="Sham"),
                Patch(facecolor=PALE, edgecolor="none", label="95% CI"),
            ]
            if len(stationary):
                handles.append(Line2D([], [], color=ORANGE, linestyle=":",
                                      linewidth=1.0, label="Stationary"))
            ax.set_xlim(-0.2, 11.2)
            ax.set_ylim(*ylim)
            ax.set_ylabel(ylabel)
            ax.set_xticks([0, 3, 6, 9, 11])
            source.style_axis(ax)
            panel_letter(ax, chr(97 + 2 * row + col))
            panel_legend(ax, handles)
    for ax in axs[-1]:
        ax.set_xlabel("Cycle after first 400 ms")
    fig.subplots_adjust(left=0.115, right=0.985, top=0.93, bottom=0.075,
                        hspace=0.63, wspace=0.24)
    source.export_figure(fig, "Fig7")


if __name__ == "__main__":
    figure5()
    figure6()
    figure7()
