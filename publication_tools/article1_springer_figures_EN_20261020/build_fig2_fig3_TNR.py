"""Publication-size revisions of Article 1 figures 2 and 3.

This only changes typography and legend/layout geometry. The release CSVs,
measured-point selection, classification, confidence intervals and diagonal
connector rules are unchanged from ``article1_springer_figures_main.py``.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import article1_springer_figures_main as original  # noqa: E402


MM = 1 / 25.4
WIDTH = 174 * MM
BLACK = original.BLACK
BLUE = original.BLUE
ORANGE = original.ORANGE

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "font.size": 10.5,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "lines.linewidth": 1.25,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(
        -0.095, 1.035, letter, transform=ax.transAxes,
        fontfamily="Times New Roman", fontsize=12, fontweight="bold",
        va="bottom", ha="left", clip_on=False,
    )


def make_map() -> None:
    d = original.source_csv("figF01_map.csv")
    assert len(d) == 232 and int(d.n_runs.sum()) == 7520
    categories = [
        ("inactive", "Inactive", "s", "#555555"),
        ("unilateral", "Unilateral", "D", "#88419D"),
        ("irregular", "Irregular", "X", "#6B6B6B"),
        ("high_overlap", "High overlap", "o", "#A36E00"),
        ("antiphase_peaks", "Near-antiphase peaks", "^", BLUE),
        ("shifted_peaks", "Shifted peaks", "v", ORANGE),
    ]
    fig = plt.figure(figsize=(WIDTH, 190 * MM))
    axes = [
        fig.add_axes([0.115, 0.565, 0.430, 0.385]),
        fig.add_axes([0.115, 0.080, 0.430, 0.385]),
    ]
    for ax, letter, limits in zip(axes, "ab", ((-4, 204, -4, 204), (-2, 52, -2, 52))):
        for key, _name, marker, color in categories:
            rows = d[d.mode_type == key]
            for mixed in (False, True):
                part = rows[rows.mixed.astype(bool) == mixed]
                if part.empty:
                    continue
                ax.scatter(
                    part.i_flex, part.i_ext,
                    s=24 + 27 * part.p_mode,
                    marker=marker,
                    facecolors="white" if mixed else color,
                    edgecolors=color if mixed else BLACK,
                    linewidths=0.95 if mixed else 0.4,
                    zorder=3,
                )
        ax.set(xlim=limits[:2], ylim=limits[2:])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Flexor current (model units)")
        ax.set_ylabel("Extensor current (model units)")
        ticks = np.arange(0, 201, 40) if letter == "a" else np.arange(0, 51, 10)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        original.style_axis(ax)
        ax.tick_params(length=3.0, pad=3.0)
        panel_letter(ax, letter)
        handles = [
            Line2D(
                [], [], linestyle="none", marker=marker, markersize=6.5,
                markerfacecolor=color, markeredgecolor=BLACK,
                markeredgewidth=0.5, label=name,
            )
            for _key, name, marker, color in categories
        ]
        handles.append(
            Line2D(
                [], [], linestyle="none", marker="o", markersize=6.5,
                markerfacecolor="white", markeredgecolor=BLACK,
                markeredgewidth=0.8, label="Open: modal share < 0.70",
            )
        )
        ax.legend(
            handles=handles, loc="upper left", bbox_to_anchor=(1.075, 1.0),
            ncol=1, frameon=False, borderaxespad=0, handletextpad=0.55,
            labelspacing=0.75, fontsize=9.5,
        )
    original.export_figure(fig, "Fig2")


def make_diagonal() -> None:
    d = original.source_csv("figF02_diag.csv")
    metrics = [
        ("freq", "Frequency (Hz)", (4.7, 7.0)),
        ("C", "Overlap index C", (0.17, 0.275)),
        ("peak_err", "Peak antiphase error (deg)", (0, 21)),
    ]
    fig = plt.figure(figsize=(WIDTH, 180 * MM))
    axes = [
        fig.add_axes([0.175, 0.715, 0.790, 0.200]),
        fig.add_axes([0.175, 0.405, 0.790, 0.200]),
        fig.add_axes([0.175, 0.095, 0.790, 0.200]),
    ]
    legend_handles = [
        Line2D([], [], marker="o", linestyle="-", color=BLACK, markersize=5.0,
               label="Step check passed"),
        Line2D([], [], marker="s", linestyle="none", markerfacecolor="white",
               markeredgecolor=ORANGE, color=ORANGE, markersize=5.0,
               label="Class-share check not passed"),
    ]
    for ax, (metric, ylabel, ylim), letter in zip(axes, metrics, "abc"):
        r = d[d.metric == metric].sort_values("i_flex")
        assert len(r) == 13
        ax.axvspan(37.5, 41.5, color="#F0F0F0", zorder=0)
        for _segment, group in r[r.dt_confirmed.eq(1)].groupby("line_segment_id"):
            ordered = group.sort_values("i_flex")
            if len(ordered) > 1:
                ax.plot(
                    ordered.i_flex, ordered["median"], color=BLACK,
                    linewidth=1.35, zorder=2,
                )
        for confirmed, marker, face, edge in (
            (True, "o", BLACK, BLACK),
            (False, "s", "white", ORANGE),
        ):
            p = r[r.dt_confirmed.eq(int(confirmed))]
            if p.empty:
                continue
            y = p["median"].to_numpy()
            err = np.vstack([y - p.ci_lo.to_numpy(), p.ci_hi.to_numpy() - y])
            ax.errorbar(
                p.i_flex, y, yerr=err, fmt=marker, markersize=5.0,
                markerfacecolor=face, markeredgecolor=edge,
                markeredgewidth=0.9, ecolor=edge, capsize=2.4,
                elinewidth=0.85, linestyle="none", zorder=3,
            )
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_xlim(33.5, 46.5)
        ax.set_xticks(np.arange(34, 47, 2))
        original.style_axis(ax, ygrid=True)
        ax.tick_params(length=3.0, pad=3.0)
        panel_letter(ax, letter)
        ax.legend(
            handles=legend_handles, loc="lower right",
            bbox_to_anchor=(1.0, 1.065), ncol=2, frameon=False,
            borderaxespad=0, handletextpad=0.5, columnspacing=1.7,
            fontsize=9.5,
        )
    axes[-1].set_xlabel("Equal flexor and extensor currents (model units)")
    original.export_figure(fig, "Fig3")


if __name__ == "__main__":
    make_map()
    make_diagonal()
