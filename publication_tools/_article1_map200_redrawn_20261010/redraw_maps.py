"""Publication-style redraw of the measured-only article 1 current maps.

Reads the original figure-source tables from article1_map200_revision.zip.
No simulation, interpolation, smoothing, or metric recalculation is performed.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    limits: tuple[float, float]
    ticks: tuple[float, ...]
    cmap: str = "viridis"
    phase_dependent: bool = False


METRICS = (
    Metric("p_working", r"Доля рабочих реализаций, $\hat P$", (0.0, 1.0), (0.0, 0.5, 0.8, 1.0)),
    Metric("plv_median_valid", "PLV при определимой фазе", (0.0, 1.0), (0.0, 0.5, 0.7, 1.0), phase_dependent=True),
    Metric("phase_error_median_valid", "Ошибка антифазы, °", (0.0, 90.0), (0.0, 30.0, 60.0, 90.0), "magma", True),
    Metric("coact_median_active", "Коактивация", (0.0, 0.4), (0.0, 0.1, 0.25, 0.4), "magma"),
    Metric("freq_median_active", "Частота активных сил, Гц", (2.0, 7.0), (2.0, 3.0, 4.0, 5.0, 6.0, 7.0), "cividis"),
    Metric("p_valid", "Доля с определимой фазой", (0.0, 1.0), (0.0, 0.5, 1.0)),
)


def archive_member(archive: zipfile.ZipFile, suffix: str) -> bytes:
    names = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(names) != 1:
        raise ValueError(f"Expected one member ending with {suffix!r}, found {len(names)}")
    return archive.read(names[0])


def load_inputs(path: Path) -> tuple[pd.DataFrame, set[tuple[float, float]]]:
    with zipfile.ZipFile(path) as archive:
        table = pd.read_csv(io.BytesIO(archive_member(archive, "/07_figure_source_data/figC02_maps_0_200.csv")))
        convergence = json.loads(archive_member(archive, "/04_numerics/dt_convergence.json"))
    required = {"i_flex", "i_ext", "confirmed", "p_valid", *(m.key for m in METRICS)}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Figure source table is missing columns: {sorted(missing)}")
    if len(table) != 1380:
        raise ValueError(f"Unexpected pair count: {len(table)}; expected 1380")
    failed = {
        (round(float(row["i_flex"]), 6), round(float(row["i_ext"]), 6))
        for row in convergence["failed_points"]
    }
    return table, failed


def figure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "svg.fonttype": "none",
        "axes.linewidth": 0.65,
        "savefig.facecolor": "white",
    })


def masks(data: pd.DataFrame, metric: Metric, failed: set[tuple[float, float]]):
    x = data["i_flex"].to_numpy(dtype=float)
    y = data["i_ext"].to_numpy(dtype=float)
    value = data[metric.key].to_numpy(dtype=float)
    confirmed = data["confirmed"].to_numpy(dtype=int) == 1
    dt_fail = np.array([(round(float(a), 6), round(float(b), 6)) in failed for a, b in zip(x, y)], dtype=bool)
    undefined = ~np.isfinite(value)
    if metric.phase_dependent:
        undefined |= data["p_valid"].to_numpy(dtype=float) < 0.05
    undefined &= ~dt_fail
    finite = ~(undefined | dt_fail)
    return x, y, value, confirmed, dt_fail, undefined, finite


def scatter_metric(ax, data: pd.DataFrame, metric: Metric, failed: set[tuple[float, float]], extent: int):
    x, y, value, confirmed, dt_fail, undefined, finite = masks(data, metric, failed)
    norm = Normalize(*metric.limits, clip=False)
    dot_size = 10 if extent == 200 else 17
    square_size = 29 if extent == 200 else 42
    common = dict(cmap=metric.cmap, norm=norm, zorder=3)

    ordinary = finite & ~confirmed
    repeated = finite & confirmed
    ax.scatter(x[ordinary], y[ordinary], c=value[ordinary], marker="o", s=dot_size,
               linewidths=0, **common)
    ax.scatter(x[repeated], y[repeated], c=value[repeated], marker="s", s=square_size,
               edgecolors="#252A30", linewidths=0.52, **common)
    ax.scatter(x[undefined & ~confirmed], y[undefined & ~confirmed], c="#A8ADB3", marker="o",
               s=dot_size, linewidths=0, zorder=3)
    ax.scatter(x[undefined & confirmed], y[undefined & confirmed], c="#A8ADB3", marker="s",
               s=square_size, edgecolors="#252A30", linewidths=0.52, zorder=3)
    ax.scatter(x[dt_fail], y[dt_fail], c="#C14443", marker="X", s=61 if extent == 80 else 49,
               edgecolors="white", linewidths=0.45, zorder=5)

    ax.set_xlim(0, extent)
    ax.set_ylim(0, extent)
    ax.set_aspect("equal", adjustable="box")
    ticks = np.arange(0, extent + 1, 50 if extent == 200 else 20)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.grid(color="#DFE3E7", linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#4C5258")
    ax.spines["bottom"].set_color("#4C5258")
    ax.tick_params(length=2.5, width=0.6, pad=2)
    return ScalarMappable(norm=norm, cmap=metric.cmap)


def legend_items(include_undefined: bool):
    items = [
        Line2D([], [], linestyle="", marker="o", markersize=5, color="#458B8C", label="менее 60 реализаций"),
        Line2D([], [], linestyle="", marker="s", markersize=6, markerfacecolor="#458B8C",
               markeredgecolor="#252A30", label="не менее 60 реализаций"),
    ]
    if include_undefined:
        items.append(Line2D([], [], linestyle="", marker="o", markersize=5,
                            color="#A8ADB3", label="метрика не определена"))
    items.append(Line2D([], [], linestyle="", marker="X", markersize=6,
                        color="#C14443", label="несходимость по шагу dt"))
    return items


def source_note(fig, y: float) -> None:
    fig.text(0.5, y,
             "Только рассчитанные пары; белое — не измерено. × — три точки без сходимости по dt.",
             ha="center", va="top", fontsize=7.5, color="#555B62")
    fig.text(0.5, y - 0.022,
             "Прочие точки не обязательно проверены по dt. Источник: article1_map200_revision, 07.10.2026.",
             ha="center", va="top", fontsize=7.5, color="#555B62")


def focus_figure(data: pd.DataFrame, failed: set[tuple[float, float]], output: Path) -> None:
    metric = METRICS[0]
    fig = plt.figure(figsize=(8.25, 4.75))
    fig.suptitle("Рабочий мышечный режим в пространстве токов", x=0.075, y=0.975,
                 ha="left", fontsize=12, fontweight="medium")
    fig.text(0.075, 0.925, "Обзор 0–200 и увеличение 0–80; доля успешных реализаций", fontsize=9,
             ha="left", color="#555B62")
    grid = fig.add_gridspec(1, 2, left=0.105, right=0.88, top=0.845, bottom=0.255, wspace=0.30)
    for i, (extent, name) in enumerate(((200, "a  Полная область 0–200"), (80, "b  Увеличение 0–80"))):
        ax = fig.add_subplot(grid[0, i])
        subset = data if extent == 200 else data[(data["i_flex"] <= 80) & (data["i_ext"] <= 80)]
        scatter_metric(ax, subset, metric, failed, extent)
        ax.set_title(name, loc="left", pad=8)
        ax.set_xlabel(r"$I_{\mathrm{flex}}$, ед. модели", labelpad=4)
        ax.set_ylabel(r"$I_{\mathrm{ext}}$, ед. модели", labelpad=4)
    cax = fig.add_axes((0.915, 0.295, 0.018, 0.50))
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="viridis"), cax=cax,
                      ticks=metric.ticks)
    cb.ax.tick_params(labelsize=8, length=2.5, width=0.5)
    cb.set_label(r"$\hat P_{\mathrm{work}}$", fontsize=9)
    fig.legend(handles=legend_items(False), loc="lower center", bbox_to_anchor=(0.5, 0.135),
               ncol=3, frameon=False, fontsize=8.5, handletextpad=0.35, columnspacing=1.7)
    source_note(fig, 0.082)
    save(fig, output, "map200_working_main")


def six_panel_figure(data: pd.DataFrame, failed: set[tuple[float, float]], output: Path,
                     extent: int) -> None:
    if extent == 80:
        data = data[(data["i_flex"] <= 80) & (data["i_ext"] <= 80)].copy()
    fig = plt.figure(figsize=(8.25, 11.55))
    fig.suptitle(f"Характеристики мышечных сил при токах 0–{extent}", x=0.08, y=0.984,
                 ha="left", fontsize=12, fontweight="medium")
    fig.text(0.08, 0.957, "Точки — пары рассчитанных токов; цвет не распространяется на белые промежутки",
             ha="left", fontsize=8.8, color="#555B62")
    grid = fig.add_gridspec(3, 2, left=0.11, right=0.975, top=0.925, bottom=0.19,
                            wspace=0.22, hspace=0.38)
    for index, metric in enumerate(METRICS):
        cell = grid[index // 2, index % 2].subgridspec(2, 1, height_ratios=[1, 0.055], hspace=0.19)
        ax = fig.add_subplot(cell[0, 0])
        cax = fig.add_subplot(cell[1, 0])
        sm = scatter_metric(ax, data, metric, failed, extent)
        ax.set_title(f"{chr(97 + index)}  {metric.label}", loc="left", pad=8)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=metric.ticks)
        cb.ax.tick_params(labelsize=8, length=2.5, width=0.5, pad=2)
        cb.outline.set_linewidth(0.45)
    fig.supxlabel(r"$I_{\mathrm{flex}}$, ед. модели", x=0.52, y=0.153, fontsize=9)
    fig.supylabel(r"$I_{\mathrm{ext}}$, ед. модели", x=0.025, y=0.53, fontsize=9)
    fig.legend(handles=legend_items(True), loc="lower center", bbox_to_anchor=(0.5, 0.09),
               ncol=4, frameon=False, fontsize=7.7, handletextpad=0.3, columnspacing=0.9)
    source_note(fig, 0.051)
    save(fig, output, f"map{extent}_all_metrics_clean")


def save(fig, directory: Path, stem: str) -> None:
    for suffix in ("png", "svg"):
        fig.savefig(directory / f"{stem}.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    figure_style()
    data, failed = load_inputs(args.archive)
    focus_figure(data, failed, args.output)
    six_panel_figure(data, failed, args.output, 200)
    six_panel_figure(data, failed, args.output, 80)
    print(f"Wrote publication figures to {args.output}")


if __name__ == "__main__":
    main()
