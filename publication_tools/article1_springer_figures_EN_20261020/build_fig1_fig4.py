"""Rebuild manuscript Figures 1 and 4 from archived force traces.

Figure 1 uses the 2026-10-16 verified map release. In each specified current
cell, the row nearest that cell's median coactivation index C is selected.
Figure 4 is a style-only redraw of the earlier five-cell figG03_traces.csv;
its source force and already-normalized series are not recomputed.

Run with the bundled scientific Python or any environment with numpy, pandas,
matplotlib, and Pillow. Override paths with command-line options if needed.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
RELEASE = "20261016_154317_b6e22e42d245"
DOWNLOADS = Path.home() / "Downloads" / "Telegram Desktop"
BLUE = "#0072B2"
ORANGE = "#D55E00"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "lines.linewidth": 1.10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def csv_from_zip(archive: zipfile.ZipFile, suffix: str) -> pd.DataFrame:
    matches = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {suffix!r}, found {len(matches)}")
    return pd.read_csv(io.BytesIO(archive.read(matches[0])))


def exact_member(archive: zipfile.ZipFile, relative: str) -> str:
    member = RELEASE + "/" + relative.replace("\\", "/")
    if member not in archive.namelist():
        raise FileNotFoundError(f"Trace absent from archive: {member}")
    return member


def choose_median_run(
    rows: pd.DataFrame, jf: int, je: int, stage: str
) -> tuple[pd.Series, float, int]:
    subset = rows.loc[
        rows["J_F"].eq(jf)
        & rows["J_E"].eq(je)
        & rows["stage"].eq(stage)
        & rows["dt_ms"].eq(0.0125)
    ].copy()
    subset = subset.loc[np.isfinite(subset["C"])].copy()
    if subset.empty:
        raise ValueError(f"No finite-C rows for ({jf},{je}), stage={stage}")
    median_c = float(subset["C"].median())
    subset["distance_to_median"] = (subset["C"] - median_c).abs()
    subset = subset.sort_values(["distance_to_median", "noise_seed"])
    return subset.iloc[0], median_c, len(subset)


def read_trace(archive: zipfile.ZipFile, relative: str) -> dict[str, np.ndarray]:
    member = exact_member(archive, relative)
    with np.load(io.BytesIO(archive.read(member)), allow_pickle=False) as data:
        result = {key: data[key].copy() for key in ("t_ms", "F_flex", "F_ext")}
    if not (
        result["t_ms"].shape
        == result["F_flex"].shape
        == result["F_ext"].shape
    ):
        raise ValueError(f"Inconsistent force arrays: {member}")
    if not np.all(np.diff(result["t_ms"]) > 0):
        raise ValueError(f"Nonmonotonic time: {member}")
    return result


def style_axes(ax: plt.Axes, y_ticks: list[float]) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(7, 8.5)
    ax.set_xticks([7, 7.5, 8, 8.5])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_yticks(y_ticks)
    ax.tick_params(direction="out", pad=2.5)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.35)
    ax.set_axisbelow(True)


def plot_pair(
    ax: plt.Axes,
    t: np.ndarray,
    flex: np.ndarray,
    ext: np.ndarray,
) -> None:
    ax.plot(t, flex, color=BLUE, linestyle="-", label="Flexor", zorder=3)
    ax.plot(t, ext, color=ORANGE, linestyle="--", dashes=(4, 2), label="Extensor", zorder=4)


def panel_legend(ax: plt.Axes) -> None:
    """Keep each panel independently readable when extracted from the figure."""
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.012),
        ncol=2,
        frameon=False,
        borderaxespad=0,
        columnspacing=1.0,
        handlelength=1.8,
        handletextpad=0.4,
        labelspacing=0.2,
    )


def save_four_formats(fig: plt.Figure, stem: Path) -> None:
    # 174 mm is a Springer-style double-column print width.
    fig.savefig(stem.with_suffix(".pdf"), format="pdf", bbox_inches=None)
    fig.savefig(stem.with_suffix(".eps"), format="eps", bbox_inches=None)
    raster = io.BytesIO()
    fig.savefig(raster, format="png", dpi=600, bbox_inches=None)
    raster.seek(0)
    with Image.open(raster) as bitmap:
        bitmap.convert("RGB").save(
            stem.with_suffix(".tif"),
            format="TIFF",
            dpi=(600, 600),
            compression="tiff_lzw",
        )
    fig.savefig(stem.with_suffix(".png"), format="png", dpi=600, bbox_inches=None)
    plt.close(fig)


def make_fig1(
    table_zip: Path, map_zip: Path, out: Path
) -> list[dict[str, object]]:
    cases = [
        ("a", 20, 20, "survey"),
        ("b", 36, 36, "diag"),
        ("c", 42, 42, "diag"),
    ]
    with zipfile.ZipFile(table_zip) as tables, zipfile.ZipFile(map_zip) as traces:
        runs = csv_from_zip(tables, "/05_processed/map_runs.csv")
        fig, axs = plt.subplots(3, 1, figsize=(174 / 25.4, 150 / 25.4), sharex=True)
        fig.subplots_adjust(left=0.15, right=0.985, bottom=0.09, top=0.945, hspace=0.53)
        metadata: list[dict[str, object]] = []
        for ax, (letter, jf, je, stage) in zip(axs, cases):
            run, median_c, n = choose_median_run(runs, jf, je, stage)
            relative = str(run["trace"])
            series = read_trace(traces, relative)
            t = series["t_ms"] / 1000.0
            keep = (t >= 7.0) & (t <= 8.5)
            if np.count_nonzero(keep) != 1501:
                raise ValueError(f"Unexpected trace window length: {relative}")
            plot_pair(ax, t[keep], series["F_flex"][keep], series["F_ext"][keep])
            style_axes(ax, [0, 2, 4])
            ax.set_ylim(0, 5.5)
            panel_legend(ax)
            ax.text(
                0.0,
                1.04,
                f"{letter}   J_F = {jf}, J_E = {je}",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=11,
            )
            metadata.append(
                {
                    "panel": letter,
                    "J_F": jf,
                    "J_E": je,
                    "stage": stage,
                    "seed": int(run["noise_seed"]),
                    "n_runs_with_finite_C": n,
                    "cell_median_C": median_c,
                    "selected_run_C": float(run["C"]),
                    "noise_mode": str(run["noise_mode"]),
                    "sigma_flex": float(run["noise_sigma_flex"]),
                    "sigma_ext": float(run["noise_sigma_ext"]),
                    "trace": relative,
                    "source_tables_zip": str(table_zip),
                    "source_trace_zip": str(map_zip),
                    "plotted_window_s": [7.0, 8.5],
                }
            )
        fig.supylabel("Muscle force (model units)", x=0.035, fontsize=11)
        axs[-1].set_xlabel("Time (s)", labelpad=5)
        save_four_formats(fig, out / "Fig1")
        return metadata


def make_fig4(legacy_csv: Path, out: Path) -> list[dict[str, object]]:
    original = pd.read_csv(legacy_csv)
    needed = {"i_flex", "i_ext", "seed", "t_s", "F_flex", "F_ext", "u", "v"}
    if set(original.columns) != needed:
        raise ValueError(f"Unexpected columns in {legacy_csv}: {list(original.columns)}")
    cases = [
        ("a", 20, 20),
        ("b", 120, 120),
        ("c", 50, 190),
        ("d", 190, 50),
        ("e", 200, 200),
    ]
    fig, axs = plt.subplots(5, 2, figsize=(174 / 25.4, 230 / 25.4), sharex=True)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.065, top=0.90, hspace=0.68, wspace=0.31)
    metadata: list[dict[str, object]] = []
    for row, (letter, jf, je) in enumerate(cases):
        subset = original.loc[original.i_flex.eq(jf) & original.i_ext.eq(je)]
        subset = subset.loc[subset.t_s.between(7.0, 8.5)].sort_values("t_s")
        if len(subset) != 1501 or subset.seed.nunique() != 1:
            raise ValueError(f"Unexpected trace length or seed count for ({jf},{je})")
        seed = int(subset.seed.iloc[0])
        left, right = axs[row]
        plot_pair(left, subset.t_s, subset.F_flex, subset.F_ext)
        plot_pair(right, subset.t_s, subset.u, subset.v)
        panel_legend(left)
        panel_legend(right)
        style_axes(left, [0, 2, 4, 6])
        style_axes(right, [0, 0.5, 1.0])
        left.set_ylim(0, 7.5)
        right.set_ylim(0, 1.05)
        left.text(
            0,
            1.23,
            f"{letter}   J_F = {jf}, J_E = {je}",
            transform=left.transAxes,
            ha="left",
            va="bottom",
            fontsize=10.5,
        )
        metadata.append(
            {
                "panel_row": letter,
                "J_F": jf,
                "J_E": je,
                "seed": seed,
                "n_plotted_samples": len(subset),
                "source_csv": str(legacy_csv),
                "plotted_window_s": [7.0, 8.5],
                "raw_columns": ["F_flex", "F_ext"],
                "normalized_columns": ["u", "v"],
            }
        )
    fig.text(0.28, 0.955, "Raw muscle forces", ha="center", va="center", fontsize=11)
    fig.text(0.77, 0.955, "Normalized forces", ha="center", va="center", fontsize=11)
    fig.text(0.022, 0.47, "Muscle force (model units)", rotation=90, ha="center", va="center", fontsize=11)
    fig.text(0.528, 0.47, "Normalized force (0–1)", rotation=90, ha="center", va="center", fontsize=11)
    axs[-1, 0].set_xlabel("Time (s)", labelpad=5)
    axs[-1, 1].set_xlabel("Time (s)", labelpad=5)
    save_four_formats(fig, out / "Fig4")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables",
        type=Path,
        default=DOWNLOADS / f"{RELEASE}_tables_code_figures.zip",
    )
    parser.add_argument(
        "--map-traces", type=Path, default=DOWNLOADS / f"{RELEASE}_traces_map.zip"
    )
    parser.add_argument(
        "--legacy-traces", type=Path, default=ROOT / "article1_20261012_data" / "figG03_traces.csv"
    )
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configure_style()
    report = {
        "figure_width_mm": 174,
        "Fig1": make_fig1(args.tables, args.map_traces, args.out),
        "Fig4": make_fig4(args.legacy_traces, args.out),
    }
    (args.out / "Fig1_Fig4_provenance.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
