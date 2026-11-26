"""Measured-only maps 0–200 and 0–80; coverage; force traces."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment.article1_map200.common import (
    DT_MS,
    FLEX_COLOR,
    EXT_COLOR,
    I_APPLY_MAX,
    I_APPLY_MIN,
    OKABE_ITO,
    append_log,
    apply_style,
    mm,
    panel,
    save_fig,
)
from experiment.article1_map200.s00_setup import current_run
from experiment.article1_muscle.model import static

SRC = "07_figure_source_data"


def src(run, name, df):
    df.to_csv(run / SRC / f"{name}.csv", index=False)


def _prep(run):
    p = run / "05_processed" / "map_all.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def _scatter(ax, a, col, title, vmin, vmax, cmap="viridis"):
    ax.set_facecolor("white")
    x, y = a["i_flex"].to_numpy(), a["i_ext"].to_numpy()
    z = a[col].to_numpy(float) if col in a.columns else np.full(len(a), np.nan)
    conf = a["confirmed"].to_numpy(int) if "confirmed" in a.columns else np.zeros(len(a), int)
    num = a["n_numeric_fail"].to_numpy(int) if "n_numeric_fail" in a.columns else np.zeros(len(a), int)
    pval = a["p_valid"].to_numpy(float) if "p_valid" in a.columns else np.ones(len(a))
    m_fail = num > 0
    m_ph = (~m_fail) & np.isfinite(pval) & (pval < 0.05) & (col in ("plv_median_valid", "phase_error_median_valid", "phase_deg_circmean_valid"))
    m_ok = (~m_fail) & (~m_ph)
    ax.scatter(x[m_ok & (conf == 0)], y[m_ok & (conf == 0)], c=z[m_ok & (conf == 0)], s=18, marker="o",
               cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="0.35", linewidths=0.2)
    sc = ax.scatter(x[m_ok & (conf == 1)], y[m_ok & (conf == 1)], c=z[m_ok & (conf == 1)], s=42, marker="s",
                    cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="k", linewidths=0.4)
    ax.scatter(x[m_ph], y[m_ph], c="0.7", s=16, marker="o", edgecolors="0.5", linewidths=0.2, label="фаза NaN")
    ax.scatter(x[m_fail], y[m_fail], c="k", s=22, marker="x", linewidths=0.8, label="numeric_fail")
    ax.set_xlabel(r"$I_{\mathrm{flex}}$, ед. модели")
    ax.set_ylabel(r"$I_{\mathrm{ext}}$, ед. модели")
    ax.set_title(title, loc="left")
    ax.set_aspect("equal", adjustable="box")
    if sc is not None:
        plt.colorbar(sc, ax=ax, fraction=0.046)
    return sc


def _maps(run, a, extent, stem):
    fig, axes = plt.subplots(2, 3, figsize=mm(180, 125))
    specs = [
        ("p_working", r"$\hat P$ рабочий", 0, 1),
        ("plv_median_valid", "медиана PLV", 0, 1),
        ("freq_median_active", "частота, Гц", 0, 15),
        ("phase_error_median_valid", r"$|\Delta\phi-180^\circ|$", 0, 90),
        ("coact_median_active", "коактивация", 0, 0.5),
        ("p_valid", "P(валидная фаза)", 0, 1),
    ]
    for ax, (col, t, lo, hi), letter in zip(axes.ravel(), specs, "abcdef"):
        _scatter(ax, a, col, t, lo, hi)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[0], extent[1])
        panel(ax, letter)
    src(run, stem, a)
    save_fig(fig, run, stem)
    plt.close(fig)


def fig_coverage(run, a):
    fig, ax = plt.subplots(figsize=mm(90, 90))
    ax.set_facecolor("white")
    ax.scatter(a["i_flex"], a["i_ext"], s=8, c="0.2", marker="o")
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 200)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$I_{\mathrm{flex}}$, ед. модели")
    ax.set_ylabel(r"$I_{\mathrm{ext}}$, ед. модели")
    ax.set_title("покрытие (только рассчитанные пары)", loc="left")
    panel(ax, "a")
    src(run, "figC01_coverage", a[["i_flex", "i_ext", "n_ok", "confirmed"]])
    save_fig(fig, run, "figC01_coverage")
    plt.close(fig)


def fig_traces(run, a):
    pts = []
    nom = a[a["nominal"] == 1] if "nominal" in a.columns else a
    if len(nom):
        pts.append(("внутри", float(nom.iloc[len(nom) // 2]["i_flex"]), float(nom.iloc[len(nom) // 2]["i_ext"])))
    hi = a[(a["i_flex"] >= 80) | (a["i_ext"] >= 80)]
    if len(hi):
        r = hi.sort_values("J").iloc[len(hi) // 2]
        pts.append(("высокий ток", float(r["i_flex"]), float(r["i_ext"])))
    out = a[a["nominal"] == 0] if "nominal" in a.columns else pd.DataFrame()
    if len(out):
        pts.append(("вне / граница", float(out.iloc[0]["i_flex"]), float(out.iloc[0]["i_ext"])))
    pts = pts[:3]
    if not pts:
        return
    fig, axes = plt.subplots(len(pts), 1, figsize=mm(170, 42 * len(pts) + 16), sharex=True)
    if len(pts) == 1:
        axes = [axes]
    rows = []
    for ax, (lab, i_f, i_e), letter in zip(axes, pts, "abc"):
        r = static(i_f, i_e, 88000, dt_ms=DT_MS, scheme="fixed", i_min=I_APPLY_MIN, i_max=I_APPLY_MAX)
        m = (r["t_ms"] >= 7000) & (r["t_ms"] <= 10000)
        t = r["t_ms"][m] / 1000.0
        ax.plot(t, r["F_flex"][m], color=FLEX_COLOR, label=r"$F_{\mathrm{flex}}$")
        ax.plot(t, r["F_ext"][m], color=EXT_COLOR, label=r"$F_{\mathrm{ext}}$")
        ax.set_ylabel("сила")
        ax.set_title(fr"{lab}: ({i_f:g}, {i_e:g})", loc="left")
        panel(ax, letter)
        rows.append(pd.DataFrame({"point": lab, "i_flex": i_f, "i_ext": i_e, "t_s": t, "F_flex": r["F_flex"][m], "F_ext": r["F_ext"][m]}))
    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("время, с")
    src(run, "figC04_force_traces", pd.concat(rows, ignore_index=True))
    save_fig(fig, run, "figC04_force_traces")
    plt.close(fig)


def main() -> None:
    run = current_run()
    apply_style()
    a = _prep(run)
    if a.empty:
        append_log(run, "s05: no map_all.csv")
        return
    _maps(run, a, (0, 200), "figC02_maps_0_200")
    a80 = a[(a["i_flex"] <= 80.5) & (a["i_ext"] <= 80.5)]
    _maps(run, a80, (0, 80), "figC03_maps_0_80")
    fig_coverage(run, a)
    fig_traces(run, a)
    append_log(run, "s05: figures 0-200 / 0-80 / coverage / traces")


if __name__ == "__main__":
    main()
