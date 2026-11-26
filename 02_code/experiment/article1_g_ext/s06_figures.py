"""Maps and traces. Survey vs confirm markers are distinct."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment.article1_g_ext.common import (
    EXT_COLOR,
    FLEX_COLOR,
    I_APPLY_MAX,
    I_APPLY_MIN,
    OKABE_ITO,
    append_log,
    apply_style,
    mm,
    panel,
    save_fig,
)
from experiment.article1_g_ext.s00_setup import current_run
from experiment.article1_muscle.model import static

SRC = "07_figure_source_data"


def src(run, name: str, df: pd.DataFrame) -> None:
    df.to_csv(run / SRC / f"{name}.csv", index=False)


def _scatter_map(ax, a, col, title, vmin=None, vmax=None, cmap="viridis"):
    x, y, z = a["i_flex"].to_numpy(), a["i_ext"].to_numpy(), a[col].to_numpy(float)
    conf = a["confirmed"].to_numpy(int) if "confirmed" in a.columns else np.zeros(len(a), dtype=int)
    sc = ax.scatter(x[conf == 0], y[conf == 0], c=z[conf == 0], s=28, marker="o", cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="0.3", linewidths=0.3, alpha=0.85)
    ax.scatter(x[conf == 1], y[conf == 1], c=z[conf == 1], s=70, marker="s", cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="k", linewidths=0.6)
    ax.set_xlabel(r"$I_{\mathrm{flex}}$, ед. модели")
    ax.set_ylabel(r"$I_{\mathrm{ext}}$, ед. модели")
    ax.set_title(title, loc="left")
    ax.set_aspect("equal", adjustable="box")
    cb = plt.colorbar(sc, ax=ax, fraction=0.046)
    return cb


def fig_maps_ie(run):
    p12 = run / "05_processed" / "map12.csv"
    pc = run / "05_processed" / "confirm_map.csv"
    if not p12.exists():
        return
    a = pd.read_csv(p12)
    if pc.exists():
        c = pd.read_csv(pc)
        a = pd.concat([a, c], ignore_index=True)
        a = a.sort_values("n_ok").drop_duplicates(["i_flex", "i_ext"], keep="last")
    fig, axes = plt.subplots(2, 3, figsize=mm(180, 120))
    specs = [
        ("p_active", "P(активны обе)", 0, 1),
        ("p_valid", "P(валидная фаза)", 0, 1),
        ("plv_median_valid", "медиана PLV", 0, 1),
        ("phase_error_median_valid", r"$|\Delta\phi-180^\circ|$", 0, 90),
        ("p_working", r"$\hat P$ рабочий", 0, 1),
        ("phase_deg_circmean_valid", "круговая фаза", -180, 180),
    ]
    for ax, (col, t, lo, hi), letter in zip(axes.ravel(), specs, "abcdef"):
        if col not in a.columns:
            ax.axis("off")
            continue
        _scatter_map(ax, a, col, t, lo, hi)
        panel(ax, letter)
    src(run, "figE01_maps_Iflex_Iext", a)
    save_fig(fig, run, "figE01_maps_Iflex_Iext")
    plt.close(fig)


def fig_maps_jd(run):
    p = run / "05_processed" / "map12.csv"
    if not p.exists():
        return
    a = pd.read_csv(p)
    pc = run / "05_processed" / "confirm_map.csv"
    if pc.exists():
        c = pd.read_csv(pc)
        a = pd.concat([a, c], ignore_index=True).sort_values("n_ok").drop_duplicates(["J", "dI"], keep="last")
    fig, axes = plt.subplots(1, 2, figsize=mm(170, 70))
    for ax, col, t, letter in zip(axes, ("p_working", "phase_error_median_valid"), (r"$\hat P$ рабочий", "ошибка фазы"), "ab"):
        conf = a["confirmed"].to_numpy(int) if "confirmed" in a.columns else np.zeros(len(a), int)
        ax.scatter(a.loc[conf == 0, "dI"], a.loc[conf == 0, "J"], c=a.loc[conf == 0, col], s=28, marker="o", cmap="viridis", vmin=0, vmax=1 if col.startswith("p") else 90)
        ax.scatter(a.loc[conf == 1, "dI"], a.loc[conf == 1, "J"], c=a.loc[conf == 1, col], s=70, marker="s", cmap="viridis", vmin=0, vmax=1 if col.startswith("p") else 90, edgecolors="k")
        ax.set_xlabel(r"$\Delta I=I_{\mathrm{flex}}-I_{\mathrm{ext}}$")
        ax.set_ylabel(r"$J=(I_{\mathrm{flex}}+I_{\mathrm{ext}})/2$")
        ax.set_title(t, loc="left")
        panel(ax, letter)
    src(run, "figE02_maps_J_dI", a)
    save_fig(fig, run, "figE02_maps_J_dI")
    plt.close(fig)


def fig_width(run):
    p = run / "06_statistics" / "confirmed_deltaI_intervals.csv"
    if not p.exists():
        return
    iv = pd.read_csv(p)
    nom = iv[iv["criterion"] == "nominal"] if "criterion" in iv.columns else iv
    fig, ax = plt.subplots(figsize=mm(120, 70))
    if len(nom):
        ax.errorbar(nom["J"], nom["width"], fmt="o-", color=OKABE_ITO["blue"], label="номинал, 60 seed")
        ax.scatter(nom["J"], nom["center"], marker="x", color=OKABE_ITO["vermillion"], label="центр полосы")
    ax.set_xlabel(r"$J$, ед. модели")
    ax.set_ylabel(r"ширина $\Delta I$")
    ax.legend()
    src(run, "figE03_band_width", nom if len(nom) else iv)
    save_fig(fig, run, "figE03_band_width")
    plt.close(fig)


def fig_traces(run):
    pc = run / "05_processed" / "confirm_map.csv"
    if not pc.exists():
        return
    c = pd.read_csv(pc).sort_values("J")
    pts = []
    nom = c[c["nominal"] == 1]
    out = c[c["nominal"] == 0]
    if len(nom):
        pts.append(("внутри, подтверждено", float(nom.iloc[len(nom) // 2]["i_flex"]), float(nom.iloc[len(nom) // 2]["i_ext"])))
    if len(out):
        pts.append(("вне / граница", float(out.iloc[0]["i_flex"]), float(out.iloc[0]["i_ext"])))
    if len(c) >= 2:
        pts.append(("ещё точка confirm", float(c.iloc[-1]["i_flex"]), float(c.iloc[-1]["i_ext"])))
    pts = pts[:3]
    if not pts:
        return
    fig, axes = plt.subplots(len(pts), 1, figsize=mm(170, 40 * len(pts) + 20), sharex=True)
    if len(pts) == 1:
        axes = [axes]
    rows = []
    for ax, (lab, i_f, i_e), letter in zip(axes, pts, "abc"):
        r = static(i_f, i_e, 81000, dt_ms=0.025, scheme="fixed", i_min=I_APPLY_MIN, i_max=I_APPLY_MAX)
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
    src(run, "figE04_force_traces", pd.concat(rows, ignore_index=True))
    save_fig(fig, run, "figE04_force_traces")
    plt.close(fig)


def main() -> None:
    run = current_run()
    apply_style()
    fig_maps_ie(run)
    fig_maps_jd(run)
    fig_width(run)
    fig_traces(run)
    append_log(run, "s06: figures written; circles=12-seed/archive, squares=confirm60")


if __name__ == "__main__":
    main()
