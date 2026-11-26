"""Maps of measured points; J=120 vs D; traces. Empty = unmeasured."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment.article1_g_close.common import (
    EXT_COLOR,
    FLEX_COLOR,
    I_APPLY_MAX,
    I_APPLY_MIN,
    MAP200_RUN,
    append_log,
    apply_style,
    mm,
    panel,
    save_fig,
)
from experiment.article1_g_close.s00_setup import current_run
from experiment.article1_muscle.model import static

SRC = "07_figure_source_data"


def src(run, name, df):
    df.to_csv(run / SRC / f"{name}.csv", index=False)


def fig_maps(run, conf, explor):
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 2, figsize=mm(170, 168))
    specs = [
        ("p_working", r"$\hat p_{\mathrm{work}}$", 0, 1),
        ("plv_median_valid", "медиана PLV (валидные)", 0, 1),
        ("phase_error_median_valid", r"$|\mu-180^\circ|$", 0, 90),
        ("C_median", r"перекрытие $C$", 0, 0.6),
    ]
    n_conf = int(conf["n_runs"].median()) if "n_runs" in conf.columns and len(conf) else 60
    for ax, (col, title, lo, hi), letter in zip(axes.ravel(), specs, "abcd"):
        ax.set_facecolor("white")
        ax.set_xlim(0, 200)
        ax.set_ylim(0, 200)
        ax.set_aspect("equal")
        if len(explor) and col in explor.columns:
            ax.scatter(explor["i_flex"], explor["i_ext"], c=explor[col], s=10, marker="o",
                       cmap="viridis", vmin=lo, vmax=hi, alpha=0.35, edgecolors="none")
        sc = ax.scatter(conf["i_flex"], conf["i_ext"], c=conf[col] if col in conf.columns else "k",
                        s=36, marker="s", cmap="viridis", vmin=lo, vmax=hi, edgecolors="k", linewidths=0.4)
        plt.colorbar(sc, ax=ax, fraction=0.046)
        ax.set_xlabel(r"$I_f$")
        ax.set_ylabel(r"$I_e$")
        ax.set_title(title, loc="left")
        panel(ax, letter)
    handles = [
        Line2D([0], [0], marker="s", color="k", ls="none", ms=6, label=f"confirm n={n_conf}"),
        Line2D([0], [0], marker="o", color="0.5", ls="none", ms=4, alpha=0.5, label="map200 разведка (n смешанное)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    src(run, "figG01_maps", conf)
    save_fig(fig, run, "figG01_maps")
    plt.close(fig)


def fig_j120(run, agg):
    g = agg[np.isclose(agg["J"], 120)].sort_values("D")
    fig, axes = plt.subplots(5, 1, figsize=mm(120, 180), sharex=True)
    d = g["D"].to_numpy()
    axes[0].errorbar(d, g["p_working"],
                     yerr=[g["p_working"] - g["p_w_ci_low"], g["p_w_ci_high"] - g["p_working"]],
                     fmt="k.-", ms=4, capsize=2)
    axes[0].axhline(0.8, color="0.6", ls="--", lw=0.6)
    axes[0].set_ylabel(r"$\hat p_{\mathrm{work}}$")
    axes[1].plot(d, g["plv_median_valid"], "k.-", ms=4)
    axes[1].set_ylabel("PLV")
    axes[2].plot(d, g["phase_error_median_valid"], "k.-", ms=4)
    axes[2].axhline(30, color="0.6", ls="--", lw=0.6)
    axes[2].set_ylabel(r"$|\mu-180^\circ|$")
    axes[3].plot(d, g["C_median"], "k.-", ms=4)
    axes[3].axhline(0.25, color="0.6", ls="--", lw=0.6)
    axes[3].set_ylabel(r"$C$")
    axes[4].plot(d, g["pulse_width_mean_ms_median"], "k.-", ms=4)
    axes[4].set_ylabel("ширина имп., мс")
    axes[4].set_xlabel(r"$D=(I_f-I_e)/2$")
    marks = {0.0: "(120,120)", -70.0: "(50,190)", 70.0: "(190,50)"}
    for ax in axes:
        for dv, lab in marks.items():
            ax.axvline(dv, color=FLEX_COLOR if dv < 0 else (EXT_COLOR if dv > 0 else "0.4"), lw=0.6, alpha=0.7)
        panel(ax, "abcde"[list(axes).index(ax)])
    src(run, "figG02_J120", g)
    save_fig(fig, run, "figG02_J120")
    plt.close(fig)


def fig_traces(run, dt: float):
    reps = json.loads((run / "06_statistics" / "representative_seeds.json").read_text(encoding="utf-8"))["points"]
    fig, axes = plt.subplots(len(reps), 2, figsize=mm(170, 28 * len(reps) + 12), sharex=True)
    rows = []
    for i, r in enumerate(reps):
        rec = static(r["i_flex"], r["i_ext"], int(r["noise_seed"]), dt_ms=dt, scheme="fixed",
                     i_min=I_APPLY_MIN, i_max=I_APPLY_MAX)
        m = (rec["t_ms"] >= 7000) & (rec["t_ms"] <= 10000)
        t = rec["t_ms"][m] / 1000.0
        ff, fe = rec["F_flex"][m], rec["F_ext"][m]
        axes[i, 0].plot(t, ff, color=FLEX_COLOR, lw=0.8)
        axes[i, 0].plot(t, fe, color=EXT_COLOR, lw=0.8)
        lo_f, hi_f = np.percentile(ff, [5, 95])
        lo_e, hi_e = np.percentile(fe, [5, 95])
        uf = np.clip((ff - lo_f) / max(hi_f - lo_f, 1e-12), 0, 1)
        ue = np.clip((fe - lo_e) / max(hi_e - lo_e, 1e-12), 0, 1)
        axes[i, 1].plot(t, uf, color=FLEX_COLOR, lw=0.8)
        axes[i, 1].plot(t, ue, color=EXT_COLOR, lw=0.8)
        axes[i, 0].set_ylabel("сила")
        axes[i, 1].set_ylabel("норм.")
        axes[i, 0].set_title(fr"({r['i_flex']:g},{r['i_ext']:g}) seed {r['noise_seed']}", loc="left")
        rows.append(pd.DataFrame({"i_flex": r["i_flex"], "i_ext": r["i_ext"], "seed": r["noise_seed"],
                                  "t_s": t, "F_flex": ff, "F_ext": fe, "u": uf, "v": ue}))
    axes[-1, 0].set_xlabel("время, с")
    axes[-1, 1].set_xlabel("время, с")
    src(run, "figG03_traces", pd.concat(rows, ignore_index=True))
    save_fig(fig, run, "figG03_traces")
    plt.close(fig)


def fig_extra_slices(run, agg):
    fig, axes = plt.subplots(1, 2, figsize=mm(170, 70), sharey=True)
    for ax, j, letter in zip(axes, (100.0, 130.0), "ab"):
        g = agg[np.isclose(agg["J"], j)].sort_values("D")
        if g.empty:
            ax.axis("off")
            continue
        ax.errorbar(g["D"], g["p_working"],
                    yerr=[g["p_working"] - g["p_w_ci_low"], g["p_w_ci_high"] - g["p_working"]],
                    fmt="k.-", ms=4, capsize=2)
        ax.axhline(0.8, color="0.6", ls="--", lw=0.6)
        ax.set_xlabel(r"$D$")
        ax.set_title(fr"$J={j:g}$", loc="left")
        panel(ax, letter)
    axes[0].set_ylabel(r"$\hat p_{\mathrm{work}}$")
    src(run, "figG04_J100_130", agg[agg["J"].isin([100.0, 130.0])])
    save_fig(fig, run, "figG04_J100_130", supplement=True)
    plt.close(fig)


def fig_dt(run):
    p = run / "04_numerics" / "dt_convergence.csv"
    if not p.exists():
        return
    g = pd.read_csv(p)
    pts = g.drop_duplicates(["i_flex", "i_ext"]).reset_index(drop=True)
    x = np.arange(len(pts))
    fig, ax = plt.subplots(figsize=mm(120, 70))
    for i, ((ref, dt), sub) in enumerate(g.groupby(["dt_ref", "dt"])):
        y = []
        for a, b in zip(pts["i_flex"], pts["i_ext"]):
            r = sub[np.isclose(sub["i_flex"], a) & np.isclose(sub["i_ext"], b)]
            y.append(float(r["dP"].iloc[0]) if len(r) else np.nan)
        ax.scatter(x + 0.08 * (i - 0.5), y, s=28, label=f"{dt:g} vs {ref:g}")
    ax.axhline(0.10, color="0.6", ls="--", lw=0.6)
    ax.axhline(-0.10, color="0.6", ls="--", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"({a:g},{b:g})" for a, b in zip(pts["i_flex"], pts["i_ext"])], rotation=30, ha="right")
    ax.set_ylabel(r"$\Delta P$")
    ax.legend(frameon=False, fontsize=7)
    panel(ax, "a")
    src(run, "figG05_dt", g)
    save_fig(fig, run, "figG05_dt", supplement=True)
    plt.close(fig)


def fig_phase_synth(run):
    p = run / "03_tests" / "phase_synth.csv"
    if not p.exists():
        return
    g = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=mm(120, 55))
    x = np.arange(len(g))
    ax.bar(x, g["plv"].fillna(0), color="0.4")
    ax.set_xticks(x)
    ax.set_xticklabels(g["test"], rotation=20, ha="right")
    ax.set_ylabel("PLV")
    ax.set_ylim(0, 1.05)
    panel(ax, "a")
    src(run, "figG06_phase_synth", g)
    save_fig(fig, run, "figG06_phase_synth", supplement=True)
    plt.close(fig)


def fig_pulse_thr(run):
    p = run / "06_statistics" / "pulse_threshold_sensitivity.csv"
    if not p.exists():
        return
    g = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=mm(120, 55))
    x = np.arange(len(g))
    w = 0.25
    ax.bar(x - w, g["width_thr20"], w, label="thr 0.20")
    ax.bar(x, g["width_thr25"], w, label="thr 0.25")
    ax.bar(x + w, g["width_thr30"], w, label="thr 0.30")
    ax.set_xticks(x)
    ax.set_xticklabels([f"({a:g},{b:g})" for a, b in zip(g["i_flex"], g["i_ext"])])
    ax.set_ylabel("ширина, мс")
    ax.legend(frameon=False, fontsize=7)
    panel(ax, "a")
    src(run, "figG07_pulse_thr", g)
    save_fig(fig, run, "figG07_pulse_thr", supplement=True)
    plt.close(fig)


def fig_waveform(run):
    p = run / "06_statistics" / "waveform_compare.csv"
    if not p.exists():
        return
    g = pd.read_csv(p)
    labs = [f"({a:g},{b:g})" for a, b in zip(g["i_flex"], g["i_ext"])]
    x = np.arange(len(g))
    fig, axes = plt.subplots(2, 2, figsize=mm(170, 110))
    axes[0, 0].bar(x - 0.2, g["pulse_width_flex_ms"], 0.4, label="flex", color=FLEX_COLOR)
    axes[0, 0].bar(x + 0.2, g["pulse_width_ext_ms"], 0.4, label="ext", color=EXT_COLOR)
    axes[0, 0].set_ylabel("ширина, мс")
    axes[0, 1].bar(x, g["C"], color="0.3")
    axes[0, 1].axhline(0.25, color="0.6", ls="--", lw=0.6)
    axes[0, 1].set_ylabel(r"$C$")
    axes[1, 0].bar(x - 0.2, g["duty_flex"], 0.4, color=FLEX_COLOR)
    axes[1, 0].bar(x + 0.2, g["duty_ext"], 0.4, color=EXT_COLOR)
    axes[1, 0].set_ylabel("duty")
    axes[1, 1].bar(x, g["half_period_ms"], color="0.3")
    axes[1, 1].axhline(60, color="0.6", ls="--", lw=0.6)
    axes[1, 1].set_ylabel("полупериод, мс")
    for ax, letter in zip(axes.ravel(), "abcd"):
        ax.set_xticks(x)
        ax.set_xticklabels(labs, rotation=15, ha="right")
        panel(ax, letter)
    axes[0, 0].legend(frameon=False, fontsize=7)
    src(run, "figG08_waveform", g)
    save_fig(fig, run, "figG08_waveform", supplement=True)
    plt.close(fig)


def write_captions(run):
    text = """# Подписи к рисункам (статья 1, тема G)

## Основные

**Рис. G01.** Карты измеренных точек на диапазоне токов 0–200. Квадраты — подтверждающая сетка, n=60 независимых seed на точку. Кружки — старые разведочные точки map200 (n смешанное, 5–60); они не входят в подтверждающую выборку. Неизмеренные клетки оставлены пустыми, интерполяции нет. (a) доля рабочих запусков; (b) медиана PLV только по запускам с определимой фазой; (c) медиана ошибки среднего сдвига относительно 180°; (d) медиана перекрытия C.

**Рис. G02.** Срез J=120 как функция D=(I_f−I_e)/2. (a) p̂_work с 95%-ми интервалами Уилсона и номинал 0,80; (b) медиана PLV; (c) фазовая ошибка; (d) перекрытие C; (e) средняя ширина мышечного импульса. Вертикали отмечают (50,190), (120,120) и (190,50). n=60 на каждую точку.

**Рис. G03.** Исходные и нормированные (5–95) силы F_f(t), F_e(t) для показательных запусков точек (20,20), (120,120), (50,190), (190,50), (200,200). Правило выбора seed зафиксировано до просмотра графиков: ближайшая к медиане коактивации точки, при равенстве — меньший seed. Окно 7–10 с.

## Дополнительные

**Рис. G04.** Дополнительные срезы J=100 и J=130, p̂_work с интервалами Уилсона. Вывод только об измеренных точках, не о площади областей.

**Рис. G05.** Сходимость шага: разность доли рабочих запусков ΔP между dt. Горизонтали — практический порог |ΔP|<0,10. Обязательные точки (50,190), (190,50), (120,120), (200,200) проходят 0,025 vs 0,0125.

**Рис. G06.** Синтетические проверки фазового алгоритма (противофаза, синфаза, некоррелированные, неактивные, широкие противофазные импульсы). Для неактивного сигнала PLV не определён (на рисунке столбец 0 — только отображение, в таблице NaN).

**Рис. G07.** Чувствительность ширины импульса к порогу 0,20 / 0,25 / 0,30 на нормированных силах. Порядок точек сохраняется.

**Рис. G08.** Сопоставление формы в (120,120), (50,190), (190,50), (200,200): ширина импульса каждой мышцы, C, duty cycle, полупериод. Пунктир 60 мс — сумма постоянных линеаризованной мышцы.
"""
    (run / "08_figures_main" / "captions.md").write_text(text, encoding="utf-8")
    (run / "10_manuscript" / "figure_captions.md").write_text(text, encoding="utf-8")


def main() -> None:
    run = current_run()
    apply_style()
    conf = pd.read_csv(run / "05_processed" / "confirm_points.csv")
    explor = pd.DataFrame()
    mp = MAP200_RUN / "05_processed" / "map_all.csv"
    if mp.exists():
        explor = pd.read_csv(mp)
        explor["C_median"] = explor["coact_median_active"] if "coact_median_active" in explor.columns else np.nan
    fig_maps(run, conf, explor)
    fig_j120(run, conf)
    ch = json.loads((run / "06_statistics" / "dt_choice.json").read_text(encoding="utf-8"))
    fig_traces(run, float(ch["chosen_dt_ms"]))
    fig_extra_slices(run, conf)
    fig_dt(run)
    fig_phase_synth(run)
    fig_pulse_thr(run)
    fig_waveform(run)
    write_captions(run)
    append_log(run, "s05: figures G01-G08 + captions")


if __name__ == "__main__":
    main()
