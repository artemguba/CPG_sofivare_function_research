"""TZ §9: ten main figures (muscle output only); every panel has its own source CSV."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from experiment.article1_muscle.common import (
    EXT_COLOR,
    FLEX_COLOR,
    OKABE_ITO,
    append_log,
    apply_style,
    mm,
    panel,
    production_dt,
    read_json,
    save_fig,
)
from experiment.article1_muscle.metrics import segment_windows
from experiment.article1_muscle.model import Segment, simulate, static, step_schedule
from experiment.article1_muscle.s00_setup import current_run
from experiment.article1_muscle.selection import derive
from experiment.article1_muscle.survival import km_curve

SRC = "07_figure_source_data"


def src(run, name: str, df: pd.DataFrame) -> None:
    df.to_csv(run / SRC / f"{name}.csv", index=False)


def fig1(run, dt):
    fig, ax = plt.subplots(figsize=mm(170, 85))
    ax.set_xlim(0, 170)
    ax.set_ylim(-16, 70)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F2F2F2"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=1.2", fc=fc, ec="black", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7)

    def arrow(a, b, c="black"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=c, lw=0.9))

    box(3, 46, 26, 14, "$I_{flex}$, $I_{ext}$\n0–20 пА\n(+5% шум)")
    box(40, 40, 36, 26, "Полуцентровая сеть\n(12 нейронов Ижикевича,\nRybak 2002)\n— источник, не результат", fc="#FFFFFF")
    box(88, 52, 26, 11, "MN$_{Flex}$ → мышца\n$C_n$, $x$, $F_{flex}$", fc="#DCEBF7")
    box(88, 36, 26, 11, "MN$_{Ext}$ → мышца\n$C_n$, $x$, $F_{ext}$", fc="#FBE3D6")
    box(128, 42, 36, 16, "Анализ только\n$F_{flex}(t)$, $F_{ext}(t)$:\nамплитуда, f, PLV, фаза,\nduty, коактивация")
    box(90, 8, 24, 14, "Маятник 1 DOF,\nафференты Ia/II/Ib")
    arrow((32, 53), (38, 53))
    arrow((78, 57), (86, 57), FLEX_COLOR)
    arrow((78, 45), (86, 42), EXT_COLOR)
    arrow((116, 57), (126, 52), FLEX_COLOR)
    arrow((116, 42), (126, 47), EXT_COLOR)
    arrow((101, 34), (101, 24))
    arrow((87, 14), (58, 14))
    arrow((58, 14), (58, 38))
    ax.text(60, 25, "афферентная\nобратная связь", fontsize=6)
    ax.text(3, -2, f"Численная схема: явный Эйлер, dt = {dt} мс;\nспайк — импульс с интегралом $V_{{peak}}\\cdot 0{{,}}1$ мВ·мс;\n"
            "шум — интенсивность белого шума как при 0,1 мс\n(при dt = 0,1 мс совпадает с исходной моделью).", fontsize=6, va="top")
    src(run, "fig01_schematic", pd.DataFrame([{"element": "input", "value": "I_flex, I_ext 0-20 pA"}, {"element": "outputs analysed", "value": "F_flex, F_ext"}, {"element": "dt_ms", "value": dt}]))
    save_fig(fig, run, "fig01_model_schematic")
    plt.close(fig)


def fig2(run, dt, pp):
    pts = {
        "внешняя (не противофаза)": pp["exterior"],
        "граничная": pp["boundary"],
        "центр": pp["centre"],
    }
    fig, axes = plt.subplots(3, 1, figsize=mm(170, 120), sharex=True, gridspec_kw={"hspace": 0.45})
    rows = []
    for ax, (lab, p), letter in zip(axes, pts.items(), "abc"):
        r = static(p["i_flex"], p["i_ext"], 60000, dt_ms=dt, scheme="fixed")
        m = (r["t_ms"] >= 7000) & (r["t_ms"] <= 10000)
        t = r["t_ms"][m] / 1000
        ax.plot(t, r["F_flex"][m], color=FLEX_COLOR, label="$F_{flex}$")
        ax.plot(t, r["F_ext"][m], color=EXT_COLOR, label="$F_{ext}$")
        ax.set_ylabel("Сила, усл. ед.")
        ax.set_title(f"{lab}: ({p['i_flex']:g}, {p['i_ext']:g}) пА, P̂ = {p['p']:.2f} (n = {p['n']})", loc="left")
        panel(ax, letter)
        rows.append(pd.DataFrame({"point": lab, "t_s": t, "F_flex": r["F_flex"][m], "F_ext": r["F_ext"][m]}))
    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("Время, с")
    src(run, "fig02_traces", pd.concat(rows))
    save_fig(fig, run, "fig02_force_traces")
    plt.close(fig)


def _heat(ax, a, col, title, cmap, unit, vmin=None, vmax=None):
    P = a.pivot(index="i_ext", columns="i_flex", values=col).sort_index()
    Z = np.ma.masked_invalid(P.to_numpy(dtype=float))
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#F4F4F4")
    im = ax.imshow(Z, origin="lower", extent=(-0.5, 20.5, -0.5, 20.5), cmap=cm, vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_title(title, loc="left")
    ax.set_xlabel("$I_{flex}$, пА")
    ax.set_ylabel("$I_{ext}$, пА")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(unit)
    return P


def fig3(run):
    a = pd.read_csv(run / "05_processed" / "map_muscle.csv")
    specs = [("freq_median", "Частота", "viridis", "Гц", None, None), ("amp_median", "Амплитуда F", "magma", "усл. ед.", None, None),
             ("plv_median", "PLV", "cividis", "PLV", 0, 1), ("phase_error_median", "|Δφ − 180°|", "plasma", "град", 0, 90),
             ("duty_median", "Duty cycle", "viridis", "доля", None, None), ("coact_median", "Коактивация", "magma", "индекс", 0, 0.5)]
    fig, axes = plt.subplots(2, 3, figsize=mm(180, 115))
    for ax, (col, t, cm, u, lo, hi), letter in zip(axes.ravel(), specs, "abcdef"):
        _heat(ax, a, col, t, cm, u, lo, hi)
        panel(ax, letter)
        src(run, f"fig03{letter}_{col}", a[["i_flex", "i_ext", "n_runs", "n_active", "n_valid_phase", col]])
    fig.tight_layout()
    save_fig(fig, run, "fig03_continuous_maps")
    plt.close(fig)


def fig4(run):
    a = pd.read_csv(run / "05_processed" / "map_muscle.csv")
    fig, axes = plt.subplots(1, 3, figsize=mm(180, 62))
    _heat(axes[0], a, "p", "P(muscle_working)", "Greys", "P̂", 0, 1)
    _heat(axes[1], a, "ci_low", "Нижняя граница 95% Уилсона", "Greys", "доля", 0, 1)
    order = ["exterior", "low", "boundary", "nominal_other", "core_edge", "interior"]
    a = a.assign(cls_code=a["region_class"].map({c: i for i, c in enumerate(order)}))
    cmap = ListedColormap(["#FFFFFF", "#D9D9D9", OKABE_ITO["orange"], OKABE_ITO["yellow"], OKABE_ITO["sky"], OKABE_ITO["blue"]])
    P = a.pivot(index="i_ext", columns="i_flex", values="cls_code").sort_index()
    axes[2].imshow(P.to_numpy(), origin="lower", extent=(-0.5, 20.5, -0.5, 20.5), cmap=cmap, vmin=-0.5, vmax=5.5)
    c = a[a["center"] == 1].iloc[0]
    axes[2].plot(c["i_flex"], c["i_ext"], "k*", ms=8)
    axes[2].set_title("Классы (из карты)", loc="left")
    axes[2].set_xlabel("$I_{flex}$, пА")
    axes[2].set_ylabel("$I_{ext}$, пА")
    from matplotlib.patches import Patch

    labels = {"exterior": "внешняя", "low": "низкая", "boundary": "граница", "nominal_other": "номинальная", "core_edge": "ядро (край)", "interior": "внутренняя"}
    axes[2].legend(handles=[Patch(fc=cmap(i), ec="k", lw=0.4, label=labels[o]) for i, o in enumerate(order)], loc="lower right", fontsize=5)
    for ax, letter in zip(axes, "abc"):
        panel(ax, letter)
    src(run, "fig04a_p", a[["i_flex", "i_ext", "n_runs", "k_working", "p"]])
    src(run, "fig04b_ci_low", a[["i_flex", "i_ext", "n_runs", "k_working", "ci_low", "ci_high"]])
    src(run, "fig04c_classes", a[["i_flex", "i_ext", "region_class", "nominal", "strict_core", "center", "dist_to_non_nominal"]])
    fig.tight_layout()
    save_fig(fig, run, "fig04_probability_map")
    plt.close(fig)


def fig5(run):
    d = pd.read_csv(run / "05_processed" / "diagonal_onset.csv").sort_values("i_flex")
    s = read_json(run / "06_statistics" / "map_summary.json")["onset"]
    fig, axes = plt.subplots(1, 3, figsize=mm(180, 58))
    ax = axes[0]
    ax.fill_between(d["i_flex"], d["ci_low"], d["ci_high"], color="0.85", lw=0)
    ax.plot(d["i_flex"], d["p"], "k.-", ms=3)
    if "local_logistic_I50" in s:
        ax.axvline(s["local_logistic_I50"], color=OKABE_ITO["vermillion"], ls="--", lw=0.8)
        ax.axvspan(*s["I50_ci"], color=OKABE_ITO["vermillion"], alpha=0.15, lw=0)
    ax.set_xlabel("$I_{flex} = I_{ext}$, пА")
    ax.set_ylabel("P(muscle_working)")
    ax.set_title(f"n = {int(d['n_runs'].iloc[0])} на точку", loc="left")
    for ax, col, lab in ((axes[1], "freq_median", "Частота, Гц"), (axes[2], "plv_median", "PLV")):
        ax.plot(d["i_flex"], d[col], "k.-", ms=3)
        ax.set_xlabel("$I_{flex} = I_{ext}$, пА")
        ax.set_ylabel(lab)
    axes[2].plot(d["i_flex"], d["phase_error_median"] / 180.0, ".-", color=OKABE_ITO["blue"], ms=3, label="|Δφ−180°|/180°")
    axes[2].legend(loc="center right", fontsize=6)
    for ax, letter in zip(axes, "abc"):
        panel(ax, letter)
    src(run, "fig05a_onset_p", d[["i_flex", "n_runs", "k_working", "p", "ci_low", "ci_high"]])
    src(run, "fig05b_freq", d[["i_flex", "n_active", "freq_median"]])
    src(run, "fig05c_plv_phase", d[["i_flex", "n_valid_phase", "plv_median", "phase_error_median"]])
    fig.tight_layout()
    save_fig(fig, run, "fig05_diagonal_onset")
    plt.close(fig)


def fig6(run, dt, pp):
    fig = plt.figure(figsize=mm(180, 120))
    gs = fig.add_gridspec(2, 3)
    lg = pd.read_csv(run / "06_statistics" / "longrun_summary.csv")
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(lg))
    ax.bar(x, lg["mean_frac_working_windows"], color="0.6")
    ax.errorbar(x, lg["mean_frac_working_windows"], yerr=[lg["mean_frac_working_windows"] - lg["ci_low"], lg["ci_high"] - lg["mean_frac_working_windows"]], fmt="none", ecolor="k", lw=0.8)
    ax.set_xticks(x, [f"{p}\nn={n}" for p, n in zip(lg["point"], lg["n_seeds"])])
    ax.set_ylim(0.9, 1.0)
    ax.set_ylabel("Доля рабочих окон (120 с)")
    panel(ax, "a")
    src(run, "fig06a_longrun", lg)
    rows = []
    for k, (lab, a, b) in enumerate((("внешняя→центр", pp["exterior"], pp["centre"]), ("центр→внешняя", pp["centre"], pp["exterior"]))):
        ax = fig.add_subplot(gs[0, 1 + k])
        segs = step_schedule([(0.0, a["i_flex"], a["i_ext"]), (20000.0, b["i_flex"], b["i_ext"])], 30000.0)
        r = simulate(segs, 30000.0, 53000, dt_ms=dt, scheme="fixed")
        m = (r["t_ms"] >= 18500) & (r["t_ms"] <= 24000)
        t = r["t_ms"][m] / 1000
        ax.plot(t, r["F_flex"][m], color=FLEX_COLOR, lw=0.7, label="$F_{flex}$")
        ax.plot(t, r["F_ext"][m], color=EXT_COLOR, lw=0.7, label="$F_{ext}$")
        ax.axvline(20, color="k", ls="--", lw=0.7)
        ax.axvspan(20, 20.4, color="0.85", lw=0)
        ax.set_xlabel("Время, с")
        ax.set_ylabel("Сила, усл. ед.")
        ax.set_title(lab, loc="left")
        panel(ax, "bc"[k])
        rows.append(pd.DataFrame({"transition": lab, "t_s": t, "F_flex": r["F_flex"][m], "F_ext": r["F_ext"][m]}))
    src(run, "fig06bc_transition_traces", pd.concat(rows))
    ts = pd.read_csv(run / "06_statistics" / "transitions_summary.csv")
    ax = fig.add_subplot(gs[1, 0:2])
    x = np.arange(len(ts))
    from experiment.article1_muscle.common import wilson_ci

    p1 = ts["p_stable"]
    ax.bar(x - 0.2, p1, 0.38, color=OKABE_ITO["blue"], label="устойчивое установление")
    ax.errorbar(x - 0.2, p1, yerr=[p1 - ts["p_stable_ci_low"], ts["p_stable_ci_high"] - p1], fmt="none", ecolor="k", lw=0.7)
    is_out = ts["transition_type"] == "work_to_out"
    k2 = np.where(is_out, ts["k_stable_loss"], ts["n_relapse"]).astype(int)
    n2 = ts["n_confirmed_start"].to_numpy(int)
    ci2 = np.array([wilson_ci(int(a), int(b)) for a, b in zip(k2, n2)])
    p2 = k2 / n2
    ax.bar(x + 0.2, p2, 0.38, color=OKABE_ITO["vermillion"], label="выход (из work) / рецидив (из out)")
    ax.errorbar(x + 0.2, p2, yerr=[p2 - ci2[:, 0], ci2[:, 1] - p2], fmt="none", ecolor="k", lw=0.7)
    ts = ts.assign(k_exit_or_relapse=k2, p_exit_or_relapse=p2, exit_or_relapse_ci_low=ci2[:, 0], exit_or_relapse_ci_high=ci2[:, 1])
    ax.set_xticks(x, [f"{s}→{e}\nn={n}" for s, e, n in zip(ts["start"], ts["end"], ts["n_confirmed_start"])], fontsize=5.5)
    ax.set_ylabel("Доля реализаций")
    ax.legend(loc="upper left", fontsize=5.5, bbox_to_anchor=(0.0, 1.02), ncol=1)
    panel(ax, "d")
    src(run, "fig06d_transition_probabilities", ts)
    ax = fig.add_subplot(gs[1, 2])
    tr = pd.read_csv(run / "raw" / "transition_runs.csv")
    kmrows = []
    for pair, g in tr[tr["transition_type"] == "out_to_work"].groupby("pair"):
        g = g[g["initial_state"] == "out"]
        xs, ss = km_curve(g["t_stable_ms"].to_numpy(float), 40000.0)
        ax.step(np.append(xs, 40000) / 1000, np.append(1 - ss, 1 - ss[-1]), where="post", label=f"{pair.split(':')[1]} (n={len(g)})")
        kmrows.append(pd.DataFrame({"pair": pair, "t_s": xs / 1000, "cum_established": 1 - ss}))
    ax.set_xlim(0, 10)
    ax.set_xlabel("Время после переключения, с")
    ax.set_ylabel("Доля установившихся (KM)")
    ax.legend(fontsize=5)
    panel(ax, "e")
    src(run, "fig06e_km_establishment", pd.concat(kmrows))
    fig.tight_layout()
    save_fig(fig, run, "fig06_longrun_transitions")
    plt.close(fig)


def fig7(run):
    lv = pd.read_csv(run / "06_statistics" / "hysteresis_levels_paired.csv")
    sw = pd.read_csv(run / "06_statistics" / "hysteresis_switch_currents.csv")
    rr = pd.read_csv(run / "06_statistics" / "hysteresis_ramps.csv")
    ra = pd.read_csv(run / "06_statistics" / "hysteresis_ramp_loop_area.csv")
    fig, axes = plt.subplots(1, 4, figsize=mm(190, 60), gridspec_kw={"width_ratios": [1, 1, 1, 1.3]})
    for ax, h, letter in ((axes[0], 5000.0, "a"), (axes[1], 15000.0, "b")):
        g = lv[(lv["protocol"] == "up_down") & (lv["hold_ms"] == h)].sort_values("I_pA")
        ax.plot(g["I_pA"], g["P_up"], "o-", ms=2.5, color=OKABE_ITO["blue"], label="вверх")
        ax.plot(g["I_pA"], g["P_down"], "s--", ms=2.5, color=OKABE_ITO["vermillion"], label="вниз")
        ax.set_xlim(4.8, 7.2)
        ax.set_xlabel("$I_{flex}=I_{ext}$, пА")
        ax.set_ylabel("P(muscle_working)")
        ax.set_title(f"лестница, H = {h/1000:g} с\nn = {int(g['n_pairs'].iloc[0])} пар", loc="left", fontsize=7)
        ax.legend(loc="lower right", fontsize=6)
        panel(ax, letter)
        src(run, f"fig07{letter}_staircase_H{int(h/1000)}", g)
    ax = axes[2]
    for prot, c in (("ramp_0.05", OKABE_ITO["green"]), ("ramp_0.2", OKABE_ITO["purple"])):
        g = rr[rr["protocol"] == prot].sort_values("I_pA")
        ax.plot(g["I_pA"], g["P_up"], "-", color=c, label=f"{prot.split('_')[1]} пА/с вверх")
        ax.plot(g["I_pA"], g["P_down"], "--", color=c, label=f"{prot.split('_')[1]} пА/с вниз")
    ax.set_xlim(4.8, 7.2)
    ax.set_xlabel("ток в центре окна, пА")
    ax.set_ylabel("доля рабочих окон")
    ax.legend(fontsize=5)
    panel(ax, "c")
    src(run, "fig07c_ramps", rr)
    ax = axes[3]
    rows = [(f"{r.protocol} H={r.hold_ms/1000:g}", r.shift_mean_pA, r.shift_ci_low, r.shift_ci_high) for r in sw.itertuples()]
    rows += [(f"{r.protocol} (ramp)", r.shift_lowest_working_up_minus_down_pA, r.shift_ci_low, r.shift_ci_high) for r in ra.itertuples()]
    y = np.arange(len(rows))
    for i, (lab, m, lo, hi) in enumerate(rows):
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="ko", ms=3, lw=0.8)
    ax.axvspan(-0.5, 0.5, color="0.9", lw=0)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=5)
    ax.set_xlabel("сдвиг тока, пА")
    panel(ax, "d")
    src(run, "fig07d_paired_shifts", pd.DataFrame(rows, columns=["contrast", "mean_pA", "ci_low", "ci_high"]))
    fig.tight_layout()
    save_fig(fig, run, "fig07_hysteresis")
    plt.close(fig)


def fig8(run):
    s = pd.read_csv(run / "06_statistics" / "strategies_summary.csv")
    c = pd.read_csv(run / "06_statistics" / "strategies_vs_control.csv")
    fig, axes = plt.subplots(1, 2, figsize=mm(180, 62))
    ax = axes[0]
    targets = list(dict.fromkeys(s["target"]))
    strats = list(dict.fromkeys(s["strategy"]))
    colors = [OKABE_ITO["gray"], OKABE_ITO["orange"], OKABE_ITO["green"], OKABE_ITO["purple"]]
    for j, st in enumerate(strats):
        g = s[s["strategy"] == st].set_index("target").loc[targets]
        x = np.arange(len(targets)) + (j - 1.5) * 0.2
        ax.bar(x, g["p_success"], 0.19, color=colors[j], label=st)
        ax.errorbar(x, g["p_success"], yerr=[g["p_success"] - g["ci_low"], g["ci_high"] - g["p_success"]], fmt="none", ecolor="k", lw=0.6)
    ax.set_xticks(np.arange(len(targets)), [f"{t}\nn={int(s.loc[s['target'] == t, 'n'].iloc[0])}" for t in targets], fontsize=6)
    ax.set_ylabel("Устойчивый режим до конца, доля")
    ax.legend(loc="upper left", fontsize=5, ncol=2)
    panel(ax, "a")
    src(run, "fig08a_strategy_success", s)
    ax = axes[1]
    y = np.arange(len(c))
    ax.errorbar(c["diff"], y, xerr=[c["diff"] - c["diff_ci_low"], c["diff_ci_high"] - c["diff"]], fmt="ko", ms=3, lw=0.8)
    ax.axvspan(-0.15, 0.15, color="0.9", lw=0)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks(y, [f"{t} {st} (p_Holm={p:.2f})" for t, st, p in zip(c["target"], c["strategy"], c["p_holm"])], fontsize=5)
    ax.set_xlabel("Δ доли успеха (стратегия − контроль)")
    panel(ax, "b")
    src(run, "fig08b_paired_differences", c)
    fig.tight_layout()
    save_fig(fig, run, "fig08_strategies")
    plt.close(fig)


def fig9(run):
    ps = pd.read_csv(run / "06_statistics" / "perturbation_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=mm(180, 62))
    pts = list(dict.fromkeys(ps["point"]))
    kicks = list(dict.fromkeys(ps["kick"]))
    cols = [OKABE_ITO["gray"], OKABE_ITO["sky"], OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["vermillion"]]
    for j, k in enumerate(kicks):
        g = ps[ps["kick"] == k].set_index("point").loc[pts]
        x = np.arange(len(pts)) + (j - 2) * 0.16
        axes[0].bar(x, g["p_disrupted"], 0.15, color=cols[j], label=k)
        axes[0].errorbar(x, g["p_disrupted"], yerr=[g["p_disrupted"] - g["p_dis_ci_low"], g["p_dis_ci_high"] - g["p_disrupted"]], fmt="none", ecolor="k", lw=0.6)
        rec = g["p_recovered"].fillna(0)
        axes[1].bar(x, rec, 0.15, color=cols[j], label=k)
        for xi, kd, kr in zip(x, g["k_disrupted"], g["k_recovered_of_disrupted"]):
            axes[1].text(xi, 1.02, f"{int(kr)}/{int(kd)}", ha="center", fontsize=4.5, rotation=90)
    axes[0].set_xticks(np.arange(len(pts)), [f"{p}\nn_уст={int(ps[(ps.point == p)]['n_established'].min())}" for p in pts])
    axes[0].set_ylabel("Доля нарушенных (среди установленных)")
    axes[0].legend(loc="upper left", fontsize=4.5, ncol=1)
    axes[1].set_xticks(np.arange(len(pts)), pts)
    axes[1].set_ylim(0, 1.2)
    axes[1].set_ylabel("Доля восстановившихся\n(установленные ∩ нарушенные)")
    for ax, letter in zip(axes, "ab"):
        panel(ax, letter)
    src(run, "fig09ab_perturbation", ps)
    fig.tight_layout()
    save_fig(fig, run, "fig09_perturbation_recovery")
    plt.close(fig)


def fig10(run):
    cs = pd.read_csv(run / "04_numerics" / "convergence_summary.csv")
    dg = pd.read_csv(run / "04_numerics" / "dt_diagnosis_spikingnn_traces_summary.csv")
    fig, axes = plt.subplots(1, 4, figsize=mm(180, 52))
    pts = ["onset_6.25", "diag_8_8", "point_14_14", "off_10_16"]
    cols = [OKABE_ITO["orange"], OKABE_ITO["green"], OKABE_ITO["blue"], OKABE_ITO["purple"]]
    for ax, col, lab, letter in ((axes[0], "amp_median", "Амплитуда F, усл. ед.", "a"), (axes[1], "freq_median", "Частота, Гц", "b"), (axes[2], "p", "P(muscle_working)", "c")):
        for p, c in zip(pts, cols):
            for sch, ls, mk in (("fixed", "-", "o"), ("legacy", ":", "x")):
                g = cs[(cs["label"] == p) & (cs["scheme"] == sch)].sort_values("dt_ms")
                ax.plot(g["dt_ms"], g[col], ls=ls, marker=mk, ms=2.5, color=c, label=f"{p} {sch}" if letter == "a" else None)
                if col == "p" and sch == "fixed":
                    ax.fill_between(g["dt_ms"], g["ci_low"], g["ci_high"], color=c, alpha=0.12, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("dt, мс")
        ax.set_ylabel(lab)
        panel(ax, letter)
    axes[0].legend(fontsize=4.5, ncol=1)
    ax = axes[3]
    g = dg[(dg["noise_percent"] == 0.05) & (dg["label"] != "exterior_2_2")]
    for p, c in zip(dict.fromkeys(g["label"]), cols):
        gg = g[g["label"] == p].sort_values("dt_ms")
        ax.plot(gg["dt_ms"], gg["rate_mn_flex_hz"], "o-", ms=2.5, color=c, label=f"{p} MN")
        ax.plot(gg["dt_ms"], gg["rate_cpg_n_flex_hz"], "x:", ms=2.5, color=c)
    ax.set_xscale("log")
    ax.set_xlabel("dt, мс (исходный SpikingNN)")
    ax.set_ylabel("Частота спайков, Гц\n(— MN_Flex, ··· CPG_N_Flex)")
    ax.legend(fontsize=4.5)
    panel(ax, "d")
    src(run, "fig10abc_convergence", cs)
    src(run, "fig10d_spikingnn_stage", dg)
    fig.tight_layout()
    save_fig(fig, run, "fig10_dt_convergence")
    plt.close(fig)


def supplement(run):
    tdir = run / "traces" / "dt_diagnosis"
    fig, axes = plt.subplots(4, 3, figsize=mm(180, 130), sharex=True)
    rows = []
    for j, dt in enumerate((0.2, 0.1, 0.05)):
        d = pd.read_csv(tdir / f"point_14_14_dt{dt}_noise0.05_seed50000.csv")
        m = (d["t_ms"] >= 8000) & (d["t_ms"] <= 9000)
        g = d[m]
        t = g["t_ms"] / 1000
        axes[0, j].plot(t, g["spk_cpg_n_flex"], color="0.4", lw=0.6)
        axes[0, j].plot(t, g["spk_mn_flex"], color=FLEX_COLOR, lw=0.6)
        axes[1, j].plot(t, g["Isyn_to_mn_flex"], color="k", lw=0.6)
        axes[2, j].plot(t, g["Cn_flex"], color=FLEX_COLOR, lw=0.6)
        axes[3, j].plot(t, g["F_flex"], color=FLEX_COLOR, lw=0.6)
        axes[3, j].plot(t, g["F_ext"], color=EXT_COLOR, lw=0.6)
        axes[0, j].set_title(f"исходный SpikingNN, dt = {dt} мс", loc="left")
        axes[3, j].set_xlabel("Время, с")
        rows.append(g.assign(dt_ms=dt))
    for i, lab in enumerate(("спайков / мс\n(серый CPG_N, синий MN)", "Σ I_syn → MN_Flex", "$C_n$ (сгибатель)", "F, усл. ед.")):
        axes[i, 0].set_ylabel(lab)
    src(run, "figS1_spikingnn_internal_14_14", pd.concat(rows))
    fig.tight_layout()
    save_fig(fig, run, "figS1_dt_stage_diagnosis", supplement=True)
    plt.close(fig)

    s = pd.read_csv(run / "06_statistics" / "map_sensitivity.csv")
    fig, ax = plt.subplots(figsize=mm(170, 60))
    x = np.arange(len(s))
    ax.bar(x - 0.2, s["n_nominal"], 0.4, color=OKABE_ITO["sky"], label="номинальная (P̂ ≥ 0,8)")
    ax.bar(x + 0.2, s["n_strict_core"], 0.4, color=OKABE_ITO["blue"], label="строгое ядро")
    ax.set_xticks(x, s["variant"], rotation=60, ha="right", fontsize=6)
    ax.set_ylabel("Число точек из 441")
    ax.legend()
    src(run, "figS2_map_sensitivity", s)
    fig.tight_layout()
    save_fig(fig, run, "figS2_map_sensitivity", supplement=True)
    plt.close(fig)

    lr = pd.read_csv(run / "04_numerics" / "limb_rotation_check.csv")
    fig, ax = plt.subplots(figsize=mm(90, 70))
    for sch, mk in (("legacy", "x"), ("fixed", "o")):
        g = lr[lr["scheme"] == sch]
        ax.plot(g["muscle_freq_hz"], g["revolutions_per_s"], mk, ms=4, label=sch)
    ax.plot([0, 7], [0, 7], "k:", lw=0.6)
    ax.set_xlabel("Частота мышечного ритма, Гц")
    ax.set_ylabel("Оборотов маятника в секунду")
    ax.legend()
    src(run, "figS3_limb_rotation", lr)
    fig.tight_layout()
    save_fig(fig, run, "figS3_limb_rotation", supplement=True)
    plt.close(fig)


def main() -> None:
    run = current_run()
    apply_style()
    dt = production_dt(run)
    pp = derive(run)
    supplement(run)
    for f in (lambda: fig1(run, dt), lambda: fig2(run, dt, pp), lambda: fig3(run), lambda: fig4(run), lambda: fig5(run), lambda: fig6(run, dt, pp),
              lambda: fig7(run), lambda: fig8(run), lambda: fig9(run), lambda: fig10(run)):
        f()
    append_log(run, "s09: 10 main figures written")


if __name__ == "__main__":
    main()
