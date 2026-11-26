"""Publication figures for article G. Old muscle figures are not overwritten."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment.article1_g.common import (
    EXT_COLOR,
    FLEX_COLOR,
    I_HIST,
    I_IN,
    OKABE_ITO,
    REC_TRACE_MS,
    append_log,
    apply_style,
    mm,
    panel,
    read_json,
    save_fig,
    wilson_ci,
)
from experiment.article1_g.model import simulate_g, static_g
from experiment.article1_g.s00_setup import current_run
from experiment.article1_muscle.metrics import segment_windows
from experiment.article1_muscle.model import Segment

SRC = "07_figure_source_data"


def src(run, name: str, df: pd.DataFrame) -> None:
    df.to_csv(run / SRC / f"{name}.csv", index=False)


def _heat(ax, a, col, title, cmap, unit, vmin=None, vmax=None):
    P = a.pivot(index="i_ext", columns="i_flex", values=col).sort_index()
    Z = np.ma.masked_invalid(P.to_numpy(dtype=float))
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#F4F4F4")
    im = ax.imshow(Z, origin="lower", extent=(-0.5, 20.5, -0.5, 20.5), cmap=cm, vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_title(title, loc="left")
    ax.set_xlabel(r"$I_{\mathrm{flex}}$, ед. модели")
    ax.set_ylabel(r"$I_{\mathrm{ext}}$, ед. модели")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(unit)
    return P


def fig_current_layers(run):
    p = run / "05_processed" / "current_map_phase_layers.csv"
    if not p.exists():
        return
    a = pd.read_csv(p)
    fig, axes = plt.subplots(2, 2, figsize=mm(180, 150))
    specs = [
        ("p_active_both", "P(активны обе мышцы)", "viridis", "доля", 0, 1),
        ("p_valid_phase", "P(валидная фаза)", "cividis", "доля", 0, 1),
        ("plv_median_valid", "медиана PLV среди валидных", "cividis", "PLV", 0, 1),
        ("phase_error_median_valid", r"медиана $|\Delta\phi-180^\circ|$ среди валидных", "plasma", "град", 0, 90),
    ]
    for ax, (col, t, cm, u, lo, hi), letter in zip(axes.ravel(), specs, "abcd"):
        _heat(ax, a, col, t, cm, u, lo, hi)
        panel(ax, letter)
    src(run, "figG01_current_phase_layers", a)
    save_fig(fig, run, "figG01_current_phase_layers")
    plt.close(fig)


def fig_weight_map(run):
    p = run / "05_processed" / "weight_map.csv"
    if not p.exists():
        return
    a = pd.read_csv(p)
    fig, axes = plt.subplots(2, 1, figsize=mm(170, 130), sharex=True)
    colors = {"hist_14_14": OKABE_ITO["blue"], "interior_17_15": OKABE_ITO["orange"], "exterior_4_4": OKABE_ITO["vermillion"]}
    names = {"hist_14_14": "(14, 14)", "interior_17_15": "(17, 15)", "exterior_4_4": "(4, 4)"}
    for lab, g in a.groupby("label"):
        g = g.sort_values("s")
        yerr = np.vstack([g["p_working"] - g["p_w_ci_low"], g["p_w_ci_high"] - g["p_working"]])
        axes[0].errorbar(g["s"], g["p_working"], yerr=yerr, fmt="o-", color=colors.get(lab, "k"),
                         label=names.get(lab, lab), capsize=2)
        axes[1].plot(g["s"], g["k_valid_phase"], "o-", color=colors.get(lab, "k"), label=names.get(lab, lab))
    axes[0].axhline(0.8, color=OKABE_ITO["gray"], ls="--", lw=0.7)
    axes[0].axhline(0.2, color=OKABE_ITO["gray"], ls=":", lw=0.7)
    axes[0].set_ylabel(r"$\hat P$(рабочий режим)")
    axes[0].legend(loc="best")
    axes[1].set_ylabel("число валидных фаз из 60")
    axes[1].set_xlabel(r"$s$ (множитель $W_{7,1}=0{,}8s$, $W_{1,7}=0{,}6s$)")
    panel(axes[0], "a")
    panel(axes[1], "b")
    src(run, "figG02_weight_map", a)
    save_fig(fig, run, "figG02_weight_map")
    plt.close(fig)


def fig_force_traces(run):
    pts = [
        ("внутренняя (17, 15)", I_IN, 78000),
        ("историческая (14, 14)", I_HIST, 78000),
        ("внешняя (4, 4)", (4.0, 4.0), 78000),
    ]
    fig, axes = plt.subplots(3, 1, figsize=mm(170, 120), sharex=True, gridspec_kw={"hspace": 0.45})
    rows = []
    for ax, (lab, (i_f, i_e), seed), letter in zip(axes, pts, "abc"):
        r = static_g(i_f, i_e, seed, s=1.0, dt_ms=0.025, rec_dt_ms=REC_TRACE_MS)
        m = (r["t_ms"] >= 7000) & (r["t_ms"] <= 10000)
        t = r["t_ms"][m] / 1000.0
        ax.plot(t, r["F_flex"][m], color=FLEX_COLOR, label=r"$F_{\mathrm{flex}}$")
        ax.plot(t, r["F_ext"][m], color=EXT_COLOR, label=r"$F_{\mathrm{ext}}$")
        ax.set_ylabel("сила, усл. ед.")
        ax.set_title(lab + r", $s=1$, ед. модели", loc="left")
        panel(ax, letter)
        rows.append(pd.DataFrame({"point": lab, "t_s": t, "F_flex": r["F_flex"][m], "F_ext": r["F_ext"][m]}))
    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("время, с")
    src(run, "figG03_force_traces", pd.concat(rows, ignore_index=True))
    save_fig(fig, run, "figG03_force_traces")
    plt.close(fig)


def fig_cycle_phase(run):
    p = run / "05_processed" / "cycle_tables.csv"
    q = run / "05_processed" / "current_point_traces.csv"
    if not p.exists() or not q.exists():
        return
    cyc = pd.read_csv(p)
    meta = pd.read_csv(q)
    fig, axes = plt.subplots(1, 2, figsize=mm(170, 70))
    labels = list(meta["label"].unique())
    x = np.arange(len(labels))
    shares = []
    for i, lab in enumerate(labels):
        g = cyc[(cyc["label"] == lab) & (cyc["ref"] == "flex")]
        sh = float((g["n_antagonist_peaks"] == 1).mean()) if len(g) else np.nan
        shares.append(sh)
        vc = g["n_antagonist_peaks"].value_counts().sort_index()
        axes[0].bar(x[i] - 0.2, vc.get(0, 0) / max(len(g), 1), 0.2, color=OKABE_ITO["gray"], label="0" if i == 0 else None)
        axes[0].bar(x[i], vc.get(1, 0) / max(len(g), 1), 0.2, color=OKABE_ITO["green"], label="1" if i == 0 else None)
        extra = float(g["n_antagonist_peaks"].ge(2).mean()) if len(g) else 0
        axes[0].bar(x[i] + 0.2, extra, 0.2, color=OKABE_ITO["vermillion"], label=r"$\geq 2$" if i == 0 else None)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lab.replace("_", "\n") for lab in labels], fontsize=6)
    axes[0].set_ylabel("доля циклов сгибателя")
    axes[0].legend()
    panel(axes[0], "a")
    axes[1].bar(x, shares, color=OKABE_ITO["blue"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lab.replace("_", "\n") for lab in labels], fontsize=6)
    axes[1].set_ylabel("доля 1:1 (цикл сгибателя)")
    axes[1].set_ylim(0, 1)
    panel(axes[1], "b")
    src(run, "figG04_cycle_phase", cyc)
    save_fig(fig, run, "figG04_cycle_phase")
    plt.close(fig)


def fig_transitions(run):
    spec = read_json(run / "06_statistics" / "weight_transition_pairs.json")
    pairs = spec.get("pairs") or []
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 1, figsize=mm(170, 50 * max(len(pairs), 1) + 20), sharex=True)
    if len(pairs) == 1:
        axes = [axes]
    rows = []
    seed = 73000
    for ax, item, letter in zip(axes, pairs, "abcdefgh"):
        lab = item["label"]
        s0, s1 = float(item["s_low"]), float(item["s_high"])
        i_f, i_e = (14.0, 14.0) if "14_14" in lab else I_IN
        rec = simulate_g(
            [Segment(0.0, 60_000.0, i_f, i_f, i_e, i_e)],
            60_000.0, seed, dt_ms=0.025, rec_dt_ms=REC_TRACE_MS,
            s_levels=((0.0, s0), (20_000.0, s1)),
        )
        wins = pd.DataFrame(segment_windows(rec, 20_000.0, 60_000.0))
        if len(wins):
            t = 0.5 * (wins["t_start_ms"] + wins["t_end_ms"]) / 1000.0
            ax.plot(t, wins["muscle_working"], color=OKABE_ITO["blue"])
            ax.axvline(20.0, color=OKABE_ITO["gray"], ls="--", lw=0.7)
            rows.append(wins.assign(pair=lab, s0=s0, s1=s1, t_mid_s=t))
        ax.set_ylabel("рабочий\nрежим")
        ax.set_title(fr"{lab}: $s$ {s0:g}→{s1:g}", loc="left")
        panel(ax, letter)
    axes[-1].set_xlabel("время, с")
    if rows:
        src(run, "figG05_s_transitions", pd.concat(rows, ignore_index=True))
    save_fig(fig, run, "figG05_s_transitions")
    plt.close(fig)


def fig_hysteresis(run):
    p = run / "raw" / "weight_hysteresis_levels.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    g = df[(df["protocol"] == "up_down") & (np.isclose(df["hold_ms"], 15_000.0))]
    if g.empty:
        return
    rows = []
    fig, ax = plt.subplots(figsize=mm(120, 80))
    for branch, color, marker in (("up", OKABE_ITO["blue"], "o"), ("down", OKABE_ITO["vermillion"], "s")):
        xs, ys, ylo, yhi = [], [], [], []
        for s, gs in g[g["branch"] == branch].groupby("s"):
            n = len(gs.drop_duplicates("noise_seed"))
            k = int(gs.drop_duplicates("noise_seed")["muscle_working"].sum())
            lo, hi = wilson_ci(k, n)
            xs.append(s)
            ys.append(k / n)
            ylo.append(lo)
            yhi.append(hi)
            rows.append({"branch": branch, "s": s, "p": k / n, "ci_low": lo, "ci_high": hi, "n": n})
        ax.errorbar(xs, ys, yerr=np.vstack([np.array(ys) - ylo, yhi - np.array(ys)]),
                    fmt=marker + "-", color=color, label=branch, capsize=2)
    ax.set_xlabel(r"$s$")
    ax.set_ylabel(r"$\hat P$(рабочий режим), H = 15 с")
    ax.legend()
    src(run, "figG06_s_hysteresis", pd.DataFrame(rows))
    save_fig(fig, run, "figG06_s_hysteresis")
    plt.close(fig)


def fig_feedback(run):
    p = run / "raw" / "feedback_limb_runs.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=mm(170, 80))
    labels = list(df["label"].unique())
    conds = ["baseline", "aff_off", "limb_hinge"]
    colors = {"baseline": OKABE_ITO["blue"], "aff_off": OKABE_ITO["orange"], "limb_hinge": OKABE_ITO["green"]}
    names = {"baseline": "исходная", "aff_off": "афференты выкл.", "limb_hinge": "упор сустава"}
    x = np.arange(len(labels))
    width = 0.25
    rows = []
    for i, cond in enumerate(conds):
        ys, yerr_lo, yerr_hi = [], [], []
        for lab in labels:
            g = df[(df["label"] == lab) & (df["condition"] == cond)]
            n = len(g)
            k = int(g["muscle_working"].sum()) if n else 0
            p_hat = k / n if n else np.nan
            lo, hi = wilson_ci(k, n) if n else (np.nan, np.nan)
            ys.append(p_hat)
            yerr_lo.append(p_hat - lo if n else 0)
            yerr_hi.append(hi - p_hat if n else 0)
            rows.append({"label": lab, "condition": cond, "p": p_hat, "ci_low": lo, "ci_high": hi, "n": n})
        ax.bar(x + (i - 1) * width, ys, width, yerr=np.vstack([yerr_lo, yerr_hi]),
               color=colors[cond], label=names[cond], capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels([lab.replace("_", "\n") for lab in labels], fontsize=6)
    ax.set_ylabel(r"$\hat P$(рабочий режим)")
    ax.legend()
    src(run, "figG07_feedback_limb", pd.DataFrame(rows))
    save_fig(fig, run, "figG07_feedback_limb")
    plt.close(fig)


def fig_tests(run):
    a = run / "03_tests" / "weight_implementation_tests.csv"
    b = run / "04_numerics" / "weight_dt_check.csv"
    if not a.exists():
        return
    tests = pd.read_csv(a)
    fig, axes = plt.subplots(1, 2, figsize=mm(170, 70))
    axes[0].barh(tests["test"], tests["pass"].astype(int), color=OKABE_ITO["green"])
    axes[0].set_xlim(0, 1.2)
    axes[0].set_xlabel("тест пройден")
    panel(axes[0], "a")
    if b.exists():
        dt = pd.read_csv(b)
        axes[1].scatter(dt["s"], dt["dP"], c=[OKABE_ITO["blue"] if v else OKABE_ITO["vermillion"] for v in dt["pass"]])
        axes[1].axhline(0, color=OKABE_ITO["gray"], lw=0.6)
        axes[1].set_xlabel(r"$s$")
        axes[1].set_ylabel(r"$\Delta P$ (0,025 − 0,0125 мс)")
        src(run, "figGS1_dt_check", dt)
    panel(axes[1], "b")
    src(run, "figGS1_weight_tests", tests)
    save_fig(fig, run, "figGS1_weight_tests_dt", supplement=True)
    plt.close(fig)


def fig_phase_synth(run):
    p = run / "03_tests" / "phase_1to1_synthetic.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=mm(120, 60))
    ax.barh(df["test"], df["share_1to1_flexref"].fillna(0), color=OKABE_ITO["blue"])
    ax.set_xlabel("доля 1:1 (цикл сгибателя)")
    src(run, "figGS2_phase_1to1_tests", df)
    save_fig(fig, run, "figGS2_phase_1to1_tests", supplement=True)
    plt.close(fig)


def main() -> None:
    run = current_run()
    apply_style()
    fig_current_layers(run)
    fig_weight_map(run)
    fig_force_traces(run)
    fig_cycle_phase(run)
    fig_transitions(run)
    fig_hysteresis(run)
    fig_feedback(run)
    fig_tests(run)
    fig_phase_synth(run)
    append_log(run, "s07: figures written (missing inputs skipped, not invented)")


if __name__ == "__main__":
    main()
