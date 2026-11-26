"""TZ G §5: paired afferent-off and hinge-limb controls; cycle traces; current-unit note."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g.common import (
    I_BOUNDARY,
    I_HIGHPLV,
    I_HIST,
    I_IN,
    I_OUT,
    N_JOBS_DEFAULT,
    REC_TRACE_MS,
    SEED0,
    append_log,
    holm,
    incremental_jobs,
    md_table,
    mcnemar_exact,
    paired_bootstrap_ci,
    wilson_ci,
    write_json,
)
from experiment.article1_g.model import static_g
from experiment.article1_g.phase import one_to_one, score_with_1to1
from experiment.article1_g.s00_setup import current_run
from experiment.article1_muscle.common import PRACTICAL

POINTS = (
    ("interior_s1", I_IN[0], I_IN[1], 1.0),
    ("hist_s1", I_HIST[0], I_HIST[1], 1.0),
    ("out_s1", I_OUT[0], I_OUT[1], 1.0),
    ("interior_s0", I_IN[0], I_IN[1], 0.0),
    ("interior_s2", I_IN[0], I_IN[1], 2.0),
)
CONDS = (
    ("baseline", 1.0, False),
    ("aff_off", 0.0, False),
    ("limb_hinge", 1.0, True),
)
TRACE_POINTS = (
    ("interior_17_15", I_IN),
    ("hist_14_14", I_HIST),
    ("boundary_14_15", I_BOUNDARY),
    ("exterior_4_4", I_OUT),
    ("highplv_10_16", I_HIGHPLV),
)
METRIC_KEEP = (
    "amp_flex", "amp_ext", "active_both", "n_cycles", "freq_hz", "freq_flex_hz", "freq_ext_hz", "cv",
    "plv", "phase_deg", "phase_error_deg", "coactivation", "invalid_reason", "muscle_working",
    "fail_reasons", "phase_valid", "share_1to1", "share_1to1_flexref", "n_flex_missed_ant", "n_flex_extra_ant",
)


def job_fb(label: str, i_f: float, i_e: float, s: float, cond: str, aff: float, hinge: int, seed: int, dt: float) -> dict:
    rec = static_g(
        i_f, i_e, seed, s=s, dt_ms=dt, rec_dt_ms=REC_TRACE_MS,
        aff_gain=aff, constrain_limb=bool(hinge),
    )
    sc = score_with_1to1(rec)
    q = rec["q"]
    wrap = float(np.ptp(np.unwrap(q)))
    row = {
        "label": label, "i_flex": i_f, "i_ext": i_e, "s": s, "condition": cond,
        "aff_gain": aff, "constrain_limb": int(hinge), "noise_seed": seed, "dt_ms": dt,
        "q_min": float(np.min(q)), "q_max": float(np.max(q)), "q_unwrap_range": wrap,
        "q_hit_stop": int(bool(hinge) and ((np.min(q) <= 0.201) or (np.max(q) >= np.pi - 0.201))),
    }
    row.update({k: sc[k] for k in METRIC_KEEP})
    return row


def job_trace(label: str, i_f: float, i_e: float, seed: int, dt: float, run_s: str) -> dict:
    from pathlib import Path

    run = Path(run_s)
    rec = static_g(i_f, i_e, seed, s=1.0, dt_ms=dt, rec_dt_ms=REC_TRACE_MS)
    path = run / "traces" / "current_points" / f"{label}_seed{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t_ms=rec["t_ms"], F_flex=rec["F_flex"], F_ext=rec["F_ext"])
    sc = score_with_1to1(rec)
    t = rec["t_ms"]
    m = t > float(t[-1]) - 5_000.0
    o2o = one_to_one(t[m], rec["F_flex"][m], rec["F_ext"][m])
    cyc_path = run / "raw" / "cycle_tables" / f"{label}_seed{seed}.csv"
    cyc_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, c in enumerate(np.asarray(o2o["flex_cycle_ant_counts"])):
        rows.append({"label": label, "noise_seed": seed, "ref": "flex", "cycle": i, "n_antagonist_peaks": int(c)})
    for i, c in enumerate(np.asarray(o2o["ext_cycle_ant_counts"])):
        rows.append({"label": label, "noise_seed": seed, "ref": "ext", "cycle": i, "n_antagonist_peaks": int(c)})
    pd.DataFrame(rows).to_csv(cyc_path, index=False)
    lags = np.degrees(np.asarray(o2o["flex_1to1_lags_rad"], dtype=float))
    out = {
        "label": label, "i_flex": i_f, "i_ext": i_e, "s": 1.0, "noise_seed": seed, "dt_ms": dt,
        "trace": str(path.relative_to(run)).replace("\\", "/"),
        "n_1to1_lags": int(lags.size),
        "phase_1to1_circmean_deg": float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(lags)))))) if lags.size else np.nan,
    }
    out.update({k: sc[k] for k in METRIC_KEEP})
    return out


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    dt = 0.025
    jobs = []
    for lab, i_f, i_e, s in POINTS:
        for cond, aff, hinge in CONDS:
            for k in range(12):
                jobs.append((lab, i_f, i_e, s, cond, aff, int(hinge), SEED0["fb"] + k, dt))
    df = incremental_jobs(
        jobs, job_fb, run / "raw" / "feedback_limb_runs.csv", n_jobs,
        ("label", "s", "condition", "noise_seed"), key_pos=(0, 3, 4, 7),
    )
    cmp_rows = []
    pvals = []
    for (lab, s), g in df.groupby(["label", "s"]):
        base = g[g["condition"] == "baseline"].set_index("noise_seed")
        for cond in ("aff_off", "limb_hinge"):
            oth = g[g["condition"] == cond].set_index("noise_seed")
            idx = base.index.intersection(oth.index)
            if not len(idx):
                continue
            a = base.loc[idx, "muscle_working"].to_numpy(int)
            b = oth.loc[idx, "muscle_working"].to_numpy(int)
            mc = mcnemar_exact(b, a)
            dP, lo, hi = paired_bootstrap_ci((b - a).astype(float))
            row = {
                "label": lab, "s": s, "contrast": f"{cond}-baseline", "n_pairs": int(len(idx)),
                "P_baseline": float(a.mean()), "P_other": float(b.mean()),
                "dP": dP, "dP_ci_low": lo, "dP_ci_high": hi,
                "mcnemar_p": mc["p"], "n10": mc["n10"], "n01": mc["n01"],
            }
            for col, bound in (("freq_hz", PRACTICAL["freq_hz"]), ("plv", PRACTICAL["plv"]), ("phase_error_deg", PRACTICAL["phase_error_deg"])):
                diff = oth.loc[idx, col].to_numpy(float) - base.loc[idx, col].to_numpy(float)
                m, clo, chi = paired_bootstrap_ci(diff)
                row[f"d_{col}"] = m
                row[f"d_{col}_ci_low"] = clo
                row[f"d_{col}_ci_high"] = chi
                row[f"{col}_inside_practical"] = bool(np.isfinite(clo) and clo >= -bound and chi <= bound)
            pvals.append(mc["p"])
            cmp_rows.append(row)
    cmp = pd.DataFrame(cmp_rows)
    if len(cmp):
        cmp["mcnemar_p_holm"] = holm(pvals)
    cmp.to_csv(run / "06_statistics" / "feedback_limb.csv", index=False)
    (run / "06_statistics" / "feedback_limb.md").write_text(
        "# Контроль афферентов и ограничения конечности\n\n"
        "Факторы менялись по отдельности. Выводы относятся к связанной нейромышечно-механической модели.\n\n"
        + md_table(cmp, ".3g") + "\n",
        encoding="utf-8",
    )

    tjobs = []
    for lab, (i_f, i_e) in TRACE_POINTS:
        for k in range(5):
            tjobs.append((lab, i_f, i_e, SEED0["traces"] + k, dt, str(run)))
    tdf = incremental_jobs(tjobs, job_trace, run / "raw" / "current_point_traces.csv", n_jobs, ("label", "noise_seed"), key_pos=(0, 3))
    cyc_all = []
    cyc_dir = run / "raw" / "cycle_tables"
    if cyc_dir.exists():
        for p in sorted(cyc_dir.glob("*.csv")):
            cyc_all.append(pd.read_csv(p))
    if cyc_all:
        pd.concat(cyc_all, ignore_index=True).to_csv(run / "05_processed" / "cycle_tables.csv", index=False)
    tdf.to_csv(run / "05_processed" / "current_point_traces.csv", index=False)

    unit = {
        "izhikevich_dVdt": "0.04*V^2 + 5*V + 140 - U + I",
        "capacitance_calibration": False,
        "physical_pA": False,
        "notation": "ед. модели",
        "reason": "В уравнении Ижикевича ток входит без ёмкости мембраны и без перевода в амперы. Обозначение «пА» в новых материалах G не используется.",
    }
    write_json(run / "04_numerics" / "current_units.json", unit)
    (run / "04_numerics" / "current_units.md").write_text(
        "# Единицы тока\n\n"
        "В ядре $dV/dt = 0{,}04V^2+5V+140-U+I$ нет калибровки ёмкости. "
        "Ток — **единицы модели**, не пикоамперы.\n",
        encoding="utf-8",
    )
    append_log(run, f"s06: feedback {len(df)} runs; traces {len(tdf)}; current units = ед. модели")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
