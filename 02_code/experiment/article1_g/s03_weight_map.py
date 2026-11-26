"""TZ G §2: static s-map at frozen current pairs; refinement rule applied after coarse grid only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g.common import (
    I_HIST,
    I_IN,
    I_OUT,
    N_JOBS_DEFAULT,
    REC_TRACE_MS,
    S_COARSE,
    S_REFINE_STEP,
    SEED0,
    append_log,
    incremental_jobs,
    log_deviation,
    md_table,
    wilson_ci,
    write_json,
)
from experiment.article1_g.phase import score_with_1to1
from experiment.article1_g.s00_setup import current_run
from experiment.article1_g.model import static_g

CURRENTS = (("hist_14_14", I_HIST), ("interior_17_15", I_IN), ("exterior_4_4", I_OUT))
N_SEED = 60
METRIC_KEEP = (
    "amp_flex", "amp_ext", "active_both", "n_cycles", "freq_hz", "freq_flex_hz", "freq_ext_hz", "cv",
    "plv", "phase_deg", "phase_error_deg", "phase_peaks_deg", "phase_error_peaks_deg", "duty", "coactivation",
    "invalid_reason", "muscle_working", "fail_reasons", "phase_valid", "share_1to1", "share_1to1_flexref",
    "share_1to1_extref", "n_flex_missed_ant", "n_flex_extra_ant", "phase_error_1to1_flexref_deg",
)


def save_trace(run, i_f, i_e, s, seed, rec) -> None:
    dt = float(rec.get("dt_ms", 0.025))
    path = run / "traces" / "weight_map" / f"I{i_f:g}_{i_e:g}_s{s:.2f}_dt{dt:g}_seed{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        np.savez_compressed(path, t_ms=rec["t_ms"], F_flex=rec["F_flex"], F_ext=rec["F_ext"], s=rec["s"])


def job(label: str, i_f: float, i_e: float, s: float, seed: int, dt: float, run_s: str) -> dict:
    from pathlib import Path

    run = Path(run_s)
    rec = static_g(i_f, i_e, seed, s=s, dt_ms=dt, rec_dt_ms=REC_TRACE_MS)
    save_trace(run, i_f, i_e, s, seed, rec)
    sc = score_with_1to1(rec)
    row = {"label": label, "i_flex": i_f, "i_ext": i_e, "s": s, "noise_seed": seed, "dt_ms": dt}
    row.update({k: sc[k] for k in METRIC_KEEP})
    return row


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (lab, i_f, i_e, s), g in df.groupby(["label", "i_flex", "i_ext", "s"]):
        n = int(len(g))
        k_act = int(g["active_both"].sum())
        k_val = int(g["phase_valid"].sum())
        k_w = int(g["muscle_working"].sum())
        val = g[g["phase_valid"] == 1]
        act = g[g["active_both"] == 1]
        pa, loa, hia = k_act / n, *wilson_ci(k_act, n)
        pv, lov, hiv = k_val / n, *wilson_ci(k_val, n)
        pw, low, hiw = k_w / n, *wilson_ci(k_w, n)
        rows.append(
            {
                "label": lab, "i_flex": i_f, "i_ext": i_e, "s": s, "n_runs": n,
                "k_active_both": k_act, "p_active_both": pa, "p_act_ci_low": loa, "p_act_ci_high": hia,
                "k_valid_phase": k_val, "p_valid_phase": pv, "p_val_ci_low": lov, "p_val_ci_high": hiv,
                "p_invalid_phase": 1.0 - pv,
                "k_working": k_w, "p_working": pw, "p_w_ci_low": low, "p_w_ci_high": hiw,
                "plv_median_valid": float(val["plv"].median()) if len(val) else np.nan,
                "phase_error_median_valid": float(val["phase_error_deg"].median()) if len(val) else np.nan,
                "phase_deg_circmean_valid": float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(val["phase_deg"].to_numpy(float))))))) if len(val) else np.nan,
                "freq_median_active": float(act["freq_hz"].median()) if len(act) else np.nan,
                "freq_flex_median_active": float(act["freq_flex_hz"].median()) if len(act) else np.nan,
                "freq_ext_median_active": float(act["freq_ext_hz"].median()) if len(act) else np.nan,
                "amp_median_active": float(0.5 * (act["amp_flex"] + act["amp_ext"]).median()) if len(act) else np.nan,
                "cv_median_active": float(act["cv"].median()) if len(act) else np.nan,
                "coact_median_active": float(act["coactivation"].median()) if len(act) else np.nan,
                "share_1to1_median_active": float(act["share_1to1"].median()) if len(act) else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values(["label", "s"])


def refine_intervals(coarse: pd.DataFrame) -> list[float]:
    extra = set()
    for _, g in coarse.groupby("label"):
        g = g.sort_values("s")
        svals = g["s"].to_numpy()
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            hit = False
            for thr in (0.20, 0.80):
                if (a["p_working"] <= thr <= b["p_working"]) or (b["p_working"] <= thr <= a["p_working"]):
                    hit = True
            if abs(a["p_active_both"] - b["p_active_both"]) >= 0.25:
                hit = True
            if abs(a["p_valid_phase"] - b["p_valid_phase"]) >= 0.25:
                hit = True
            if a["k_valid_phase"] >= 10 and b["k_valid_phase"] >= 10:
                if np.isfinite(a["plv_median_valid"]) and np.isfinite(b["plv_median_valid"]):
                    if abs(a["plv_median_valid"] - b["plv_median_valid"]) >= 0.15:
                        hit = True
            if hit:
                s0, s1 = float(a["s"]), float(b["s"])
                x = np.round(np.arange(s0 + S_REFINE_STEP, s1 - 1e-9, S_REFINE_STEP), 2)
                extra.update(float(v) for v in x)
    return sorted(extra)


def pick_switch(agg: pd.DataFrame, label: str) -> dict:
    g = agg[agg["label"] == label].sort_values("s")
    low = g[g["p_working"] < 0.20]
    high = g[g["p_working"] >= 0.80]
    s_low = float(low["s"].max()) if len(low) else float(g.loc[g["p_working"].idxmin(), "s"])
    s_high = float(high["s"].min()) if len(high) else float(g.loc[g["p_working"].idxmax(), "s"])
    if abs(s_low - s_high) < 1e-9:
        d = g.copy()
        d["dp"] = d["p_working"].diff().abs()
        j = int(d["dp"].idxmax()) if d["dp"].notna().any() else int(d.index[0])
        s_high = float(d.loc[j, "s"])
        prev = d[d["s"] < s_high]
        s_low = float(prev["s"].iloc[-1]) if len(prev) else 0.0
        if abs(s_low - s_high) < 1e-9:
            s_low, s_high = 0.0, 1.0
    return {"label": label, "s_low": s_low, "s_high": s_high}


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    dt = 0.025
    jobs = []
    for lab, (i_f, i_e) in CURRENTS:
        for s in S_COARSE:
            for k in range(N_SEED):
                jobs.append((lab, i_f, i_e, float(s), SEED0["map"] + k, dt, str(run)))
    df = incremental_jobs(jobs, job, run / "raw" / "weight_map_runs.csv", n_jobs, ("label", "i_flex", "i_ext", "s", "noise_seed", "dt_ms"))
    coarse = aggregate(df[np.round(df["s"].astype(float), 2).isin(S_COARSE)])
    extra = refine_intervals(coarse)
    write_json(run / "06_statistics" / "weight_refine_intervals.json", {"extra_s": extra, "rule": "plan §2"})
    if extra:
        jobs2 = []
        for lab, (i_f, i_e) in CURRENTS:
            for s in extra:
                for k in range(N_SEED):
                    jobs2.append((lab, i_f, i_e, float(s), SEED0["refine"] + k, dt, str(run)))
        df = incremental_jobs(jobs2, job, run / "raw" / "weight_map_runs.csv", n_jobs, ("label", "i_flex", "i_ext", "s", "noise_seed", "dt_ms"))
    agg = aggregate(df)
    agg.to_csv(run / "05_processed" / "weight_map.csv", index=False)
    df.assign(invalid_reason=df["invalid_reason"].fillna("")).groupby(
        ["label", "s", "invalid_reason"], dropna=False
    ).size().reset_index(name="n").to_csv(run / "06_statistics" / "weight_map_invalid_reasons.csv", index=False)
    switches = [pick_switch(coarse, lab) for lab, _ in CURRENTS]
    write_json(run / "06_statistics" / "weight_switch_s.json", {"from_coarse": True, "pairs": switches})
    lines = ["# Карта множителя взаимного торможения s\n", "Пороги muscle_working не менялись. Невалидная фаза = NaN.\n", md_table(agg, ".3g")]
    (run / "06_statistics" / "weight_map.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    append_log(run, f"s03: weight map rows={len(df)} extra_s={extra} switches={switches}")

    # dt check at frozen s
    from experiment.article1_muscle.common import PRACTICAL

    dt_jobs = []
    for lab, (i_f, i_e) in (("hist_14_14", I_HIST), ("interior_17_15", I_IN)):
        for s in (0.0, 1.0, 2.0):
            for dtt in (0.025, 0.0125):
                for k in range(12):
                    dt_jobs.append((lab, i_f, i_e, float(s), SEED0["dt"] + k, dtt, str(run)))
    dtdf = incremental_jobs(dt_jobs, job, run / "raw" / "weight_dt_check.csv", n_jobs, ("label", "i_flex", "i_ext", "s", "noise_seed", "dt_ms"))
    cmp_rows = []
    for (lab, s), g in dtdf.groupby(["label", "s"]):
        a = g[g["dt_ms"] == 0.0125]
        b = g[g["dt_ms"] == 0.025]
        def med(d, col):
            return float(d[col].median())
        row = {"label": lab, "s": s, "p_0125": float(a["muscle_working"].mean()), "p_025": float(b["muscle_working"].mean()),
               "dP": float(b["muscle_working"].mean() - a["muscle_working"].mean()),
               "dFreq": med(b, "freq_hz") - med(a, "freq_hz"), "dPLV": med(b, "plv") - med(a, "plv"),
               "dPhase": med(b, "phase_error_deg") - med(a, "phase_error_deg")}
        row["pass"] = bool(abs(row["dP"]) < PRACTICAL["p"] and (not np.isfinite(row["dFreq"]) or abs(row["dFreq"]) < PRACTICAL["freq_hz"]))
        cmp_rows.append(row)
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(run / "04_numerics" / "weight_dt_check.csv", index=False)
    write_json(run / "04_numerics" / "weight_dt_check.json", {"all_pass": bool(cmp["pass"].all()), "rows": cmp.to_dict(orient="records")})
    if not bool(cmp["pass"].all()):
        log_deviation(run, "Проверка dt=0,025 vs 0,0125 на весовой карте не прошла все точки; сильные выводы ограничены. См. 04_numerics/weight_dt_check.csv")
    append_log(run, f"s03: dt check all_pass={bool(cmp['pass'].all())}")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
