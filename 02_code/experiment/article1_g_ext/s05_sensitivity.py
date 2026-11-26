"""Sensitivity (reclassify), 30 s holds, dt 0.025 vs 0.0125."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_ext.common import (
    DT_MS,
    I_APPLY_MAX,
    I_APPLY_MIN,
    N_JOBS_DEFAULT,
    PRACTICAL,
    SEED0,
    SENSITIVITY,
    STATIC_MS,
    THRESHOLDS,
    append_log,
    incremental_jobs,
    log_deviation,
    md_table,
    paired_bootstrap_ci,
    write_json,
)
from experiment.article1_g_ext.jobs import job
from experiment.article1_g_ext.s00_setup import current_run
from experiment.article1_g_ext.scoring import score_ext
from experiment.article1_muscle.metrics import classify
from experiment.article1_muscle.model import static


def reclassify_frame(df: pd.DataFrame, thr: dict, win: str | None = None) -> np.ndarray:
    if win == "3s":
        return df["mw_win3s"].to_numpy(int)
    if win == "8s":
        return df["mw_win8s"].to_numpy(int)
    labs = []
    for r in df.to_dict(orient="records"):
        labs.append(classify(r, THRESHOLDS["n_cycles_static"], thr)["muscle_working"])
    return np.asarray(labs, dtype=int)


def job_long(stage: str, i_f: float, i_e: float, seed: int, dt: float, duration: float, run_s: str, save_tr: int) -> dict:
    rec = static(
        i_f, i_e, seed, duration_ms=duration, dt_ms=dt, scheme="fixed",
        i_min=I_APPLY_MIN, i_max=I_APPLY_MAX,
    )
    early = score_ext(rec, score_ms=5_000.0, t_end_ms=10_000.0)
    late = score_ext(rec, score_ms=5_000.0, t_end_ms=30_000.0)
    return {
        "stage": stage, "i_flex": i_f, "i_ext": i_e, "noise_seed": seed, "dt_ms": dt, "duration_ms": duration,
        "early_working": int(early["muscle_working"]), "late_working": int(late["muscle_working"]),
        "early_freq": early["freq_hz"], "late_freq": late["freq_hz"],
        "early_plv": early["plv"], "late_plv": late["plv"],
        "early_phase_err": early["phase_error_deg"], "late_phase_err": late["phase_error_deg"],
    }


def pick_reps(conf: pd.DataFrame, all12: pd.DataFrame) -> list[tuple[float, float, str]]:
    pts = []
    nom = conf[conf["nominal"] == 1].sort_values("J")
    if len(nom):
        pts.append((float(nom.iloc[0]["i_flex"]), float(nom.iloc[0]["i_ext"]), "lower_nominal"))
        pts.append((float(nom.iloc[-1]["i_flex"]), float(nom.iloc[-1]["i_ext"]), "upper_nominal"))
    wr = conf[conf["k_wrong_phase"] > 0] if "k_wrong_phase" in conf.columns else pd.DataFrame()
    if len(wr):
        r = wr.sort_values("k_wrong_phase").iloc[-1]
        pts.append((float(r["i_flex"]), float(r["i_ext"]), "phase_boundary"))
    ext = all12[all12["p_working"].fillna(1) <= 0.05] if "p_working" in all12.columns else pd.DataFrame()
    if len(ext):
        r = ext.sort_values("J").iloc[0]
        pts.append((float(r["i_flex"]), float(r["i_ext"]), "exterior"))
    seen, out = set(), []
    for a, b, lab in pts:
        key = (round(a, 6), round(b, 6))
        if key in seen:
            continue
        seen.add(key)
        out.append((a, b, lab))
    return out


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    conf_runs = pd.read_csv(run / "raw" / "confirm60_runs.csv")
    conf = pd.read_csv(run / "05_processed" / "confirm_map.csv")
    all12 = pd.read_csv(run / "05_processed" / "map12.csv")

    rows = []
    variants = {f"plv_{v}": {"plv": v} for v in SENSITIVITY["plv"]}
    variants.update({f"phase_{v:g}": {"phase_error_deg": v} for v in SENSITIVITY["phase_error_deg"]})
    variants.update({"window_3s": None, "window_8s": None})
    base = conf_runs["muscle_working"].to_numpy(int)
    for name, thr in variants.items():
        lab = reclassify_frame(conf_runs, thr or {}, win="3s" if name == "window_3s" else "8s" if name == "window_8s" else None)
        rows.append({"variant": name, "n": int(len(lab)), "k": int(lab.sum()), "n_changed_vs_primary": int((lab != base).sum())})
    sens = pd.DataFrame(rows)
    sens.to_csv(run / "06_statistics" / "threshold_sensitivity.csv", index=False)

    reps = pick_reps(conf, all12)
    write_json(run / "06_statistics" / "representative_points.json", {"points": [{"i_flex": a, "i_ext": b, "role": lab} for a, b, lab in reps]})
    long_jobs = [("long30", a, b, SEED0["long"] + k, DT_MS, 30_000.0, str(run), 1) for a, b, _ in reps for k in range(12)]
    if long_jobs:
        ldf = incremental_jobs(long_jobs, job_long, run / "raw" / "long30_runs.csv", n_jobs, ("i_flex", "i_ext", "noise_seed"), key_pos=(1, 2, 3), chunk=24)
        lrows = []
        for (i_f, i_e), g in ldf.groupby(["i_flex", "i_ext"]):
            d = (g["late_working"] - g["early_working"]).to_numpy(float)
            m, lo, hi = paired_bootstrap_ci(d)
            lrows.append({"i_flex": i_f, "i_ext": i_e, "n": len(g), "dP_late_minus_early": m, "dP_ci_low": lo, "dP_ci_high": hi})
        pd.DataFrame(lrows).to_csv(run / "06_statistics" / "long30_early_late.csv", index=False)

    dt_jobs = []
    for a, b, _ in reps:
        for dtt in (0.025, 0.0125):
            for k in range(12):
                dt_jobs.append(("dtcheck", a, b, SEED0["dt"] + k, dtt, STATIC_MS, str(run), 1))
    dtdf = incremental_jobs(dt_jobs, job, run / "raw" / "dt_check_runs.csv", n_jobs, ("i_flex", "i_ext", "noise_seed", "dt_ms"), key_pos=(1, 2, 3, 4), chunk=48)
    cmp = []
    for (i_f, i_e), g in dtdf.groupby(["i_flex", "i_ext"]):
        aa = g[np.isclose(g["dt_ms"], 0.0125)].set_index("noise_seed")
        bb = g[np.isclose(g["dt_ms"], 0.025)].set_index("noise_seed")
        idx = aa.index.intersection(bb.index)
        if not len(idx):
            continue
        dP = float(bb.loc[idx, "muscle_working"].mean() - aa.loc[idx, "muscle_working"].mean())
        row = {
            "i_flex": i_f, "i_ext": i_e, "n": len(idx), "dP": dP,
            "dFreq": float(bb.loc[idx, "freq_hz"].median() - aa.loc[idx, "freq_hz"].median()),
            "dPLV": float(bb.loc[idx, "plv"].median() - aa.loc[idx, "plv"].median()),
            "dPhase": float(bb.loc[idx, "phase_error_deg"].median() - aa.loc[idx, "phase_error_deg"].median()),
            "dAmp": float(bb.loc[idx, "amp_flex"].median() - aa.loc[idx, "amp_flex"].median()),
        }
        row["pass"] = bool(abs(row["dP"]) < PRACTICAL["p"] and (not np.isfinite(row["dFreq"]) or abs(row["dFreq"]) < PRACTICAL["freq_hz"]))
        cmp.append(row)
    cmpdf = pd.DataFrame(cmp)
    cmpdf.to_csv(run / "04_numerics" / "dt_check.csv", index=False)
    write_json(run / "04_numerics" / "dt_check.json", {"all_pass": bool(len(cmpdf) and cmpdf["pass"].all()), "rows": cmpdf.to_dict(orient="records")})
    if len(cmpdf) and not bool(cmpdf["pass"].all()):
        log_deviation(run, "Граница/показатели зависят от dt на части представительских точек; сильные выводы ограничены. См. 04_numerics/dt_check.csv")
        fail = cmpdf[~cmpdf["pass"]]
        rjobs = [("dt_reconfirm", float(r.i_flex), float(r.i_ext), SEED0["dt_reconfirm"] + k, 0.0125, STATIC_MS, str(run), 1) for r in fail.itertuples() for k in range(60)]
        if rjobs:
            incremental_jobs(rjobs, job, run / "raw" / "dt_reconfirm_0125.csv", n_jobs, ("i_flex", "i_ext", "noise_seed", "dt_ms"), key_pos=(1, 2, 3, 4), chunk=72)
    (run / "06_statistics" / "sensitivity.md").write_text("# Чувствительность и dt\n\n" + md_table(sens, ".3g") + "\n\n" + md_table(cmpdf, ".3g") + "\n", encoding="utf-8")
    append_log(run, f"s05: sensitivity variants={len(sens)}; dt all_pass={bool(len(cmpdf) and cmpdf['pass'].all())}; reps={reps}")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
