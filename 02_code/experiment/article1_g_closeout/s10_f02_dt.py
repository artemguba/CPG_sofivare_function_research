"""dt 0.0125 vs 0.00625, n=200, relative noise, for F02 points lacking a check."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import (
    F02_DT_POINTS, N_DT_F02, SEED_DT_F02, STATIC_MS, TOL, append_log, incremental_jobs,
    n_jobs_for_dt, write_json,
)
from experiment.article1_g_closeout.s00_setup import current_run
from experiment.article1_g_closeout.stats import dt_compare_split
from experiment.article1_g_final.classify import reclassify_frame
from experiment.article1_g_final.common import rel_sigma
from experiment.article1_g_final.jobs import job_static
from experiment.article1_g_final.stats import mean_diff_ci, status_ci
from experiment.article1_muscle.common import newcombe_diff_ci

KEYS = ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms", "noise_mode")
ATLAS = ("inactive", "unilateral", "irregular", "high_overlap", "antiphase_peaks", "shifted_peaks")
CONT = (
    ("freq_hz", "freq", TOL["freq_hz"]),
    ("C", "C", TOL["C"]),
    ("phase_error_peaks_deg", "peak_err", TOL["phase_error_deg"]),
    ("pulse_width_flex_ms", "wflex", TOL["width_ms"]),
    ("pulse_width_ext_ms", "wext", TOL["width_ms"]),
)


def seed_plan() -> dict:
    plan = {"n_per_dt": N_DT_F02, "dt_ms": [0.0125, 0.00625], "noise": "relative",
            "law": "sigma_i = 0.05*max(|J_i|,1)*sqrt(0.1/dt)", "SEED0": SEED_DT_F02,
            "note": "New seeds, not mixed with prior dt runs. Same seed used at both dts for a given (J,k).",
            "points": []}
    for k, j in enumerate(F02_DT_POINTS):
        lo, hi = SEED_DT_F02 + k * N_DT_F02, SEED_DT_F02 + (k + 1) * N_DT_F02 - 1
        sf, se = rel_sigma(j, j)
        plan["points"].append({"i_flex": j, "i_ext": j, "seed_lo": lo, "seed_hi": hi, "n": N_DT_F02,
                               "sigma_flex_base": sf, "sigma_ext_base": se})
    return plan


def _pt(df, a, dt):
    return df[np.isclose(df.i_flex, a) & np.isclose(df.i_ext, a) & np.isclose(df.dt_ms, dt)
              & (df.noise_mode.astype(str) == "relative")]


def main(n_jobs: int | None = None) -> dict:
    run = current_run()
    plan = seed_plan()
    write_json(run / "04_numerics" / "dt_f02_seed_plan.json", plan)
    (run / "04_numerics" / "dt_f02_seed_plan.md").write_text(
        "# F02 dt seed plan (written before jobs)\n\n"
        + "\n".join(f"- J=({p['i_flex']:g},{p['i_ext']:g}) seeds {p['seed_lo']}–{p['seed_hi']} "
                    f"σ_base=({p['sigma_flex_base']:g},{p['sigma_ext_base']:g})" for p in plan["points"])
        + "\nRelative noise, dt 0.0125 and 0.00625 ms, n=200. Not mixed with older dt seeds.\n",
        encoding="utf-8",
    )
    jobs = []
    for k, j in enumerate(F02_DT_POINTS):
        for dt in (0.0125, 0.00625):
            for i in range(N_DT_F02):
                seed = SEED_DT_F02 + k * N_DT_F02 + i
                jobs.append((f"dt_f02_J{j:g}_dt{dt:g}", j, j, seed, dt, STATIC_MS, str(run), 1,
                             "relative", -1.0, -1.0))
    by_dt = {}
    for j in jobs:
        by_dt.setdefault(j[4], []).append(j)
    parts = []
    for dt, js in by_dt.items():
        nj = n_jobs_for_dt(dt, n_jobs)
        append_log(run, f"s10: F02 dt={dt} jobs={len(js)} n_jobs={nj}")
        parts.append(incremental_jobs(js, job_static, run / "raw" / f"dt_f02_{dt}.csv",
                                      nj, KEYS, key_pos=(0, 1, 2, 3, 4, 8),
                                      chunk=24 if dt > 0.007 else 12))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(df):
        df = reclassify_frame(df)
        df["noise_law"] = "relative_0.05_maxabsI_1_times_sqrt_0.1_over_dt"
        df.to_csv(run / "04_numerics" / "dt_f02_runs.csv", index=False)

    ci_rows, st_rows = [], []
    for j in F02_DT_POINTS:
        aa, bb = _pt(df, j, 0.0125), _pt(df, j, 0.00625)
        sf, se = rel_sigma(j, j)
        n_a, n_b = int(len(aa)), int(len(bb))
        if n_a < 8 or n_b < 8:
            st_rows.append({"i_flex": j, "i_ext": j, "noise_mode": "relative",
                            "sigma_flex_base": sf, "sigma_ext_base": se,
                            "dt_coarse": 0.0125, "dt_fine": 0.00625, "n_coarse": n_a, "n_fine": n_b,
                            "continuous_status": "UNDEFINED", "class_share_status": "UNDEFINED",
                            "overall": "UNDEFINED", "reason": "insufficient finite runs"})
            continue
        res = dt_compare_split(aa, bb, rest=False)
        cont = str(res["continuous_status"]).upper().replace("PASS", "pass").replace("FAIL", "fail")
        clas = str(res["class_share_status"]).upper().replace("PASS", "pass").replace("FAIL", "fail")
        # map undefined
        if str(res["continuous_status"]) in ("undefined", "not_defined"):
            cont = "UNDEFINED"
        if str(res["class_share_status"]) in ("undefined", "not_defined"):
            clas = "UNDEFINED"
        overall = "pass" if (cont == "pass" and clas == "pass") else (
            "UNDEFINED" if "UNDEFINED" in (cont, clas) and "fail" not in (cont, clas) else "fail"
        )
        for col, name, tol in CONT:
            d, lo, hi = mean_diff_ci(aa[col], bb[col])
            st = status_ci(lo, hi, tol) if np.isfinite(lo) else "UNDEFINED"
            if st in ("undefined", "not_defined"):
                st = "UNDEFINED"
            ci_rows.append({"i_flex": j, "i_ext": j, "noise_mode": "relative",
                            "sigma_flex_base": sf, "sigma_ext_base": se,
                            "dt_coarse": 0.0125, "dt_fine": 0.00625, "n_coarse": n_a, "n_fine": n_b,
                            "family": "continuous", "metric": name, "diff": d, "lo": lo, "hi": hi,
                            "tol": tol, "status": st if st != "undefined" else "UNDEFINED",
                            "seed_lo": SEED_DT_F02 + list(F02_DT_POINTS).index(j) * N_DT_F02,
                            "seed_hi": SEED_DT_F02 + (list(F02_DT_POINTS).index(j) + 1) * N_DT_F02 - 1})
        for kind in ATLAS:
            k1, k2 = int((aa.atlas_type == kind).sum()), int((bb.atlas_type == kind).sum())
            d, lo, hi = newcombe_diff_ci(k1, n_a, k2, n_b)
            st = status_ci(lo, hi, TOL["p"])
            if st in ("undefined", "not_defined"):
                st = "UNDEFINED"
            ci_rows.append({"i_flex": j, "i_ext": j, "noise_mode": "relative",
                            "sigma_flex_base": sf, "sigma_ext_base": se,
                            "dt_coarse": 0.0125, "dt_fine": 0.00625, "n_coarse": n_a, "n_fine": n_b,
                            "family": "class_share", "metric": f"p_{kind}", "diff": d, "lo": lo, "hi": hi,
                            "tol": TOL["p"], "status": st if st != "undefined" else "UNDEFINED",
                            "seed_lo": SEED_DT_F02 + list(F02_DT_POINTS).index(j) * N_DT_F02,
                            "seed_hi": SEED_DT_F02 + (list(F02_DT_POINTS).index(j) + 1) * N_DT_F02 - 1})
        st_rows.append({"i_flex": j, "i_ext": j, "noise_mode": "relative",
                        "sigma_flex_base": sf, "sigma_ext_base": se,
                        "dt_coarse": 0.0125, "dt_fine": 0.00625, "n_coarse": n_a, "n_fine": n_b,
                        "continuous_status": cont, "class_share_status": clas, "overall": overall,
                        "reason": "" if overall == "pass" else "CI of difference not inside frozen TOL (or UNDEFINED)",
                        "seed_lo": SEED_DT_F02 + list(F02_DT_POINTS).index(j) * N_DT_F02,
                        "seed_hi": SEED_DT_F02 + (list(F02_DT_POINTS).index(j) + 1) * N_DT_F02 - 1,
                        "note": "finer-dt pair is not used to back-confirm a failed production pair"})
    pd.DataFrame(ci_rows).to_csv(run / "04_numerics" / "dt_f02_metric_ci.csv", index=False)
    pd.DataFrame(st_rows).to_csv(run / "04_numerics" / "dt_f02_status.csv", index=False)
    write_json(run / "04_numerics" / "dt_f02_summary.json", {
        "n_points": len(st_rows), "n_pass": int(sum(s["overall"] == "pass" for s in st_rows)),
        "n_fail": int(sum(s["overall"] == "fail" for s in st_rows)),
        "n_undefined": int(sum(s["overall"] == "UNDEFINED" for s in st_rows)),
        "tol": TOL,
    })
    append_log(run, f"s10: F02 status n={len(st_rows)}")
    return {"n": len(st_rows)}


if __name__ == "__main__":
    main(12)
