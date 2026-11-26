"""dt check for endpoint (42,42) at σ=(1.8,1.8), n=200. Reuse (36,36) relative only if noise law matches."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import (
    DT_FACT_LIMIT, N_DT_FIX42, SEED_DT_FIX42, SIGMA_FIX, STATIC_MS, TOL, append_log,
    incremental_jobs, n_jobs_for_dt, write_json,
)
from experiment.article1_g_closeout.s00_setup import current_run
from experiment.article1_g_closeout.stats import dt_compare_split
from experiment.article1_g_final.classify import reclassify_frame
from experiment.article1_g_final.jobs import job_static

KEYS = ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms", "noise_mode")


def _pt(df, a, b, dt, sf, se):
    g = df[np.isclose(df.i_flex, a) & np.isclose(df.i_ext, b) & np.isclose(df.dt_ms, dt)]
    if "noise_sigma_flex" in g.columns:
        g = g[np.isclose(g.noise_sigma_flex, sf) & np.isclose(g.noise_sigma_ext, se)]
    if "noise_mode" in g.columns:
        g = g[g.noise_mode.astype(str) == "absolute"]
    return g


def main(n_jobs: int | None = None) -> dict:
    run = current_run()
    sf, se = SIGMA_FIX
    jobs = []
    for dt in (0.0125, 0.00625):
        for k in range(N_DT_FIX42):
            jobs.append((f"fixsig42_dt{dt:g}", 42.0, 42.0, SEED_DT_FIX42 + k, dt, STATIC_MS,
                         str(run), 1, "absolute", sf, se))
    parts = []
    by_dt = {}
    for j in jobs:
        by_dt.setdefault(j[4], []).append(j)
    for dt, js in by_dt.items():
        nj = n_jobs_for_dt(dt, n_jobs)
        append_log(run, f"s03b: (42,42) σ=(1.8,1.8) dt={dt} jobs={len(js)} n_jobs={nj}")
        parts.append(incremental_jobs(js, job_static, run / "raw" / f"dt_fixsig42_{dt}.csv",
                                      nj, KEYS, key_pos=(0, 1, 2, 3, 4, 8),
                                      chunk=24 if dt > 0.007 else 12))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(df):
        df = reclassify_frame(df)
        df.to_csv(run / "raw" / "dt_fixsig42_runs.csv", index=False)

    aa, bb = _pt(df, 42.0, 42.0, 0.0125, sf, se), _pt(df, 42.0, 42.0, 0.00625, sf, se)
    res = dt_compare_split(aa, bb, rest=False) if len(aa) >= 8 and len(bb) >= 8 else {
        "overall": "not_tested", "continuous_status": "not_tested", "class_share_status": "not_tested",
        "rest_class_status": "N/A", "rows": [],
    }
    recs = [{
        "i_flex": 42.0, "i_ext": 42.0, "noise_sigma_flex": sf, "noise_sigma_ext": se,
        "noise_mode": "absolute", "dt_coarse": 0.0125, "dt_fine": 0.00625,
        "n_coarse": int(len(aa)), "n_fine": int(len(bb)),
        "overall": res["overall"], "continuous_status": res["continuous_status"],
        "class_share_status": res["class_share_status"], "rest_class_status": res["rest_class_status"],
        "claim_allowed": res["overall"] == "pass",
    }]
    detail = [{**r, "i_flex": 42.0, "i_ext": 42.0, "dt_coarse": 0.0125, "dt_fine": 0.00625,
               "noise_mode": "absolute"} for r in res.get("rows", [])]

    if res["overall"] != "pass":
        finer = []
        for k in range(N_DT_FIX42):
            finer.append((f"fixsig42_dt{DT_FACT_LIMIT:g}", 42.0, 42.0, SEED_DT_FIX42 + k,
                          DT_FACT_LIMIT, STATIC_MS, str(run), 1, "absolute", sf, se))
        nj = n_jobs_for_dt(DT_FACT_LIMIT, n_jobs)
        append_log(run, f"s03b: finer {DT_FACT_LIMIT} jobs={len(finer)} n_jobs={nj}")
        fine_df = incremental_jobs(finer, job_static, run / "raw" / f"dt_fixsig42_{DT_FACT_LIMIT}.csv",
                                   nj, KEYS, key_pos=(0, 1, 2, 3, 4, 8), chunk=12)
        fine_df = reclassify_frame(fine_df)
        df = pd.concat([df, fine_df], ignore_index=True)
        bb2 = _pt(df, 42.0, 42.0, DT_FACT_LIMIT, sf, se)
        aa2 = _pt(df, 42.0, 42.0, 0.00625, sf, se)
        res2 = dt_compare_split(aa2, bb2, rest=False) if len(aa2) >= 8 and len(bb2) >= 8 else {
            "overall": "not_tested", "continuous_status": "not_tested", "class_share_status": "not_tested",
            "rest_class_status": "N/A", "rows": [],
        }
        recs.append({
            "i_flex": 42.0, "i_ext": 42.0, "noise_sigma_flex": sf, "noise_sigma_ext": se,
            "noise_mode": "absolute", "dt_coarse": 0.00625, "dt_fine": DT_FACT_LIMIT,
            "n_coarse": int(len(aa2)), "n_fine": int(len(bb2)),
            "overall": res2["overall"], "continuous_status": res2["continuous_status"],
            "class_share_status": res2["class_share_status"], "rest_class_status": res2["rest_class_status"],
            "claim_allowed": res2["overall"] == "pass",
        })
        detail.extend([{**r, "i_flex": 42.0, "i_ext": 42.0, "dt_coarse": 0.00625,
                        "dt_fine": DT_FACT_LIMIT, "noise_mode": "absolute"} for r in res2.get("rows", [])])
        production_ok = False
        finer_ok = res2["overall"] == "pass"
    else:
        production_ok = True
        finer_ok = None

    # (36,36) relative at I=36 is σ=0.05*36=1.8 with the same √(DT_REF/dt) scale as absolute 1.8
    ch = pd.read_csv(run / "04_numerics" / "dt_choice.csv") if (run / "04_numerics" / "dt_choice.csv").exists() else pd.DataFrame()
    r36 = ch[np.isclose(ch.i_flex, 36) & np.isclose(ch.i_ext, 36) & (ch.noise_mode.astype(str) == "relative")] if len(ch) else pd.DataFrame()
    reuse_36 = {
        "cell": "(36,36)",
        "reuse_allowed": bool(len(r36)),
        "reason": (
            "Relative noise at |I|=36 is σ=0.05·max(|I|,1)=(1.8,1.8) before the same "
            "scheme scale √(DT_REF/dt) with DT_REF=0.1 ms that absolute σ=(1.8,1.8) uses. "
            "Previous relative (36,36) 0.0125 vs 0.00625 is therefore the matching noise law."
        ),
        "continuous_status": (str(r36.iloc[0]["continuous_status"]) if len(r36) else "missing"),
        "class_share_status": (str(r36.iloc[0]["class_share_status"]) if len(r36) else "missing"),
        "overall": (str(r36.iloc[0]["overall"]) if len(r36) else "missing"),
    }

    cmp = pd.DataFrame(recs)
    cmp.to_csv(run / "04_numerics" / "dt_fixsig42.csv", index=False)
    pd.DataFrame(detail).to_csv(run / "04_numerics" / "dt_fixsig42_detail.csv", index=False)

    # append to existing comparisons
    old = pd.read_csv(run / "04_numerics" / "dt_comparisons.csv") if (run / "04_numerics" / "dt_comparisons.csv").exists() else pd.DataFrame()
    merged = pd.concat([old, cmp], ignore_index=True, sort=False) if len(old) else cmp
    merged.to_csv(run / "04_numerics" / "dt_comparisons.csv", index=False)
    if len(ch):
        add = {
            "i_flex": 42.0, "i_ext": 42.0, "noise_mode": "absolute",
            "noise_sigma_flex": sf, "noise_sigma_ext": se,
            "continuous_status": recs[0]["continuous_status"],
            "class_share_status": recs[0]["class_share_status"],
            "rest_class_status": recs[0]["rest_class_status"],
            "overall": recs[0]["overall"],
            "dt_pair": "0.0125_vs_0.00625",
            "rest_class_ok": "N/A",
            "exclude_reason": "" if recs[0]["overall"] == "pass" else "CI of difference not inside TOL at production pair",
        }
        ch = pd.concat([ch, pd.DataFrame([add])], ignore_index=True)
        ch.to_csv(run / "04_numerics" / "dt_choice.csv", index=False)

    verdict = {
        "endpoint": [42.0, 42.0], "sigma": [sf, se], "n_per_dt": N_DT_FIX42,
        "production_0.0125_vs_0.00625": recs[0],
        "finer_0.00625_vs_0.003125": recs[1] if len(recs) > 1 else None,
        "production_pass": production_ok,
        "current_only_numerically_confirmed_at_production_dt": bool(production_ok),
        "note_if_fail": (
            "" if production_ok else
            "Do not claim a numerically confirmed current-only effect at the production step; "
            "fixed-σ 36↔42 remains an observed contrast whose dt status is in dt_fixsig42.csv."
        ),
        "reuse_36_36_relative": reuse_36,
        "tol": TOL,
        "ci_are_descriptive": True,
    }
    write_json(run / "04_numerics" / "dt_fixsig42.json", verdict)
    append_log(run, f"s03b: (42,42) σ=1.8 overall={recs[0]['overall']} n={len(aa)}/{len(bb)}")
    return verdict


if __name__ == "__main__":
    main(12)
