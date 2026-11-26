"""dt statuses per metric; four new factorial current×noise comparisons n=200."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import (
    DT_FACT_LIMIT, FACT_DT_CELLS, N_DT, SEED_DT_FACT0, SRC_RUN, STATIC_MS, TOL,
    append_log, incremental_jobs, log_deviation, n_jobs_for_dt, write_json,
)
from experiment.article1_g_closeout.s00_setup import current_run
from experiment.article1_g_closeout.stats import dt_compare_split
from experiment.article1_g_final.classify import reclassify_frame
from experiment.article1_g_final.jobs import job_static

KEYS = ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms", "noise_mode")


def _pt(df, a, b, dt, sf=None, se=None):
    g = df[np.isclose(df.i_flex, a) & np.isclose(df.i_ext, b) & np.isclose(df.dt_ms, dt)]
    if sf is not None and "noise_sigma_flex" in g.columns:
        g = g[np.isclose(g.noise_sigma_flex, sf) & np.isclose(g.noise_sigma_ext, se)]
    return g


def main(n_jobs: int | None = None) -> None:
    run = current_run()
    parts = []
    for name in ("dt_runs.csv", "dt_0.003125.csv", "dt_0.0015625.csv"):
        p = SRC_RUN / "raw" / name
        if p.exists():
            parts.append(pd.read_csv(p, low_memory=False))
    for name in ("dt_diag_0.0125.csv", "dt_diag_0.00625.csv", "dt_diag_0.003125.csv"):
        p = SRC_RUN / "raw" / name
        if p.exists():
            parts.append(pd.read_csv(p, low_memory=False))
        p2 = run / "raw" / name
        if p2.exists():
            parts.append(pd.read_csv(p2, low_memory=False))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(df):
        keys = [c for c in KEYS if c in df.columns]
        df = df.drop_duplicates(subset=keys, keep="last")
        df = reclassify_frame(df)

    # new factorial dt cells
    jobs = []
    for stage, a, b, sf, se in FACT_DT_CELLS:
        for dt in (0.0125, 0.00625):
            for k in range(N_DT):
                jobs.append((f"{stage}_dt{dt:g}", a, b, SEED_DT_FACT0 + k, dt, STATIC_MS, str(run), 1,
                             "absolute", sf, se))
    extra_parts = []
    by_dt = {}
    for j in jobs:
        by_dt.setdefault(j[4], []).append(j)
    for dt, js in by_dt.items():
        nj = n_jobs_for_dt(dt, n_jobs)
        append_log(run, f"s03: fact-dt dt={dt} jobs={len(js)} n_jobs={nj}")
        extra_parts.append(incremental_jobs(js, job_static, run / "raw" / f"dt_fact_{dt}.csv",
                                             nj, KEYS, key_pos=(0, 1, 2, 3, 4, 8),
                                             chunk=24 if dt > 0.007 else 12))
    extra = pd.concat(extra_parts, ignore_index=True) if extra_parts else pd.DataFrame()
    if len(extra):
        extra = reclassify_frame(extra)
        df = pd.concat([df, extra], ignore_index=True) if len(df) else extra

    cmp_rows, detail = [], []
    # relative-noise map points (including 38-41, 0,0)
    rel_pts = [
        (36, 36, False), (38, 38, False), (39, 39, False), (40, 40, False), (41, 41, False),
        (42, 42, False), (20, 20, False), (0, 0, True), (120, 120, False), (50, 190, False), (190, 50, False),
    ]
    pairs = [(0.025, 0.0125), (0.0125, 0.00625), (0.00625, 0.003125), (0.003125, 0.0015625)]
    for a, b, rest in rel_pts:
        for coarse, fine in pairs:
            aa, bb = _pt(df, a, b, coarse), _pt(df, a, b, fine)
            if len(aa) < 8 or len(bb) < 8:
                continue
            res = dt_compare_split(aa, bb, rest=rest)
            rec = {"i_flex": a, "i_ext": b, "noise_sigma_flex": np.nan, "noise_sigma_ext": np.nan,
                   "noise_mode": "relative", "dt_coarse": coarse, "dt_fine": fine,
                   "n_coarse": len(aa), "n_fine": len(bb), **{k: res[k] for k in
                   ("overall", "continuous_status", "class_share_status", "rest_class_status")}}
            cmp_rows.append(rec)
            for r in res["rows"]:
                detail.append({**r, **{k: rec[k] for k in ("i_flex", "i_ext", "dt_coarse", "dt_fine", "noise_mode")}})

    # factorial absolute-sigma cells; finer if needed
    finer_jobs = []
    for stage, a, b, sf, se in FACT_DT_CELLS:
        aa, bb = _pt(df, a, b, 0.0125, sf, se), _pt(df, a, b, 0.00625, sf, se)
        if len(aa) < 8 or len(bb) < 8:
            continue
        res = dt_compare_split(aa, bb, rest=False)
        rec = {"i_flex": a, "i_ext": b, "noise_sigma_flex": sf, "noise_sigma_ext": se,
               "noise_mode": "absolute", "dt_coarse": 0.0125, "dt_fine": 0.00625,
               "n_coarse": len(aa), "n_fine": len(bb), "stage": stage,
               **{k: res[k] for k in ("overall", "continuous_status", "class_share_status", "rest_class_status")}}
        cmp_rows.append(rec)
        for r in res["rows"]:
            detail.append({**r, **{k: rec[k] for k in ("i_flex", "i_ext", "dt_coarse", "dt_fine", "noise_mode")}})
        if res["overall"] != "pass":
            for k in range(N_DT):
                finer_jobs.append((f"{stage}_dt{DT_FACT_LIMIT:g}", a, b, SEED_DT_FACT0 + k, DT_FACT_LIMIT, STATIC_MS, str(run), 1,
                                   "absolute", sf, se))
    if finer_jobs:
        nj = n_jobs_for_dt(DT_FACT_LIMIT, n_jobs)
        append_log(run, f"s03: fact-dt finer {DT_FACT_LIMIT} jobs={len(finer_jobs)}")
        fine_df = incremental_jobs(finer_jobs, job_static, run / "raw" / f"dt_fact_{DT_FACT_LIMIT}.csv",
                                   nj, KEYS, key_pos=(0, 1, 2, 3, 4, 8), chunk=12)
        fine_df = reclassify_frame(fine_df)
        df = pd.concat([df, fine_df], ignore_index=True)
        for stage, a, b, sf, se in FACT_DT_CELLS:
            aa, bb = _pt(df, a, b, 0.00625, sf, se), _pt(df, a, b, DT_FACT_LIMIT, sf, se)
            if len(aa) < 8 or len(bb) < 8:
                continue
            res = dt_compare_split(aa, bb, rest=False)
            rec = {"i_flex": a, "i_ext": b, "noise_sigma_flex": sf, "noise_sigma_ext": se,
                   "noise_mode": "absolute", "dt_coarse": 0.00625, "dt_fine": DT_FACT_LIMIT,
                   "n_coarse": len(aa), "n_fine": len(bb), "stage": stage,
                   **{k: res[k] for k in ("overall", "continuous_status", "class_share_status", "rest_class_status")}}
            cmp_rows.append(rec)
            for r in res["rows"]:
                detail.append({**r, **{k: rec[k] for k in ("i_flex", "i_ext", "dt_coarse", "dt_fine", "noise_mode")}})

    if len(df):
        df.to_csv(run / "05_processed" / "dt_runs.csv", index=False)
        df.to_csv(run / "raw" / "dt_runs.csv", index=False)
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(run / "04_numerics" / "dt_comparisons.csv", index=False)
    pd.DataFrame(detail).to_csv(run / "04_numerics" / "dt_comparisons_detail.csv", index=False)

    choice = []
    for key, g in cmp.groupby(["i_flex", "i_ext", "noise_mode", "noise_sigma_flex", "noise_sigma_ext"], dropna=False):
        prod = g[np.isclose(g.dt_coarse, 0.0125) & np.isclose(g.dt_fine, 0.00625)]
        row = {"i_flex": key[0], "i_ext": key[1], "noise_mode": key[2],
               "noise_sigma_flex": key[3], "noise_sigma_ext": key[4]}
        if len(prod):
            p = prod.iloc[0]
            row.update({"continuous_status": p["continuous_status"], "class_share_status": p["class_share_status"],
                        "rest_class_status": p["rest_class_status"], "overall": p["overall"],
                        "dt_pair": "0.0125_vs_0.00625"})
        else:
            row.update({"overall": "not_tested", "reason": "no_0125_vs_00625"})
        # special (40,40) ultra
        u = g[np.isclose(g.dt_coarse, 0.003125) & np.isclose(g.dt_fine, 0.0015625)]
        if len(u):
            uu = u.iloc[0]
            row["ultra_continuous"] = uu["continuous_status"]
            row["ultra_class_share"] = uu["class_share_status"]
            row["note_40"] = "continuous pass / class shares fail at 0.003125 vs 0.0015625; not 'converged'"
        rest_ok = str(row.get("rest_class_status")) == "pass" and np.isclose(key[0], 0) and np.isclose(key[1], 0)
        if rest_ok:
            row["rest_class_ok"] = True
            row["overall"] = "pass_rest"
            row["exclude_reason"] = ""
        elif row.get("overall") == "pass":
            row["rest_class_ok"] = "N/A"
            row["exclude_reason"] = ""
        else:
            row["rest_class_ok"] = False if np.isclose(key[0], 0) else "N/A"
            row["exclude_reason"] = "CI of difference not inside TOL on production pair or finer limit"
        if np.isclose(key[0], key[1]) and 37.5 <= key[0] <= 41.5:
            row["boundary_claim"] = "forbidden_exact_boundary"
        choice.append(row)
    ch = pd.DataFrame(choice)
    ch.to_csv(run / "04_numerics" / "dt_choice.csv", index=False)
    excl = ch[(ch["overall"] != "pass") & (ch["overall"] != "pass_rest")]
    write_json(run / "06_statistics" / "dt_choice.json", {
        "dt_main_ms": 0.0125,
        "tol": TOL,
        "excluded": excl[["i_flex", "i_ext", "noise_mode", "overall"]].to_dict("records") if len(excl) else [],
        "rule": "entire 95% CI of difference inside TOL; continuous and class shares reported separately",
        "n_per_cell": N_DT,
    })
    append_log(run, f"s03: dt comparisons={len(cmp)}")


if __name__ == "__main__":
    main()
