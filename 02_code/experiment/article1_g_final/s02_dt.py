"""dt n=200; CI of difference must lie in frozen tolerances."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_final.common import (
    DT_MS_CAND, DT_MS_FINER, DT_POINTS, N_DT, SEED_DT0, STATIC_MS,
    append_log, incremental_jobs, log_deviation, n_jobs_for_dt, write_json,
)
from experiment.article1_g_final.jobs import job_static
from experiment.article1_g_final.s00_setup import current_run
from experiment.article1_g_final.stats import dt_compare

KEYS = ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms", "noise_mode")


def _jobs(dt, n, seed0):
    return [("dt", a, b, seed0 + k, dt, STATIC_MS, None, 0, "relative", -1.0, -1.0)
            for a, b in DT_POINTS for k in range(n)]


def main(n_jobs: int | None = None) -> None:
    run = current_run()
    parts = []
    for dt in DT_MS_CAND:
        nj = n_jobs_for_dt(dt, n_jobs)
        jobs = [(*j[:6], str(run), *j[7:]) for j in _jobs(dt, N_DT, SEED_DT0)]
        append_log(run, f"s02: dt={dt} jobs={len(jobs)} n_jobs={nj}")
        parts.append(incremental_jobs(jobs, job_static, run / "raw" / f"dt_{dt}.csv", nj, KEYS,
                                     key_pos=(0, 1, 2, 3, 4, 8), chunk=40 if dt > 0.007 else 24))
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(run / "raw" / "dt_runs.csv", index=False)
    cmp_rows = []
    per = {}
    pairs = [(0.025, 0.0125), (0.0125, 0.00625)]
    for coarse, fine in pairs:
        for a, b in DT_POINTS:
            aa = df[np.isclose(df.i_flex, a) & np.isclose(df.i_ext, b) & np.isclose(df.dt_ms, coarse)]
            bb = df[np.isclose(df.i_flex, a) & np.isclose(df.i_ext, b) & np.isclose(df.dt_ms, fine)]
            res = dt_compare(aa, bb)
            rec = {"i_flex": a, "i_ext": b, "dt_coarse": coarse, "dt_fine": fine, "overall": res["overall"]}
            cmp_rows.append(rec)
            per.setdefault(f"({a:g},{b:g})", {})[f"{coarse}_vs_{fine}"] = res["overall"]
            pd.DataFrame(res["rows"]).assign(i_flex=a, i_ext=b, dt_coarse=coarse, dt_fine=fine).to_csv(
                run / "04_numerics" / f"dt_detail_{a:g}_{b:g}_{coarse}_{fine}.csv", index=False)
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(run / "04_numerics" / "dt_convergence.csv", index=False)
    need_finer = []
    for a, b in DT_POINTS:
        st = per.get(f"({a:g},{b:g})", {}).get("0.0125_vs_0.00625", "undefined")
        if st != "pass":
            need_finer.append((a, b))
    if need_finer:
        nj = n_jobs_for_dt(DT_MS_FINER, n_jobs)
        jobs = [("dt", a, b, SEED_DT0 + k, DT_MS_FINER, STATIC_MS, str(run), 0, "relative", -1.0, -1.0)
                for a, b in need_finer for k in range(N_DT)]
        append_log(run, f"s02: finer dt={DT_MS_FINER} points={len(need_finer)} jobs={len(jobs)}")
        extra = incremental_jobs(jobs, job_static, run / "raw" / f"dt_{DT_MS_FINER}.csv", nj, KEYS,
                                 key_pos=(0, 1, 2, 3, 4, 8), chunk=18)
        df = pd.concat([df, extra], ignore_index=True)
        for a, b in need_finer:
            aa = df[np.isclose(df.i_flex, a) & np.isclose(df.i_ext, b) & np.isclose(df.dt_ms, 0.00625)]
            bb = extra[np.isclose(extra.i_flex, a) & np.isclose(extra.i_ext, b)] if len(extra) else extra
            res = dt_compare(aa, bb)
            per[f"({a:g},{b:g})"]["0.00625_vs_0.003125"] = res["overall"]
            cmp_rows.append({"i_flex": a, "i_ext": b, "dt_coarse": 0.00625, "dt_fine": DT_MS_FINER, "overall": res["overall"]})
        pd.DataFrame(cmp_rows).to_csv(run / "04_numerics" / "dt_convergence.csv", index=False)

    def ok025(pt):
        return per.get(pt, {}).get("0.025_vs_0.0125") == "pass"

    def ok0125(pt):
        return per.get(pt, {}).get("0.0125_vs_0.00625") == "pass"

    labels = [f"({a:g},{b:g})" for a, b in DT_POINTS]
    if all(ok025(p) for p in labels):
        dt_main, reason = 0.025, "all_required_pass_025_vs_0125"
    elif all(ok0125(p) for p in labels):
        dt_main, reason = 0.0125, "all_required_pass_0125_vs_00625"
    else:
        dt_main, reason = 0.0125, "not_all_pass; production 0.0125 with exclusions"
        log_deviation(run, "dt: not all required points pass; exclusions in dt_choice.json")
    excluded = [p for p in labels if not ok0125(p) and not ok025(p)]
    write_json(run / "06_statistics" / "dt_choice.json", {
        "dt_main_ms": dt_main, "reason": reason, "per_point": per, "excluded_from_boundary": excluded,
        "n_per_cell": N_DT, "rule": "entire 95% CI of difference inside frozen TOL",
    })
    append_log(run, f"s02: dt_main={dt_main} excluded={excluded}")


if __name__ == "__main__":
    main()
