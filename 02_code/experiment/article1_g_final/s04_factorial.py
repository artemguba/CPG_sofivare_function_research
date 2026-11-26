"""2x2 current vs noise at high-I states. n=100. Extra: off and sigma=0.05."""
from __future__ import annotations

import json

import pandas as pd

from experiment.article1_g_final.common import (
    N_FACT, N_SENS, SEED_FACT0, SIGMA_120, SIGMA_190_50, SIGMA_50_190, STATIC_MS,
    append_log, incremental_jobs, n_jobs_for_dt,
)
from experiment.article1_g_final.jobs import job_static
from experiment.article1_g_final.s00_setup import current_run
from experiment.article1_g_final.stats import agg_point

KEYS = ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms", "noise_mode")


def conditions():
    old_i, new_fe, new_ef = (120.0, 120.0), (190.0, 50.0), (50.0, 190.0)
    rows = []
    # pair FE
    for (ii, ss, tag) in (
        (old_i, SIGMA_120, "Iold_Sold"),
        (new_fe, SIGMA_120, "Inew_Sold"),
        (old_i, SIGMA_190_50, "Iold_Snew"),
        (new_fe, SIGMA_190_50, "Inew_Snew"),
    ):
        rows.append(("fact_fe_" + tag, ii[0], ii[1], ss[0], ss[1], "absolute"))
    for (ii, ss, tag) in (
        (old_i, SIGMA_120, "Iold_Sold"),
        (new_ef, SIGMA_120, "Inew_Sold"),
        (old_i, SIGMA_50_190, "Iold_Snew"),
        (new_ef, SIGMA_50_190, "Inew_Snew"),
    ):
        rows.append(("fact_ef_" + tag, ii[0], ii[1], ss[0], ss[1], "absolute"))
    return rows


def main(n_jobs: int | None = None) -> None:
    run = current_run()
    dt = float(json.loads((run / "06_statistics" / "dt_choice.json").read_text(encoding="utf-8"))["dt_main_ms"])
    nj = n_jobs_for_dt(dt, n_jobs)
    jobs = []
    for stage, a, b, sf, se, mode in conditions():
        for k in range(N_FACT):
            jobs.append((stage, a, b, SEED_FACT0 + k, dt, STATIC_MS, str(run), 1, mode, sf, se))
    for a, b in ((120.0, 120.0), (190.0, 50.0), (50.0, 190.0)):
        for k in range(N_SENS):
            jobs.append(("sens_off", a, b, SEED_FACT0 + k, dt, STATIC_MS, str(run), 1, "off", 0.0, 0.0))
            jobs.append(("sens_abs005", a, b, SEED_FACT0 + k, dt, STATIC_MS, str(run), 1, "absolute", 0.05, 0.05))
    append_log(run, f"s04: factorial jobs={len(jobs)}")
    df = incremental_jobs(jobs, job_static, run / "raw" / "factorial_runs.csv", nj, KEYS,
                          key_pos=(0, 1, 2, 3, 4, 8), chunk=40)
    df.to_csv(run / "05_processed" / "factorial_runs.csv", index=False)
    agg_point(df).to_csv(run / "05_processed" / "factorial_points.csv", index=False)
    append_log(run, f"s04: rows={len(df)}")


if __name__ == "__main__":
    main()
