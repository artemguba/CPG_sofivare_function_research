"""1980 confirmatory runs at the frozen production dt; same 60 seeds everywhere."""
from __future__ import annotations

import json

from experiment.article1_g_close.common import (
    N_CONFIRM,
    SEED_CONFIRM0,
    STATIC_MS,
    append_log,
    incremental_jobs,
    n_jobs_for_dt,
    slice_points,
    write_json,
)
from experiment.article1_g_close.jobs import job
from experiment.article1_g_close.s00_setup import current_run


def main(n_jobs: int | None = None) -> None:
    run = current_run()
    ch = json.loads((run / "06_statistics" / "dt_choice.json").read_text(encoding="utf-8"))
    dt = float(ch["chosen_dt_ms"])
    nj = n_jobs_for_dt(dt, n_jobs)
    pts = slice_points()
    jobs = [("confirm", a, b, SEED_CONFIRM0 + k, dt, STATIC_MS, str(run), 1)
            for a, b, *_ in pts for k in range(N_CONFIRM)]
    write_json(run / "06_statistics" / "confirm_plan.json", {
        "n_points": len(pts), "n_jobs": len(jobs), "dt_ms": dt, "seeds": [SEED_CONFIRM0 + k for k in range(N_CONFIRM)],
        "points": [{"i_flex": a, "i_ext": b, "J": j, "D": d, "family": fam} for a, b, j, d, fam in pts],
    })
    append_log(run, f"s03: confirm {len(pts)} points x {N_CONFIRM} dt={dt} n_jobs={nj}")
    df = incremental_jobs(
        jobs, job, run / "raw" / "confirm_runs.csv", nj,
        ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms"), key_pos=(0, 1, 2, 3, 4), chunk=36,
    )
    append_log(run, f"s03: confirm rows={len(df)}")


if __name__ == "__main__":
    main()
