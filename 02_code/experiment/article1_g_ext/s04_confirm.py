"""60-seed confirmation on frozen-selected points. Boundary claims use only these."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_ext.analysis import aggregate, confirm_points, di_intervals
from experiment.article1_g_ext.common import (
    DT_MS,
    J_LIST,
    N_CONFIRM,
    N_JOBS_DEFAULT,
    SEED0,
    STATIC_MS,
    append_log,
    incremental_jobs,
    md_table,
    write_json,
)
from experiment.article1_g_ext.jobs import job
from experiment.article1_g_ext.s00_setup import current_run


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    df12 = pd.read_csv(run / "raw" / "all12_runs.csv")
    agg12 = aggregate(df12)
    pts = confirm_points(agg12)
    write_json(run / "06_statistics" / "confirm_points.json", {"n": len(pts), "points": [{"i_flex": a, "i_ext": b} for a, b in pts]})
    jobs = [("confirm60", a, b, SEED0["confirm"] + k, DT_MS, STATIC_MS, str(run), 1) for a, b in pts for k in range(N_CONFIRM)]
    new = incremental_jobs(jobs, job, run / "raw" / "confirm60_runs.csv", n_jobs, ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms"), key_pos=(0, 1, 2, 3, 4), chunk=72)
    conf = aggregate(new)
    conf.to_csv(run / "05_processed" / "confirm_map.csv", index=False)
    iv_rows = []
    for j in J_LIST:
        iv_rows += di_intervals(conf, j, "nominal")
        iv_rows += di_intervals(conf, j, "strict")
    iv = pd.DataFrame(iv_rows)
    iv.to_csv(run / "06_statistics" / "confirmed_deltaI_intervals.csv", index=False)
    (run / "06_statistics" / "confirm_map.md").write_text(
        "# Подтверждённые точки (60 seed)\n\n" + md_table(conf, ".3g") + "\n\n## Интервалы ΔI\n\n" + (md_table(iv, ".3g") if len(iv) else "нет подтверждённых интервалов\n"),
        encoding="utf-8",
    )
    append_log(run, f"s04: confirm {len(pts)} points, {len(new)} runs, intervals={len(iv)}")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
