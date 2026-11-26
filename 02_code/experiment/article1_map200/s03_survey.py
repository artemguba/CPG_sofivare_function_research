"""Coarse 0–200 step 10 (5 seeds) plus 400 Sobol off-grid pairs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_ext.analysis import aggregate
from experiment.article1_map200.common import (
    DT_MS,
    N_OFFGRID,
    N_SURVEY,
    SEED0,
    STATIC_MS,
    STUDY_MAX,
    append_log,
    incremental_jobs,
    n_jobs_for_dt,
    write_json,
)
from experiment.article1_map200.jobs import job
from experiment.article1_map200.s00_setup import current_run


def grid_nodes() -> list[tuple[float, float]]:
    v = np.round(np.arange(0.0, STUDY_MAX + 1e-9, 10.0), 6)
    return [(float(a), float(b)) for a in v for b in v]


def offgrid_points(n: int = N_OFFGRID, seed: int = 20261007) -> list[tuple[float, float]]:
    """Sobol in (0,200)^2, reject nodes within 1 of the step-10 grid."""
    try:
        from scipy.stats import qmc
        eng = qmc.Sobol(d=2, scramble=True, seed=seed)
        raw = eng.random_base2(m=10)  # 1024
        xy = qmc.scale(raw, [0.0, 0.0], [STUDY_MAX, STUDY_MAX])
    except Exception:
        rng = np.random.default_rng(seed)
        xy = rng.uniform(0.0, STUDY_MAX, size=(2000, 2))
    out = []
    for a, b in xy:
        a, b = round(float(a), 3), round(float(b), 3)
        if a < 0 or b < 0 or a > STUDY_MAX or b > STUDY_MAX:
            continue
        if min(a % 10, 10 - (a % 10)) < 1.0 and min(b % 10, 10 - (b % 10)) < 1.0:
            continue
        out.append((a, b))
        if len(out) >= n:
            break
    if len(out) < n:
        rng = np.random.default_rng(seed + 1)
        while len(out) < n:
            a, b = round(float(rng.uniform(0, STUDY_MAX)), 3), round(float(rng.uniform(0, STUDY_MAX)), 3)
            if min(abs(a - 10 * round(a / 10)), abs(b - 10 * round(b / 10))) < 1.5:
                continue
            out.append((a, b))
    return out[:n]


def _run_pts(stage: str, pts, run, nj: int, path) -> pd.DataFrame:
    jobs = [(stage, a, b, SEED0["survey"] + k, DT_MS, STATIC_MS, str(run), 1) for a, b in pts for k in range(N_SURVEY)]
    return incremental_jobs(jobs, job, path, nj, ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms"), key_pos=(0, 1, 2, 3, 4), chunk=36)


def main(n_jobs: int | None = None) -> None:
    run = current_run()
    nj = n_jobs_for_dt(DT_MS, n_jobs)
    grid = grid_nodes()
    off = offgrid_points()
    write_json(run / "06_statistics" / "survey_plan.json", {"n_grid": len(grid), "n_offgrid": len(off), "n_seeds": N_SURVEY, "n_jobs": nj})
    gdf = _run_pts("survey10", grid, run, nj, run / "raw" / "survey10_runs.csv")
    odf = _run_pts("offgrid", off, run, nj, run / "raw" / "offgrid_runs.csv")
    df = pd.concat([gdf, odf], ignore_index=True, sort=False)
    df.to_csv(run / "raw" / "survey200_runs.csv", index=False)
    agg = aggregate(df)
    agg.to_csv(run / "05_processed" / "survey200_map.csv", index=False)
    n_num = int(agg["n_numeric_fail"].sum()) if "n_numeric_fail" in agg else 0
    append_log(run, f"s03: grid={len(grid)} off={len(off)} rows={len(df)} points={len(agg)} numeric_fail={n_num} n_jobs={nj}")


if __name__ == "__main__":
    main()
