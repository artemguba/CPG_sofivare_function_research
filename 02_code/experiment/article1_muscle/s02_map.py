"""02: Muscle current-space map. Centre is never hardcoded to (14, 14) pA."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import (
    ANALYSIS_MS,
    CI_HALFWIDTH_TARGET,
    CONFIRMATORY_SEED0,
    I_MAX,
    I_MIN,
    N_JOBS_DEFAULT,
    N_SEEDS_BOUNDARY,
    N_SEEDS_MAP,
    STATIC_DURATION_MS,
    assert_in_domain,
    incremental_jobs,
    write_json,
)
from experiment.article1_muscle.geometry import aggregate_points, classify_points
from experiment.article1_muscle.regime import sensitivity_passes
from experiment.article1_muscle.sim import run_pair
from experiment.article1_muscle.windows import score_static_last5

MAP_SEEDS = list(range(CONFIRMATORY_SEED0, CONFIRMATORY_SEED0 + N_SEEDS_MAP))
BOUND_SEEDS = list(range(CONFIRMATORY_SEED0 + 100, CONFIRMATORY_SEED0 + 100 + N_SEEDS_BOUNDARY))


def map_points():
    grid = [round(float(x), 2) for x in np.arange(I_MIN, I_MAX + 0.01, 1.0)]
    return [(i, j) for i in grid for j in grid]


def worker(i_flex, i_ext, seed):
    assert_in_domain(i_flex, i_ext)
    result = run_pair(i_flex, i_ext, int(seed), STATIC_DURATION_MS)
    scored = score_static_last5(result)
    scored.update(
        {
            "i_flex": float(i_flex),
            "i_ext": float(i_ext),
            "noise_seed": int(seed),
            "duration_ms": STATIC_DURATION_MS,
            "analysis_start_ms": STATIC_DURATION_MS - ANALYSIS_MS,
            "analysis_end_ms": STATIC_DURATION_MS,
            "protocol": "static_map",
        }
    )
    scored.update(sensitivity_passes(scored))
    return scored


def main(run_dir: Path, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    points = map_points()
    raw_path = run_dir / "raw" / "static_map_per_seed.csv"
    raw = incremental_jobs([(i, j, s) for i, j in points for s in MAP_SEEDS], worker, raw_path, n_jobs, ("i_flex", "i_ext", "noise_seed"), chunk=max(12, n_jobs))
    agg = classify_points(aggregate_points(raw))
    need = set()
    for r in agg.itertuples():
        half = 0.5 * (float(r.p_muscle_ci_high) - float(r.p_muscle_ci_low)) if np.isfinite(r.p_muscle_ci_high) else 1.0
        if (0.20 < float(r.p_muscle) < 0.95) or half > CI_HALFWIDTH_TARGET or str(r.region_class) in {"boundary", "near_boundary"}:
            need.add((float(r.i_flex), float(r.i_ext)))
    extra = [(i, j, s) for i, j in sorted(need) for s in BOUND_SEEDS if s not in MAP_SEEDS]
    if extra:
        raw = incremental_jobs(extra, worker, raw_path, n_jobs, ("i_flex", "i_ext", "noise_seed"), chunk=max(12, n_jobs))
        agg = classify_points(aggregate_points(raw))
    raw.to_csv(run_dir / "05_processed" / "static_map_per_seed.csv", index=False)
    agg.to_csv(run_dir / "05_processed" / "static_map.csv", index=False)
    from experiment.article1_muscle.sim import run_pair as _run

    exdir = run_dir / "traces" / "examples"
    exdir.mkdir(parents=True, exist_ok=True)
    for region in ("exterior", "boundary", "center"):
        sub = agg[agg["region_class"] == region]
        if sub.empty:
            continue
        r = sub.sort_values("dist_to_center").iloc[0]
        tr = _run(float(r.i_flex), float(r.i_ext), int(MAP_SEEDS[0]), STATIC_DURATION_MS, record_internal=True, subsample_ms=1.0)
        order = {"exterior": "1", "boundary": "2", "interior": "3", "center": "4"}.get(region, "9")
        pd.DataFrame({k: tr[k] for k in ("t_ms", "I_flex", "I_ext", "F_flex", "F_ext")}).to_csv(
            exdir / f"{order}_{region}_I{r.i_flex}_{r.i_ext}.csv", index=False
        )
    cx = float(agg["center_i_flex"].iloc[0]) if len(agg) else float("nan")
    cy = float(agg["center_i_ext"].iloc[0]) if len(agg) else float("nan")
    stats = {
        "n_points": int(len(agg)),
        "n_seed_rows": int(len(raw)),
        "n_nominal": int(agg["nominal_work"].sum()),
        "n_strict_core": int(agg["strict_core"].sum()),
        "n_center": int((agg["region_class"] == "center").sum()),
        "n_boundary": int((agg["region_class"] == "boundary").sum()),
        "center_i_flex": cx,
        "center_i_ext": cy,
        "center_source": str(agg["center_source"].iloc[0]) if len(agg) else "empty",
        "hardcoded_14_14_used": False,
        "p_at_14_14": float(agg.loc[(agg["i_flex"] == 14.0) & (agg["i_ext"] == 14.0), "p_muscle"].iloc[0]) if ((agg["i_flex"] == 14.0) & (agg["i_ext"] == 14.0)).any() else None,
    }
    write_json(run_dir / "06_statistics" / "02_static_map.json", stats)
    return stats
