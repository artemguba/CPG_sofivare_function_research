"""01: Direct current-space map from seed-wise working-regime probability."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_direct.common import (
    ANALYSIS_MS,
    I_MAX,
    I_MIN,
    N_JOBS_DEFAULT,
    N_SEEDS_BOUNDARY,
    N_SEEDS_MAP,
    STATIC_DURATION_MS,
    STATIC_TRANSIENT_MS,
    assert_in_domain,
    incremental_jobs,
    resolve_run_dir,
    save_trace_csv,
    write_json,
)
from experiment.article1_direct.geometry import aggregate_points, classify_points
from experiment.article1_direct.regime import sensitivity_passes
from experiment.article1_direct.sim import run_pair
from experiment.article1_direct.windows import score_static_last5

MAP_SEEDS = list(range(8000, 8000 + N_SEEDS_MAP))
BOUNDARY_SEEDS = list(range(8020, 8020 + N_SEEDS_BOUNDARY))


def map_points() -> list[tuple[float, float]]:
    grid = [round(float(x), 2) for x in np.arange(I_MIN, I_MAX + 0.01, 1.0)]
    return [(i, j) for i in grid for j in grid]


def worker(i_flex: float, i_ext: float, seed: int) -> dict:
    assert_in_domain(i_flex, i_ext)
    result = run_pair(i_flex, i_ext, int(seed), STATIC_DURATION_MS)
    scored = score_static_last5(result)
    scored.update(
        {
            "i_flex": float(i_flex),
            "i_ext": float(i_ext),
            "seed": int(seed),
            "duration_ms": STATIC_DURATION_MS,
            "analysis_start_ms": STATIC_DURATION_MS - ANALYSIS_MS,
            "analysis_end_ms": STATIC_DURATION_MS,
            "transient_ms": STATIC_TRANSIENT_MS,
            "protocol": "static_map",
        }
    )
    scored.update(sensitivity_passes(scored))
    return scored


def _maybe_save_mismatch(run_dir: Path, row: pd.Series) -> None:
    result = run_pair(float(row["i_flex"]), float(row["i_ext"]), int(row["seed"]), STATIC_DURATION_MS)
    kind = str(row.get("mismatch_type", "trace"))
    name = f"{kind}_{row['i_flex']:.1f}_{row['i_ext']:.1f}_s{int(row['seed'])}.csv"
    save_trace_csv(
        run_dir / "traces" / "mismatch" / name,
        result["t_ms"],
        F_flex=result["F_flex"],
        F_ext=result["F_ext"],
        V_cpg_flex=result["V_cpg_flex"],
        V_cpg_ext=result["V_cpg_ext"],
    )


def main(run_dir: Path | None = None, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    run_dir = run_dir or resolve_run_dir()
    points = map_points()
    jobs = [(i, j, s) for i, j in points for s in MAP_SEEDS]
    raw = incremental_jobs(
        jobs,
        worker,
        run_dir / "raw" / "static_map_per_seed.csv",
        n_jobs,
        ("i_flex", "i_ext", "seed"),
        chunk=max(12, n_jobs),
    )
    agg = classify_points(aggregate_points(raw))
    need_keys = set()
    for r in agg.itertuples():
        if (0.10 < float(r.p_joint) < 0.95) or str(r.region_class) in {"boundary", "near_boundary"}:
            need_keys.add((float(r.i_flex), float(r.i_ext)))
    step = 1.0
    existing = {(round(float(r.i_flex), 2), round(float(r.i_ext), 2)) for r in agg.itertuples()}
    for i_flex, i_ext in list(need_keys):
        for dx, dy in ((-step, 0.0), (step, 0.0), (0.0, -step), (0.0, step)):
            nb = (round(i_flex + dx, 2), round(i_ext + dy, 2))
            if nb in existing:
                need_keys.add((float(nb[0]), float(nb[1])))
    extra_jobs = [
        (i, j, int(seed))
        for i, j in sorted(need_keys)
        for seed in BOUNDARY_SEEDS
        if seed not in MAP_SEEDS
    ]
    if extra_jobs:
        raw = incremental_jobs(
            extra_jobs,
            worker,
            run_dir / "raw" / "static_map_per_seed.csv",
            n_jobs,
            ("i_flex", "i_ext", "seed"),
            chunk=max(12, n_jobs),
        )
        agg = classify_points(aggregate_points(raw))
    raw.to_csv(run_dir / "processed" / "static_map_per_seed.csv", index=False)
    agg.to_csv(run_dir / "processed" / "static_map.csv", index=False)

    mismatches = raw[raw["mismatch_type"] != "agree"]
    saved = 0
    for _, row in mismatches.drop_duplicates(["i_flex", "i_ext", "mismatch_type"]).iterrows():
        _maybe_save_mismatch(run_dir, row)
        saved += 1
        if saved >= 80:
            break
    disagree = raw[raw["muscle_hilbert_peak_disagree_180"] == 1]
    for _, row in disagree.drop_duplicates(["i_flex", "i_ext"]).head(20).iterrows():
        _maybe_save_mismatch(run_dir, row)

    hilbert_peak = raw[raw["muscle_hilbert_peak_disagree_180"] == 1]
    stats = {
        "n_points": int(agg.shape[0]),
        "n_seed_rows": int(raw.shape[0]),
        "n_joint_success_points_080": int((agg["p_joint"] >= 0.80).sum()),
        "n_center": int((agg["region_class"] == "center").sum()),
        "n_boundary": int((agg["region_class"] == "boundary").sum()),
        "n_geometric_boundary": int(agg["geometric_boundary"].sum()),
        "n_boundary_points": int((agg["region_class"] == "boundary").sum()),
        "n_seeds_min_boundary": int(
            agg.loc[agg["region_class"].isin(["boundary", "near_boundary"]), "n_seeds"].min()
        )
        if (agg["region_class"].isin(["boundary", "near_boundary"])).any()
        else 0,
        "min_seeds_boundary": int(
            agg.loc[agg["region_class"].isin(["boundary", "near_boundary"]), "n_seeds"].min()
        )
        if (agg["region_class"].isin(["boundary", "near_boundary"])).any()
        else 0,
        "n_mismatch_rows": int(len(mismatches)),
        "n_hilbert_peak_disagree": int(len(hilbert_peak)),
        "agree_rate": float(raw["cpg_muscle_agree"].mean()),
        "center": [
            float(agg["center_i_flex"].iloc[0]) if len(agg) else float("nan"),
            float(agg["center_i_ext"].iloc[0]) if len(agg) else float("nan"),
        ],
        "note": "Primary map metric is seed-wise joint working-regime probability, not M.",
    }
    write_json(run_dir / "stats" / "01_static_map.json", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None, args.n_jobs))
