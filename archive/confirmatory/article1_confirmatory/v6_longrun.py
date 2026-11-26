"""Independent-seed 60 s long-run on matching L2 of the current run."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from joblib import Parallel, delayed

from experiment.v6.long_run_dynamics import run_long_point
from experiment.article1_confirmatory.seeds import LONG_RUN_SEEDS, PRIMARY_M_TH


def run_longrun(out_dir: Path, run_id: str, n_jobs: int = -1) -> dict[str, Any]:
    l2_path = out_dir / "processed" / "L2_data.csv"
    if not l2_path.exists():
        raise FileNotFoundError(f"matching L2 missing: {l2_path}")
    l2 = pd.read_csv(l2_path)
    # Sensitivity needs all L2 points that can enter any 0.50–0.90 contour.
    pts = l2[l2["M_mean"] >= 0.50][["i_flex", "i_ext", "M_mean", "point_id"]].drop_duplicates()
    raw = out_dir / "raw" / "v6_longrun"
    raw.mkdir(parents=True, exist_ok=True)
    jobs = [
        (float(row.i_flex), float(row.i_ext), str(row.point_id), float(row.M_mean), seed)
        for row in pts.itertuples()
        for seed in LONG_RUN_SEEDS
    ]

    def _one(i_flex: float, i_ext: float, point_id: str, m_short: float, seed: int) -> dict[str, Any]:
        s = run_long_point(i_flex, i_ext, seed=seed, M_threshold=PRIMARY_M_TH)
        s["run_id"] = run_id
        s["protocol_id"] = "v6_longrun_matching_L2"
        s["parent_point_id"] = point_id
        s["M_short"] = m_short
        s.pop("sliding", None)
        return s

    path = raw / "long_run_per_seed.csv"
    done: set[tuple] = set()
    if path.exists():
        prev = pd.read_csv(path)
        if not prev.empty:
            done = {
                (round(float(r.i_flex), 4), round(float(r.i_ext), 4), int(r.seed))
                for r in prev.itertuples()
            }
    remaining = [
        job
        for job in jobs
        if (round(job[0], 4), round(job[1], 4), int(job[4])) not in done
    ]
    for i in range(0, len(remaining), 12):
        batch = remaining[i : i + 12]
        rows = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(_one)(*job) for job in batch)
        new_df = pd.DataFrame(rows)
        if path.exists() and path.stat().st_size > 0:
            new_df = pd.concat([pd.read_csv(path), new_df], ignore_index=True)
        new_df.to_csv(path, index=False)
    df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    meta = {
        "run_id": run_id,
        "n_points": int(len(pts)),
        "seeds": LONG_RUN_SEEDS,
        "simulation_ms": 60_000,
        "selection": "same-run L2 with M_mean >= 0.50, independent seeds",
    }
    (raw / "long_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
