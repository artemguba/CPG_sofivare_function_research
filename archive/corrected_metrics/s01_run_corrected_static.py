"""Rebuild the adaptive 0–20 pA static map with corrected 5 s M."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_additional.common import (
    N_JOBS_DEFAULT,
    PRIMARY_M,
    incremental_jobs,
    resolve_run_dir,
    write_json,
)
from experiment.v6.sim_api import run_simulation


L0_SEEDS = range(0, 3)
L1_SEEDS = range(0, 3)
L2_SEEDS = range(0, 5)


def worker(level: str, i_flex: float, i_ext: float, seed: int) -> dict:
    result = run_simulation(
        float(i_flex),
        float(i_ext),
        int(seed),
        duration_ms=10_000,
        transient_ms=5_000,
    )
    return {
        "level": level,
        "i_flex": float(i_flex),
        "i_ext": float(i_ext),
        "seed": int(seed),
        "M": float(result.get("M", np.nan)),
        "plv_muscle": float(result.get("plv_muscle_hilbert", np.nan)),
        "phase_hilbert_deg": float(result.get("phase_shift", np.nan)),
        "activity_valid": bool(result.get("activity_valid", False)),
        "model_path": result.get("model_path"),
    }


def _aggregate(raw: pd.DataFrame, level: str) -> pd.DataFrame:
    out = (
        raw.groupby(["i_flex", "i_ext"])
        .agg(
            M_mean=("M", "mean"),
            M_std=("M", "std"),
            n_seeds=("M", "size"),
            n_valid=("M", "count"),
            activity_valid_rate=("activity_valid", "mean"),
            plv_muscle_mean=("plv_muscle", "mean"),
            phase_hilbert_mean=("phase_hilbert_deg", "mean"),
        )
        .reset_index()
    )
    out["level"] = level
    out["point_id"] = [
        f"{level}:{i:.2f}:{j:.2f}" for i, j in out[["i_flex", "i_ext"]].itertuples(index=False)
    ]
    return out


def _refine_points(parent: pd.DataFrame, threshold: float, deltas: tuple[float, ...]) -> pd.DataFrame:
    candidates: dict[tuple[float, float], tuple[str, float]] = {}
    hot = parent[parent["M_mean"] >= threshold]
    for row in hot.itertuples():
        for di in deltas:
            for dj in deltas:
                i = round(float(row.i_flex + di), 2)
                j = round(float(row.i_ext + dj), 2)
                if not (0.0 <= i <= 20.0 and 0.0 <= j <= 20.0):
                    continue
                key = (i, j)
                distance = float(np.hypot(di, dj))
                current = candidates.get(key)
                if current is None or distance < current[1]:
                    candidates[key] = (str(row.point_id), distance)
    return pd.DataFrame(
        [
            {
                "i_flex": key[0],
                "i_ext": key[1],
                "parent_point_id": value[0],
                "parent_distance": value[1],
            }
            for key, value in sorted(candidates.items())
        ]
    )


def _run_level(
    run_dir: Path,
    level: str,
    points: pd.DataFrame,
    seeds,
    n_jobs: int,
    source_run: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    jobs = [
        (level, float(row.i_flex), float(row.i_ext), int(seed))
        for row in points.itertuples()
        for seed in seeds
    ]
    output_path = run_dir / "raw" / f"{level}_corrected_per_seed.csv"
    if source_run is not None:
        source_path = source_run / "raw" / f"{level}_corrected_per_seed.csv"
        source = pd.read_csv(source_path)
        wanted = pd.DataFrame(
            jobs,
            columns=["level", "i_flex", "i_ext", "seed"],
        )
        raw = source.merge(
            wanted,
            on=["level", "i_flex", "i_ext", "seed"],
            how="inner",
        )
        if len(raw) != len(wanted):
            raise RuntimeError(
                f"Reuse source incomplete for {level}: expected {len(wanted)}, got {len(raw)}"
            )
        raw["M_base"] = raw["M"]
        phase = pd.to_numeric(raw["phase_hilbert_deg"], errors="coerce").to_numpy()
        plv = pd.to_numeric(raw["plv_muscle"], errors="coerce").to_numpy()
        distance = np.abs((phase - 180.0 + 180.0) % 360.0 - 180.0)
        gate = (
            np.isfinite(phase)
            & (distance <= 30.0)
            & np.isfinite(plv)
            & (plv >= 0.70)
        )
        raw["M"] = np.where(gate, raw["M"], 0.0)
        raw["phase_gate_pass"] = np.isfinite(phase) & (distance <= 30.0)
        raw["plv_gate_pass"] = np.isfinite(plv) & (plv >= 0.70)
        raw.to_csv(output_path, index=False)
    else:
        raw = incremental_jobs(
            jobs,
            worker,
            output_path,
            n_jobs=n_jobs,
            key_cols=("level", "i_flex", "i_ext", "seed"),
            chunk=max(n_jobs, 12),
        )
    agg = _aggregate(raw, level)
    if "parent_point_id" in points.columns:
        agg = agg.merge(
            points[["i_flex", "i_ext", "parent_point_id"]],
            on=["i_flex", "i_ext"],
            how="left",
        )
    agg.to_csv(run_dir / "processed" / f"{level}_data.csv", index=False)
    return raw, agg


def main(
    run_dir: Path | None = None,
    n_jobs: int = N_JOBS_DEFAULT,
    source_run: Path | None = None,
) -> dict:
    run_dir = run_dir or resolve_run_dir()
    model = os.environ.get("CPG_HISTGB_MODEL", "")
    if "corrected_static_5s" not in model:
        raise RuntimeError("Static scan requires CPG_HISTGB_MODEL=...corrected_static_5s.joblib")

    l0_vals = np.arange(0.0, 20.01, 2.0)
    l0_points = pd.DataFrame(
        [(float(i), float(j)) for i in l0_vals for j in l0_vals],
        columns=["i_flex", "i_ext"],
    )
    _, l0 = _run_level(run_dir, "L0", l0_points, L0_SEEDS, n_jobs, source_run)

    l1_points = _refine_points(l0, 0.50, (-2.0, -1.0, 0.0, 1.0, 2.0))
    _, l1 = _run_level(run_dir, "L1", l1_points, L1_SEEDS, n_jobs, source_run)

    l2_points = _refine_points(l1, 0.60, (-1.0, -0.5, 0.0, 0.5, 1.0))
    _, l2 = _run_level(run_dir, "L2", l2_points, L2_SEEDS, n_jobs, source_run)

    sensitivity = []
    for threshold in np.arange(0.50, 0.901, 0.05):
        sensitivity.append(
            {
                "threshold": round(float(threshold), 2),
                "n_points": int((l2["M_mean"] >= threshold).sum()),
            }
        )
    pd.DataFrame(sensitivity).to_csv(
        run_dir / "processed" / "threshold_sensitivity.csv",
        index=False,
    )
    payload = {
        "model": model,
        "domain_pA": [0.0, 20.0],
        "L0_n": int(len(l0)),
        "L0_hot_050": int((l0["M_mean"] >= 0.50).sum()),
        "L1_n": int(len(l1)),
        "L1_hot_060": int((l1["M_mean"] >= 0.60).sum()),
        "L2_n": int(len(l2)),
        "L2_primary_070": int((l2["M_mean"] >= PRIMARY_M).sum()),
        "threshold_sensitivity": sensitivity,
        "simulation_ms": 10_000,
        "transient_ms": 5_000,
        "analysis_ms": 5_000,
        "simulation_reuse_source": str(source_run) if source_run else None,
        "reuse_rule": (
            "M_final = M_base if muscle PLV>=0.70 and circular Hilbert phase "
            "is within 30 deg of 180; else 0"
            if source_run
            else None
        ),
    }
    write_json(run_dir / "stats" / "01_corrected_static_map.json", payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None, args.n_jobs))
