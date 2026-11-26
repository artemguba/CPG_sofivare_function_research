"""02: Long 60 s traces scored in non-overlapping 5 s windows."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from experiment.article1_direct.common import (
    LONG_DURATION_MS,
    N_JOBS_DEFAULT,
    WINDOW_MS,
    cluster_bootstrap_mean,
    incremental_jobs,
    resolve_run_dir,
    write_json,
)
from experiment.article1_direct.stats_extra import nested_variance
from experiment.article1_direct.sim import run_pair
from experiment.article1_direct.windows import score_window

LONG_SEEDS = list(range(9000, 9010))
TRANSIENT_MS = 5_000.0


def _select_points(agg: pd.DataFrame) -> pd.DataFrame:
    picks = []
    for region, n in (("center", 8), ("interior", 8), ("boundary", 12), ("exterior", 8)):
        sub = agg[agg["region_class"] == region]
        if region == "boundary":
            sub = sub.sort_values(["geometric_boundary", "p_joint"], ascending=[False, True])
        else:
            sub = sub.sort_values("dist_to_center")
        if len(sub):
            picks.append(sub.head(n))
    if not picks:
        return agg.head(4)
    return pd.concat(picks, ignore_index=True).drop_duplicates(["i_flex", "i_ext"])


def worker(i_flex: float, i_ext: float, seed: int, region_class: str) -> dict:
    result = run_pair(i_flex, i_ext, int(seed), LONG_DURATION_MS)
    windows = []
    left = TRANSIENT_MS
    while left + WINDOW_MS <= LONG_DURATION_MS + 1e-9:
        row = score_window(result, left, left + WINDOW_MS)
        windows.append(row)
        left += WINDOW_MS
    joint = np.array([w["joint_working"] for w in windows], dtype=float)
    phase = np.array([w["muscle_phase_error_used"] for w in windows], dtype=float)
    freq = np.array([w["muscle_freq_hz"] for w in windows], dtype=float)
    if joint.size and joint[0] == 1:
        fail_idx = np.where(joint == 0)[0]
        t_loss = float(windows[int(fail_idx[0])]["t_start_ms"]) if len(fail_idx) else float("nan")
        lost = int(len(fail_idx) > 0)
    else:
        t_loss = float("nan")
        lost = int(1)
    return {
        "i_flex": float(i_flex),
        "i_ext": float(i_ext),
        "seed": int(seed),
        "region_class": region_class,
        "duration_ms": LONG_DURATION_MS,
        "n_windows": int(len(windows)),
        "window_success_rate": float(np.mean(joint)) if joint.size else float("nan"),
        "all_windows_success": int(joint.size > 0 and np.all(joint == 1)),
        "phase_error_mean": float(np.nanmean(phase)),
        "freq_sd": float(np.nanstd(freq)),
        "phase_sd": float(np.nanstd(phase)),
        "lost_regime": lost,
        "t_first_loss_ms": t_loss,
        "n_success_windows": int(np.sum(joint)),
    }


def main(run_dir: Path | None = None, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    run_dir = run_dir or resolve_run_dir()
    agg = pd.read_csv(run_dir / "processed" / "static_map.csv")
    points = _select_points(agg)
    jobs = [
        (float(r.i_flex), float(r.i_ext), seed, str(r.region_class))
        for r in points.itertuples()
        for seed in LONG_SEEDS
    ]
    raw = incremental_jobs(
        jobs,
        worker,
        run_dir / "raw" / "longrun.csv",
        n_jobs,
        ("i_flex", "i_ext", "seed"),
        chunk=max(6, n_jobs),
    )
    raw.to_csv(run_dir / "processed" / "longrun.csv", index=False)
    by = (
        raw.groupby("region_class")
        .agg(
            n=("seed", "count"),
            window_success_mean=("window_success_rate", "mean"),
            all_windows_mean=("all_windows_success", "mean"),
            lost_mean=("lost_regime", "mean"),
            phase_sd_mean=("phase_sd", "mean"),
            freq_sd_mean=("freq_sd", "mean"),
        )
        .reset_index()
    )
    by.to_csv(run_dir / "processed" / "longrun_by_region.csv", index=False)
    stats: dict = {"by_region": by.to_dict(orient="records")}
    center = raw[raw["region_class"] == "center"]["window_success_rate"]
    boundary = raw[raw["region_class"] == "boundary"]["window_success_rate"]
    if len(center) and len(boundary):
        u, p = mannwhitneyu(center, boundary, alternative="two-sided")
        stats["center_vs_boundary_window_success"] = {"u": float(u), "p": float(p)}
        m, lo, hi = cluster_bootstrap_mean(
            raw["window_success_rate"].to_numpy(),
            raw["seed"].to_numpy(),
        )
        stats["window_success_cluster_bootstrap"] = {"mean": m, "ci_low": lo, "ci_high": hi}
    stats["nested_variance_window_success"] = nested_variance(
        raw.assign(point=raw["i_flex"].astype(str) + "_" + raw["i_ext"].astype(str)),
        "window_success_rate",
        "point",
    )
    write_json(run_dir / "stats" / "02_longrun.json", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None, args.n_jobs))
