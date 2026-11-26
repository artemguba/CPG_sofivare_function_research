"""Center/boundary robustness using corrected non-overlapping 5 s windows."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from experiment.article1_additional.common import (
    N_JOBS_DEFAULT,
    PRIMARY_M,
    bootstrap_ci,
    classify_l2_points,
    incremental_jobs,
    load_l2,
    resolve_run_dir,
    write_json,
)
from experiment.ml_metrics import predict_ml_mode_fast
from experiment.v6.sim_api import run_simulation


LONG_SEEDS = range(8000, 8005)
TOTAL_MS = 30_000
TRANSIENT_MS = 5_000
WINDOW_MS = 5_000


def _select_points(classified: pd.DataFrame) -> pd.DataFrame:
    selections = []
    specs = {
        "center": (20, "dist_to_center", True),
        "interior": (20, "dist_to_center", True),
        "boundary": (30, "M_std", False),
        "near_boundary": (20, "M_mean", False),
    }
    for region, (n, column, ascending) in specs.items():
        subset = classified[classified["region_class"] == region].sort_values(
            column,
            ascending=ascending,
        )
        selections.append(subset.head(n))
    return pd.concat(selections, ignore_index=True).drop_duplicates(["i_flex", "i_ext"])


def worker(
    i_flex: float,
    i_ext: float,
    seed: int,
    region_class: str,
    M_short: float,
) -> dict:
    result = run_simulation(
        float(i_flex),
        float(i_ext),
        int(seed),
        duration_ms=TOTAL_MS,
        transient_ms=TRANSIENT_MS,
        return_traces=True,
    )
    t = np.asarray(result["t_ms"], dtype=float)
    flex = np.asarray(result["F_flex"], dtype=float)
    ext = np.asarray(result["F_ext"], dtype=float)
    start = float(t[0])
    scores = []
    for left in np.arange(start, float(t[-1]) - WINDOW_MS + 1.0, WINDOW_MS):
        mask = (t >= left) & (t < left + WINDOW_MS)
        score = predict_ml_mode_fast(t[mask], flex[mask], ext[mask], threshold=PRIMARY_M)
        scores.append(float(score["plv"]))
    arr = np.asarray(scores, dtype=float)
    return {
        "i_flex": float(i_flex),
        "i_ext": float(i_ext),
        "seed": int(seed),
        "region_class": region_class,
        "M_short": float(M_short),
        "M_window_mean": float(np.nanmean(arr)),
        "M_window_std": float(np.nanstd(arr)),
        "M_window_min": float(np.nanmin(arr)),
        "M_window_max": float(np.nanmax(arr)),
        "frac_windows_ge_070": float(np.mean(arr >= PRIMARY_M)),
        "all_windows_ge_070": int(np.all(arr >= PRIMARY_M)),
        "n_windows": int(len(arr)),
        # Compatibility aliases used by the publication figure generator.
        "M_full_55s": float(np.nanmean(arr)),
        "M_sliding_std": float(np.nanstd(arr)),
        "frac_above_threshold": float(np.mean(arr >= PRIMARY_M)),
    }


def _mw(a: pd.Series, b: pd.Series) -> dict:
    aa = pd.to_numeric(a, errors="coerce").dropna()
    bb = pd.to_numeric(b, errors="coerce").dropna()
    if len(aa) < 3 or len(bb) < 3:
        return {"u": float("nan"), "p": float("nan")}
    u, p = mannwhitneyu(aa, bb, alternative="two-sided")
    return {"u": float(u), "p": float(p)}


def main(run_dir: Path | None = None, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    run_dir = run_dir or resolve_run_dir()
    model = os.environ.get("CPG_HISTGB_MODEL", "")
    if "corrected_static_5s" not in model:
        raise RuntimeError("Robustness requires corrected static 5 s model")

    classified = classify_l2_points(load_l2(run_dir))
    classified.to_csv(run_dir / "processed" / "L2_classified.csv", index=False)
    selected = _select_points(classified)
    selected.to_csv(run_dir / "processed" / "03_robustness_selected_points.csv", index=False)
    jobs = [
        (
            float(row.i_flex),
            float(row.i_ext),
            int(seed),
            str(row.region_class),
            float(row.M_mean),
        )
        for row in selected.itertuples()
        for seed in LONG_SEEDS
    ]
    raw = incremental_jobs(
        jobs,
        worker,
        run_dir / "raw" / "corrected_longrun_per_seed.csv",
        n_jobs=n_jobs,
        key_cols=("i_flex", "i_ext", "seed", "region_class", "M_short"),
        chunk=max(10, n_jobs),
    )
    raw.to_csv(run_dir / "processed" / "longrun_classified.csv", index=False)

    rows = []
    for region, group in raw.groupby("region_class"):
        lo, hi = bootstrap_ci(group["M_window_mean"].to_numpy())
        rows.append(
            {
                "region_class": region,
                "n_points": int(group.groupby(["i_flex", "i_ext"]).ngroups),
                "n_rows": int(len(group)),
                "M_window_mean": float(group["M_window_mean"].mean()),
                "M_window_ci_low": lo,
                "M_window_ci_high": hi,
                "all_windows_pass_rate": float(group["all_windows_ge_070"].mean()),
                "mean_fraction_windows_pass": float(group["frac_windows_ge_070"].mean()),
                "mean_temporal_sd": float(group["M_window_std"].mean()),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(run_dir / "processed" / "03_robustness_summary.csv", index=False)

    center = raw[raw["region_class"] == "center"]
    boundary = raw[raw["region_class"] == "boundary"]
    payload = {
        "model": model,
        "simulation_ms": TOTAL_MS,
        "transient_ms": TRANSIENT_MS,
        "window_ms": WINDOW_MS,
        "selected_points": int(len(selected)),
        "rows": int(len(raw)),
        "by_region": rows,
        "center_vs_boundary_M_window_mean": _mw(
            center["M_window_mean"],
            boundary["M_window_mean"],
        ),
        "center_vs_boundary_temporal_sd": _mw(
            center["M_window_std"],
            boundary["M_window_std"],
        ),
        "note": "Long traces are scored only in 5 s windows matching model training.",
    }
    write_json(run_dir / "stats" / "03_corrected_robustness.json", payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None, args.n_jobs))
