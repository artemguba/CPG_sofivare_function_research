"""08: Threshold, window, filter and dt sensitivity on muscle_working only."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiment.article1_muscle.common import N_JOBS_DEFAULT, STATIC_DURATION_MS, incremental_jobs, write_json
from experiment.article1_muscle.metrics import muscle_metrics
from experiment.article1_muscle.regime import classify_muscle
from experiment.article1_muscle.sim import run_pair, window_slice
from experiment.article1_muscle.windows import score_static_last5


def threshold_sensitivity(run_dir: Path) -> pd.DataFrame:
    raw = pd.read_csv(run_dir / "05_processed" / "static_map_per_seed.csv")
    cols = [c for c in raw.columns if c.startswith("muscle_plv") and "_err" in c]
    rows = []
    if cols:
        for c in cols:
            p = float(raw[c].mean())
            n_pts = raw.groupby(["i_flex", "i_ext"])[c].mean()
            n_nom = int((n_pts >= 0.8).sum())
            rows.append({"rule": c, "p_muscle_mean": p, "n_nominal_points": n_nom})
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "05_processed" / "threshold_sensitivity.csv", index=False)
    return df


def worker_param(i_flex, i_ext, seed, dt_ms, noise):
    result = run_pair(i_flex, i_ext, int(seed), STATIC_DURATION_MS, noise_percent=float(noise), dt_ms=float(dt_ms))
    scored = score_static_last5(result)
    scored.update({"i_flex": i_flex, "i_ext": i_ext, "noise_seed": int(seed), "dt_ms": float(dt_ms), "noise_percent": float(noise), "duration_ms": STATIC_DURATION_MS})
    return scored


def main(run_dir: Path, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    thresh = threshold_sensitivity(run_dir)
    agg = pd.read_csv(run_dir / "05_processed" / "static_map.csv")
    if (agg["region_class"] == "center").any():
        row = agg.loc[agg["region_class"] == "center"].sort_values("dist_to_center").iloc[0]
        cx, cy = float(row.i_flex), float(row.i_ext)
        point_source = "center_class_grid_point"
    elif int(agg["nominal_work"].sum()):
        cx0 = float(agg.loc[agg["nominal_work"] == 1, "i_flex"].mean())
        cy0 = float(agg.loc[agg["nominal_work"] == 1, "i_ext"].mean())
        sub = agg[agg["nominal_work"] == 1].copy()
        sub["d2"] = (sub["i_flex"] - cx0) ** 2 + (sub["i_ext"] - cy0) ** 2
        row = sub.sort_values("d2").iloc[0]
        cx, cy = float(row.i_flex), float(row.i_ext)
        point_source = "nominal_grid_point_nearest_centroid"
    else:
        row = agg.sort_values("p_muscle", ascending=False).iloc[0]
        cx, cy = float(row.i_flex), float(row.i_ext)
        point_source = "highest_p_no_nominal_class"
    param_jobs = [(cx, cy, s, dt, nz) for s in (48000, 48001, 48002) for dt in (0.05, 0.1, 0.2) for nz in (0.0, 0.05)]
    param = incremental_jobs(param_jobs, worker_param, run_dir / "raw" / "param_sensitivity.csv", n_jobs, ("i_flex", "i_ext", "noise_seed", "dt_ms", "noise_percent"), chunk=max(6, n_jobs))
    param.to_csv(run_dir / "05_processed" / "param_sensitivity.csv", index=False)
    filt = _filter_window_sensitivity(cx, cy)
    filt.to_csv(run_dir / "05_processed" / "filter_window_sensitivity.csv", index=False)
    n_base = int(thresh.loc[thresh["rule"].str.contains("plv0.70_err30_co0.25_cyc5", na=False), "n_nominal_points"].iloc[0]) if len(thresh) and thresh["rule"].str.contains("plv0.70").any() else None
    stats = {
        "n_nominal_default": n_base,
        "sensitivity_point_pA": [cx, cy],
        "point_source": point_source,
        "n_param_rows": int(len(param)),
        "n_filter_rows": int(len(filt)),
        "note": "Sensitivity uses muscle_working. The point is taken from the muscle map. Primary thresholds are not replaced by the sensitivity grid.",
    }
    write_json(run_dir / "06_statistics" / "08_sensitivity.json", stats)
    return stats


def _filter_window_sensitivity(i_flex: float, i_ext: float) -> pd.DataFrame:
    """Pre-specified filter, edge and window variants on eight seeds. Not used to choose the primary rule."""
    variants = (
        ("primary_5s_1_10_edge400", 5_000.0, (1.0, 10.0), 400.0),
        ("band_2_8", 5_000.0, (2.0, 8.0), 400.0),
        ("band_0.5_15", 5_000.0, (0.5, 15.0), 400.0),
        ("edge_200", 5_000.0, (1.0, 10.0), 200.0),
        ("window_3s", 3_000.0, (1.0, 10.0), 400.0),
        ("window_8s", 8_000.0, (1.0, 10.0), 400.0),
    )
    rows = []
    for seed in range(48010, 48018):
        result = run_pair(i_flex, i_ext, seed, STATIC_DURATION_MS)
        for name, span, band, edge in variants:
            sl = window_slice(result, STATIC_DURATION_MS - span, STATIC_DURATION_MS)
            metrics = muscle_metrics(sl["t_ms"], sl["F_flex"], sl["F_ext"], band=band, edge_ms=edge)
            nmin = 5 if span >= 5_000 else 3
            classified = classify_muscle(metrics, n_cycles_min=nmin)
            rows.append(
                {
                    "variant": name,
                    "i_flex": i_flex,
                    "i_ext": i_ext,
                    "noise_seed": seed,
                    "muscle_working": classified["muscle_working"],
                    "muscle_plv": classified["muscle_plv"],
                    "muscle_freq_hz": classified["muscle_freq_hz"],
                    "usable_s": classified["muscle_plv_usable_s"],
                }
            )
    return pd.DataFrame(rows)
