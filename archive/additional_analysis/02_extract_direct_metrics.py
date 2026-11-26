"""02: Validate HistGB M against direct rhythm metrics at selected DC points."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiment.article1_additional.common import (
    I_MAX,
    I_MIN,
    N_JOBS_DEFAULT,
    PRIMARY_M,
    assert_in_domain,
    burst_metrics,
    classify_l2_points,
    incremental_jobs,
    load_l2,
    resolve_run_dir,
    write_json,
)
from experiment.v6.sim_api import run_simulation

DIRECT_SEEDS = list(range(7000, 7008))
DURATION_MS = 8000
TRANSIENT_MS = 4000


def _select_points(l2: pd.DataFrame) -> pd.DataFrame:
    df = classify_l2_points(l2)
    picks: list[pd.DataFrame] = []
    fixed = [
        (14.0, 14.0),
        (13.5, 14.0),
        (14.5, 13.5),
        (12.0, 12.0),
        (16.0, 16.0),
        (10.0, 10.0),
        (8.0, 8.0),
        (5.0, 5.0),
        (19.5, 8.5),
        (8.5, 19.5),
        (18.5, 19.5),
        (20.0, 20.0),
        (6.0, 14.0),
        (14.0, 6.0),
        (19.0, 14.0),
    ]
    have = df.copy()
    have["key"] = list(zip(have["i_flex"].round(2), have["i_ext"].round(2)))
    for xy in fixed:
        hit = have[have["key"] == xy]
        if len(hit):
            picks.append(hit.head(1))

    def _take(mask, n: int, by: str, asc: bool) -> None:
        sub = df.loc[mask].sort_values(by, ascending=asc)
        if len(sub):
            picks.append(sub.head(n))

    _take(df["region_class"] == "boundary", 4, "M_mean", True)
    _take(df["region_class"] == "near_boundary", 3, "M_mean", False)
    _take(df["region_class"] == "center", 3, "dist_to_center", True)
    _take(df["region_class"] == "interior", 2, "M_mean", False)

    out = pd.concat(picks, ignore_index=True)
    out = out.drop_duplicates(subset=["i_flex", "i_ext"])
    out = out[(out["i_flex"].between(I_MIN, I_MAX)) & (out["i_ext"].between(I_MIN, I_MAX))]
    return out.reset_index(drop=True)


def worker(i_flex: float, i_ext: float, seed: int, region_class: str) -> dict:
    assert_in_domain(i_flex, i_ext)
    result = run_simulation(
        i_flex,
        i_ext,
        int(seed),
        duration_ms=DURATION_MS,
        return_traces=True,
    )
    t = np.asarray(result.get("t_ms", []), dtype=float)
    ff = np.asarray(result.get("F_flex", []), dtype=float)
    fe = np.asarray(result.get("F_ext", []), dtype=float)
    bm = burst_metrics(t, ff, fe) if t.size else {}
    phase = float(result.get("phase_shift_cpg", result.get("phase_shift", np.nan)))
    return {
        "i_flex": float(i_flex),
        "i_ext": float(i_ext),
        "seed": int(seed),
        "region_class": region_class,
        "M": float(result.get("M", np.nan)),
        "plv_cpg": float(result.get("plv_cpg", result.get("plv", np.nan))),
        "phase_shift_cpg_deg": phase,
        "phase_abs_from_180": float(min(abs(phase - 180.0), 360.0 - abs(phase - 180.0)))
        if np.isfinite(phase)
        else float("nan"),
        "anti_phase_cpg": int(result.get("anti_phase_cpg", result.get("anti_phase", 0))),
        "plv_muscle_hilbert": float(result.get("plv_muscle_hilbert", np.nan))
        if result.get("plv_muscle_hilbert") is not None
        else float("nan"),
        **bm,
        "duration_ms": DURATION_MS,
        "transient_ms": TRANSIENT_MS,
        "i_domain": "0-20",
    }


def _corr_table(df: pd.DataFrame) -> list[dict]:
    metrics = [
        "plv_cpg",
        "phase_abs_from_180",
        "freq_mean_hz",
        "cv_isi_mean",
        "duty_mean",
        "amp_balance",
        "n_bursts_flex",
    ]
    rows = []
    for name in metrics:
        if name not in df.columns:
            continue
        sub = df[["M", name]].dropna()
        if len(sub) < 8:
            rho = p = float("nan")
        else:
            rho, p = spearmanr(sub["M"], sub[name])
        rows.append(
            {
                "metric": name,
                "n": int(len(sub)),
                "spearman_rho": float(rho) if np.isfinite(rho) else float("nan"),
                "p_value": float(p) if np.isfinite(p) else float("nan"),
            }
        )
    return rows


def main(run_dir: Path | None = None, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    run_dir = run_dir or resolve_run_dir()
    l2 = load_l2()
    points = _select_points(l2)
    points.to_csv(run_dir / "processed" / "02_selected_points.csv", index=False)
    jobs = [
        (float(r.i_flex), float(r.i_ext), int(seed), str(r.region_class))
        for r in points.itertuples()
        for seed in DIRECT_SEEDS
    ]
    raw = incremental_jobs(
        jobs,
        worker,
        run_dir / "raw" / "direct_metrics_per_seed.csv",
        n_jobs=n_jobs,
        key_cols=("i_flex", "i_ext", "seed"),
        chunk=16,
    )
    raw.to_csv(run_dir / "processed" / "direct_metrics_per_seed.csv", index=False)
    corrs = _corr_table(raw)
    by_class = (
        raw.groupby("region_class")
        .agg(
            n=("M", "size"),
            M_mean=("M", "mean"),
            M_std=("M", "std"),
            plv_cpg_mean=("plv_cpg", "mean"),
            freq_mean=("freq_mean_hz", "mean"),
            cv_isi_mean=("cv_isi_mean", "mean"),
        )
        .reset_index()
    )
    by_class.to_csv(run_dir / "processed" / "direct_metrics_by_class.csv", index=False)
    payload = {
        "n_points": int(points[["i_flex", "i_ext"]].drop_duplicates().shape[0]),
        "n_seeds": len(DIRECT_SEEDS),
        "n_rows": int(len(raw)),
        "duration_ms": DURATION_MS,
        "correlations_M_vs_direct": corrs,
        "agreement_M_ge_070_vs_freq_ge_0p5": {
            "n": int(len(raw)),
            "both": int(((raw["M"] >= PRIMARY_M) & (raw["freq_mean_hz"] >= 0.5)).sum()),
            "M_only": int(((raw["M"] >= PRIMARY_M) & (raw["freq_mean_hz"] < 0.5)).sum()),
            "freq_only": int(((raw["M"] < PRIMARY_M) & (raw["freq_mean_hz"] >= 0.5)).sum()),
        },
    }
    write_json(run_dir / "stats" / "02_direct_metrics.json", payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None, args.n_jobs))
