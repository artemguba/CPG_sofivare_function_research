"""03: Dense diagonal onset 5.5–7.5 pA and 60 s nested-window hold. No forced I50."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from experiment.article1_muscle.common import LONG_DURATION_MS, N_JOBS_DEFAULT, STATIC_DURATION_MS, WINDOW_MS, incremental_jobs, write_json
from experiment.article1_muscle.sim import run_pair
from experiment.article1_muscle.stats import bootstrap_i50_by_seed, cluster_bootstrap_mean, nested_variance_components, stratified_onset_curve
from experiment.article1_muscle.windows import score_static_last5, score_window

ONSET_I = [round(float(x), 2) for x in np.arange(5.5, 7.5 + 1e-9, 0.25)]
ONSET_SEEDS = list(range(42000, 42020))
LONG_SEEDS = list(range(42100, 42108))


def worker_onset(i_stim, seed):
    result = run_pair(i_stim, i_stim, int(seed), STATIC_DURATION_MS)
    scored = score_static_last5(result)
    scored.update({"protocol": "onset", "i_stim": float(i_stim), "noise_seed": int(seed), "duration_ms": STATIC_DURATION_MS})
    return scored


def _select(agg: pd.DataFrame) -> pd.DataFrame:
    picks = []
    for region, n in (("center", 4), ("interior", 4), ("boundary", 6), ("exterior", 4)):
        sub = agg[agg["region_class"] == region]
        if len(sub):
            picks.append(sub.sort_values("dist_to_center").head(n))
    if not picks:
        return agg.head(4)
    return pd.concat(picks, ignore_index=True).drop_duplicates(["i_flex", "i_ext"])


def worker_long(i_flex, i_ext, seed, region):
    result = run_pair(i_flex, i_ext, int(seed), LONG_DURATION_MS)
    windows = []
    left = 5_000.0
    while left + WINDOW_MS <= LONG_DURATION_MS + 1e-9:
        windows.append(score_window(result, left, left + WINDOW_MS))
        left += WINDOW_MS
    y = np.array([w["muscle_working"] for w in windows], dtype=float)
    lost = int(y.size and y[0] == 1 and np.any(y == 0))
    t_loss = float("nan")
    if lost:
        for i, v in enumerate(y):
            if v == 0:
                t_loss = 5_000.0 + i * WINDOW_MS
                break
    return {
        "i_flex": float(i_flex),
        "i_ext": float(i_ext),
        "noise_seed": int(seed),
        "region_class": region,
        "duration_ms": LONG_DURATION_MS,
        "n_windows": int(len(windows)),
        "time_in_regime": float(np.mean(y)) if y.size else float("nan"),
        "end_working": int(y[-1]) if y.size else 0,
        "lost_regime": lost,
        "t_loss_ms": t_loss,
        "windows_are_independent": 0,
    }


def main(run_dir: Path, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    onset = incremental_jobs([(i, s) for i in ONSET_I for s in ONSET_SEEDS], worker_onset, run_dir / "raw" / "onset.csv", n_jobs, ("i_stim", "noise_seed"), chunk=max(12, n_jobs))
    onset.to_csv(run_dir / "05_processed" / "onset.csv", index=False)
    curve = stratified_onset_curve(onset, "i_stim", "muscle_working", "noise_seed")
    curve.to_csv(run_dir / "05_processed" / "onset_curve.csv", index=False)
    i50 = bootstrap_i50_by_seed(onset, "i_stim", "muscle_working", "noise_seed")
    local = curve[(curve["i_stim"] >= 5.5) & (curve["i_stim"] <= 7.5)]
    local_note = "empirical local transition; not a global I50"
    if len(local):
        above = local[local["p"] >= 0.8]
        below = local[local["p"] < 0.5]
        local_note = {
            "first_p_ge_0.8": float(above["i_stim"].min()) if len(above) else float("nan"),
            "last_p_lt_0.5": float(below["i_stim"].max()) if len(below) else float("nan"),
        }

    agg = pd.read_csv(run_dir / "05_processed" / "static_map.csv")
    points = _select(agg)
    jobs = [(float(r.i_flex), float(r.i_ext), s, str(r.region_class)) for r in points.itertuples() for s in LONG_SEEDS]
    long = incremental_jobs(jobs, worker_long, run_dir / "raw" / "longrun.csv", n_jobs, ("i_flex", "i_ext", "noise_seed", "region_class"), chunk=max(6, n_jobs))
    long.to_csv(run_dir / "05_processed" / "longrun.csv", index=False)
    by = long.groupby("region_class").agg(n=("noise_seed", "count"), time_in_regime=("time_in_regime", "mean"), lost=("lost_regime", "mean")).reset_index()
    stats = {
        "onset_I50": i50,
        "local_transition": local_note,
        "onset_n_currents": int(len(curve)),
        "by_region": by.to_dict(orient="records"),
        "nested_variance": nested_variance_components(long.assign(point=long["i_flex"].astype(str) + "_" + long["i_ext"].astype(str)), "time_in_regime", "point"),
        "note": "Windows of one 60 s trajectory are nested, not independent observations.",
    }
    if (long["region_class"] == "center").any() and (long["region_class"] == "boundary").any():
        u, p = mannwhitneyu(long.loc[long["region_class"] == "center", "time_in_regime"], long.loc[long["region_class"] == "boundary", "time_in_regime"], alternative="two-sided")
        m, lo, hi = cluster_bootstrap_mean(long["time_in_regime"].to_numpy(), long["noise_seed"].to_numpy())
        stats["center_vs_boundary"] = {"u": float(u), "p": float(p), "cluster_mean": m, "ci_low": lo, "ci_high": hi}
    write_json(run_dir / "06_statistics" / "03_onset_longrun.json", stats)
    return stats
