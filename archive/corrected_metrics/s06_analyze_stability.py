"""06: Onset curve, perturbation return, basins; compare to M>=0.70 boundary."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_additional.common import (
    I_MAX,
    I_MIN,
    N_JOBS_DEFAULT,
    PRIMARY_M,
    SUCCESS_HOLD_MS,
    assert_in_domain,
    incremental_jobs,
    load_l2,
    resolve_run_dir,
    t_settle_ms,
    write_json,
)
from experiment.v6.sim_api import run_simulation
from experiment.v7.metrics_transient import sliding_m_dyn
from experiment.v7.sim_api import run_step_levels

ONSET_I = [round(x, 1) for x in np.arange(0.0, 20.01, 1.0)] + [6.5, 7.0, 7.5, 8.5, 9.0, 9.5]
ONSET_I = sorted(set(float(x) for x in ONSET_I if I_MIN <= x <= I_MAX))
ONSET_SEEDS = list(range(7400, 7406))
ONSET_MS = 7000
ONSET_TRANSIENT = 3000

PERTURB_I = [8.0, 14.0, 19.0]
PERTURB_KICKS = [+4.0, -4.0]
PERTURB_SEEDS = list(range(7500, 7510))
PERTURB_PRE = 4000.0
PERTURB_KICK_MS = 200.0
PERTURB_POST = 6000.0

BASIN_I = [6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 19.0]
BASIN_SEEDS = list(range(7600, 7625))
BASIN_MS = 7000


def worker_onset(i_stim: float, seed: int) -> dict:
    assert_in_domain(i_stim, i_stim)
    r = run_simulation(float(i_stim), float(i_stim), int(seed), duration_ms=ONSET_MS)
    return {
        "protocol": "onset",
        "i_stim": float(i_stim),
        "seed": int(seed),
        "M": float(r.get("M", np.nan)),
        "plv_cpg": float(r.get("plv_cpg", r.get("plv", np.nan))),
        "above": int(float(r.get("M", 0.0)) >= PRIMARY_M),
    }


def worker_perturb(i_hold: float, kick: float, seed: int) -> dict:
    i_kick = float(np.clip(i_hold + kick, I_MIN, I_MAX))
    assert_in_domain(i_hold, i_hold)
    assert_in_domain(i_kick, i_kick)
    t_kick0 = PERTURB_PRE
    t_kick1 = PERTURB_PRE + PERTURB_KICK_MS
    total = PERTURB_PRE + PERTURB_KICK_MS + PERTURB_POST
    levels = [
        (0.0, float(i_hold)),
        (t_kick0, float(i_kick)),
        (t_kick1, float(i_hold)),
    ]
    res = run_step_levels(levels, seed=int(seed), duration_ms=total)
    window_ms = 2000.0
    half_window = window_ms / 2.0
    sl = sliding_m_dyn(
        res["t_ms"],
        res["F_flex"],
        res["F_ext"],
        window_ms=window_ms,
        step_ms=100.0,
    )
    pre = sl["M_dyn"][
        (sl["t_center_ms"] >= t_kick0 - window_ms)
        & (sl["t_center_ms"] <= t_kick0 - half_window)
    ]
    valid_from = t_kick1 + half_window
    t_after_valid, cens = t_settle_ms(
        sl["t_center_ms"],
        sl["M_dyn"],
        t_switch=valid_from,
        t_end=total,
        hold_ms=SUCCESS_HOLD_MS,
    )
    t_ret = (
        float(t_after_valid + half_window)
        if not cens
        else float(total - t_kick1)
    )
    post = sl["M_dyn"][sl["t_center_ms"] >= total - 1500.0]
    return {
        "protocol": "perturb",
        "i_hold": float(i_hold),
        "kick_pA": float(kick),
        "i_kick": i_kick,
        "seed": int(seed),
        "M_pre": float(np.nanmean(pre)) if pre.size else float("nan"),
        "pre_established": int(pre.size > 0 and float(np.nanmean(pre)) >= PRIMARY_M),
        "T_return_ms": float(t_ret),
        "censored": int(cens),
        "returned": int(1 - cens),
        "M_post": float(np.nanmean(post)) if post.size else float("nan"),
    }


def worker_basin(i_stim: float, seed: int) -> dict:
    assert_in_domain(i_stim, i_stim)
    r = run_simulation(float(i_stim), float(i_stim), int(seed), duration_ms=BASIN_MS)
    m = float(r.get("M", np.nan))
    return {
        "protocol": "basin",
        "i_stim": float(i_stim),
        "seed": int(seed),
        "M": m,
        "in_basin": int(np.isfinite(m) and m >= PRIMARY_M),
    }


def _onset_thresholds(onset: pd.DataFrame) -> dict:
    by_i = onset.groupby("i_stim").agg(M_mean=("M", "mean"), frac=("above", "mean"), n=("M", "size"))
    by_i = by_i.reset_index().sort_values("i_stim")
    i50 = float("nan")
    i70 = float("nan")
    for _, r in by_i.iterrows():
        if not np.isfinite(i50) and r["frac"] >= 0.50:
            i50 = float(r["i_stim"])
        if not np.isfinite(i70) and r["frac"] >= 0.70:
            i70 = float(r["i_stim"])
    return {
        "I_onset_frac50": i50,
        "I_onset_frac70": i70,
        "curve": by_i.to_dict(orient="records"),
    }


def main(run_dir: Path | None = None, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    run_dir = run_dir or resolve_run_dir()
    model = os.environ.get("CPG_HISTGB_MODEL", "")
    if "corrected_dynamic_2s" not in model:
        raise RuntimeError("Stability analysis requires corrected dynamic 2 s model")
    onset = incremental_jobs(
        [(i, s) for i in ONSET_I for s in ONSET_SEEDS],
        worker_onset,
        run_dir / "raw" / "stability_onset.csv",
        n_jobs=n_jobs,
        key_cols=("i_stim", "seed"),
        chunk=18,
    )
    perturb = incremental_jobs(
        [(i, k, s) for i in PERTURB_I for k in PERTURB_KICKS for s in PERTURB_SEEDS],
        worker_perturb,
        run_dir / "raw" / "stability_perturb.csv",
        n_jobs=n_jobs,
        key_cols=("i_hold", "kick_pA", "seed"),
        chunk=12,
    )
    basin = incremental_jobs(
        [(i, s) for i in BASIN_I for s in BASIN_SEEDS],
        worker_basin,
        run_dir / "raw" / "stability_basin.csv",
        n_jobs=n_jobs,
        key_cols=("i_stim", "seed"),
        chunk=18,
    )
    onset.to_csv(run_dir / "processed" / "stability_onset.csv", index=False)
    perturb.to_csv(run_dir / "processed" / "stability_perturb.csv", index=False)
    basin.to_csv(run_dir / "processed" / "stability_basin.csv", index=False)

    onset_thr = _onset_thresholds(onset) if len(onset) else {}
    basin_sum = (
        basin.groupby("i_stim")
        .agg(n=("M", "size"), basin_frac=("in_basin", "mean"), M_mean=("M", "mean"))
        .reset_index()
    )
    basin_sum.to_csv(run_dir / "processed" / "stability_basin_summary.csv", index=False)
    pert_rows = []
    for (i_hold, kick), group in perturb.groupby(["i_hold", "kick_pA"]):
        valid = group[group["pre_established"] == 1]
        uncensored = valid[valid["censored"] == 0]
        pert_rows.append(
            {
                "i_hold": float(i_hold),
                "kick_pA": float(kick),
                "n": int(len(group)),
                "n_pre_established": int(len(valid)),
                "pre_rate": float(group["pre_established"].mean()),
                "return_rate_given_precondition": (
                    float(valid["returned"].mean()) if len(valid) else float("nan")
                ),
                "T_return_mean_uncensored": (
                    float(uncensored["T_return_ms"].mean())
                    if len(uncensored)
                    else float("nan")
                ),
                "censor_rate_given_precondition": (
                    float(valid["censored"].mean()) if len(valid) else float("nan")
                ),
                "M_post_mean_given_precondition": (
                    float(valid["M_post"].mean()) if len(valid) else float("nan")
                ),
            }
        )
    pert_sum = pd.DataFrame(pert_rows)
    pert_sum.to_csv(run_dir / "processed" / "stability_perturb_summary.csv", index=False)

    l2 = load_l2(run_dir)
    diag = l2[np.isclose(l2["i_flex"], l2["i_ext"], atol=0.26)].copy()
    diag["above"] = (diag["M_mean"] >= PRIMARY_M).astype(int)
    l2_onset = float("nan")
    for _, r in diag.sort_values("i_flex").iterrows():
        if r["above"] and not np.isfinite(l2_onset):
            l2_onset = float(r["i_flex"])

    reach_path = run_dir / "processed" / "reachability_from_rest_summary.csv"
    reach_i50 = float("nan")
    if reach_path.exists():
        rs = pd.read_csv(reach_path).sort_values("i_end")
        for _, r in rs.iterrows():
            if r["success_rate"] >= 0.50 and not np.isfinite(reach_i50):
                reach_i50 = float(r["i_end"])

    basin_i50 = float("nan")
    for _, r in basin_sum.sort_values("i_stim").iterrows():
        if r["basin_frac"] >= 0.50 and not np.isfinite(basin_i50):
            basin_i50 = float(r["i_stim"])

    payload = {
        "model": model,
        "onset": onset_thr,
        "L2_diagonal_M70_onset_pA": l2_onset,
        "reachability_from_rest_I50_pA": reach_i50,
        "basin_I50_pA": basin_i50,
        "perturb_summary": pert_sum.to_dict(orient="records"),
        "basin_summary": basin_sum.to_dict(orient="records"),
        "boundary_comparison": {
            "M70_static_diagonal": l2_onset,
            "onset_frac50": onset_thr.get("I_onset_frac50"),
            "basin_frac50": basin_i50,
            "reach_success50": reach_i50,
            "note": (
                "These are operational boundaries on the symmetric diagonal, not "
                "proven Floquet multipliers. M>=0.70 is compared, not assumed identical."
            ),
        },
    }
    write_json(run_dir / "stats" / "06_stability.json", payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None, args.n_jobs))
