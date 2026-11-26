"""07: IC fraction (not basin volume) and perturbations with disruption denominators."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import I_MAX, I_MIN, LONG_DURATION_MS, N_JOBS_DEFAULT, STATIC_DURATION_MS, incremental_jobs, wilson_ci, write_json
from experiment.article1_muscle.geometry import pick_point
from experiment.article1_muscle.sim import run_current_pair, run_pair, save_force_csv
from experiment.article1_muscle.windows import event_times, score_static_last5, sliding_windows

BASIN_IC = list(range(46000, 46020))
BASIN_NOISE = list(range(46100, 46105))
PERTURB_KICKS = [0.0, -3.0, -1.5, 1.5, 3.0]
PERTURB_MS = [200.0, 500.0]
PERTURB_SEEDS = list(range(47000, 47016))
PERTURB_PRE = 20_000.0


def worker_basin(i_flex, i_ext, ic_id, noise_seed, noise_percent):
    result = run_pair(i_flex, i_ext, int(noise_seed), STATIC_DURATION_MS, ic_id=int(ic_id), noise_percent=float(noise_percent))
    scored = score_static_last5(result)
    scored.update(
        {
            "protocol": "basin",
            "i_flex": float(i_flex),
            "i_ext": float(i_ext),
            "ic_id": int(ic_id),
            "noise_seed": int(noise_seed),
            "noise_percent": float(noise_percent),
            "duration_ms": STATIC_DURATION_MS,
        }
    )
    return scored


def worker_perturb(i_flex, i_ext, kick, kick_ms, mode, seed):
    t0 = PERTURB_PRE
    t1 = PERTURB_PRE + float(kick_ms)
    i_hold_f, i_hold_e = float(i_flex), float(i_ext)
    i_kf = float(np.clip(i_hold_f + kick, I_MIN, I_MAX))
    i_ke = float(np.clip(i_hold_e + kick, I_MIN, I_MAX))
    if mode == "diff_flex":
        i_kf = float(np.clip(i_hold_f + kick, I_MIN, I_MAX))
        i_ke = float(np.clip(i_hold_e - kick, I_MIN, I_MAX))

    def current_fn(t_ms):
        if t0 <= t_ms < t1:
            return i_kf, i_ke
        return i_hold_f, i_hold_e

    result = run_current_pair(current_fn, int(seed), LONG_DURATION_MS, i_flex_nominal=i_hold_f, i_ext_nominal=i_hold_e)
    windows = sliding_windows(result, 0.0, LONG_DURATION_MS)
    pre = [w for w in windows if w["t_end_ms"] <= t0]
    pre_ok = int(len(pre) >= 3 and all(int(w["muscle_working"]) == 1 for w in pre[-3:]))
    epoch = [w for w in windows if w["t_start_ms"] >= t0 - 1e-6]
    disrupted = int(pre_ok and epoch and int(epoch[0]["muscle_working"]) == 0)
    ev = event_times(windows, t1, "muscle_working", LONG_DURATION_MS, True)
    if kick == 0:
        applied = True
    else:
        applied = abs(i_kf - i_hold_f) >= 0.5 * abs(kick) or abs(i_ke - i_hold_e) >= 0.5 * abs(kick)
    if kick != 0 and not applied:
        disrupted = 0
    recovered = int(kick != 0 and applied and pre_ok and disrupted and not ev["censored_stable"])
    robustness = int(pre_ok and not disrupted and (kick == 0 or applied))
    if kick == 0:
        label = "sham"
    elif not applied:
        label = "kick_not_applied"
    elif not pre_ok:
        label = "pre_not_established"
    elif not disrupted:
        label = "robustness_no_disruption"
    elif recovered:
        label = "recovery"
    else:
        label = "no_recovery"
    return {
        "protocol": "perturb",
        "i_flex": float(i_hold_f),
        "i_ext": float(i_hold_e),
        "i_hold": float(i_hold_f),
        "kick_pA": float(kick),
        "kick_ms": float(kick_ms),
        "mode": mode,
        "i_kick_flex": i_kf,
        "i_kick_ext": i_ke,
        "noise_seed": int(seed),
        "duration_ms": LONG_DURATION_MS,
        "pre_established": pre_ok,
        "kick_applied": int(applied),
        "disrupted": disrupted,
        "recovered_given_disrupted": recovered,
        "robust_no_disruption": robustness,
        "result_label": label,
        "end_success": ev["end_success"],
        "censored": ev["censored_stable"],
        "T_stable_ms": ev["t_stable_ms"],
    }


def main(run_dir: Path, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    agg = pd.read_csv(run_dir / "05_processed" / "static_map.csv")
    points = [p for p in (pick_point(agg, "center"), pick_point(agg, "interior"), pick_point(agg, "boundary")) if p is not None]
    if points:
        basin_jobs = [(a, b, ic, ns, 0.05) for a, b in points for ic in BASIN_IC for ns in BASIN_NOISE]
        basin_jobs += [(a, b, ic, 0, 0.0) for a, b in points for ic in BASIN_IC]
        basin = incremental_jobs(
            basin_jobs,
            worker_basin,
            run_dir / "raw" / "basin.csv",
            n_jobs,
            ("i_flex", "i_ext", "ic_id", "noise_seed", "noise_percent"),
            chunk=max(10, n_jobs),
        )
    else:
        basin = pd.DataFrame()
    if len(basin):
        basin.to_csv(run_dir / "05_processed" / "basin.csv", index=False)
        basin_sum = basin.groupby(["i_flex", "i_ext", "noise_percent"]).agg(n=("ic_id", "count"), k=("muscle_working", "sum"), frac=("muscle_working", "mean")).reset_index()
        basin_sum["ci_low"] = [wilson_ci(int(r.k), int(r.n))[0] for r in basin_sum.itertuples()]
        basin_sum["ci_high"] = [wilson_ci(int(r.k), int(r.n))[1] for r in basin_sum.itertuples()]
        basin_sum["interpretation"] = "fraction of the listed IC distribution, not a basin volume"
        basin_sum.to_csv(run_dir / "05_processed" / "basin_summary.csv", index=False)

    modes = ("iso", "diff_flex")
    hold_pts = points[:2]
    pert_jobs = [(a, b, k, km, m, s) for a, b in hold_pts for k in PERTURB_KICKS for km in PERTURB_MS for m in modes for s in PERTURB_SEEDS]
    perturb = (
        incremental_jobs(
            pert_jobs,
            worker_perturb,
            run_dir / "raw" / "perturb.csv",
            n_jobs,
            ("i_flex", "i_ext", "kick_pA", "kick_ms", "mode", "noise_seed"),
            chunk=max(8, n_jobs),
        )
        if pert_jobs
        else pd.DataFrame()
    )
    if len(perturb):
        perturb.to_csv(run_dir / "05_processed" / "perturb.csv", index=False)
        summ = perturb.groupby(["i_flex", "i_ext", "kick_pA", "kick_ms", "mode"], as_index=False).agg(
            n=("noise_seed", "count"),
            n_pre=("pre_established", "sum"),
            n_disrupted=("disrupted", "sum"),
            n_recovered=("recovered_given_disrupted", "sum"),
            n_robust=("robust_no_disruption", "sum"),
            p_end=("end_success", "mean"),
        )
        summ["p_recover_given_disrupted"] = np.where(summ["n_disrupted"] > 0, summ["n_recovered"] / summ["n_disrupted"], np.nan)
        summ["recovery_denominator"] = "pre_established AND disrupted; sham is excluded from recovered"
        summ.to_csv(run_dir / "05_processed" / "perturb_summary.csv", index=False)
        _save_perturb_examples(run_dir, hold_pts[0])
    stats = {
        "points_pA": points,
        "hardcoded_currents_used": False,
        "basin_design": "20 IC × 5 noise seeds plus 20 IC at noise=0; result is a fraction of this IC distribution, not a basin volume.",
        "perturb_n_pre": int(perturb["pre_established"].sum()) if len(perturb) else 0,
        "perturb_n_disrupted": int(perturb["disrupted"].sum()) if len(perturb) else 0,
        "note_perturb": "Recovery denominator is established AND then disrupted. Sham kick=0 is not recovery. No disruption is robustness to that kick. Disruption is the 2 s muscle window that starts at the kick.",
    }
    write_json(run_dir / "06_statistics" / "07_basin_perturb.json", stats)
    return stats


def _save_perturb_examples(run_dir: Path, point: tuple[float, float]) -> None:
    i_flex, i_ext = point
    for kick, mode, tag in ((0.0, "iso", "sham"), (3.0, "iso", "iso_plus3"), (3.0, "diff_flex", "diff_flex")):
        t0, t1 = PERTURB_PRE, PERTURB_PRE + 500.0
        i_kf = float(np.clip(i_flex + kick, I_MIN, I_MAX))
        i_ke = float(np.clip(i_ext + (kick if mode == "iso" else -kick), I_MIN, I_MAX))

        def current_fn(t_ms, i_kf=i_kf, i_ke=i_ke):
            if t0 <= t_ms < t1:
                return i_kf, i_ke
            return i_flex, i_ext

        result = run_current_pair(current_fn, PERTURB_SEEDS[0], LONG_DURATION_MS, subsample_ms=1.0)
        save_force_csv(result, run_dir / "traces" / "perturb" / f"{tag}_I{i_flex}_{i_ext}.csv")
