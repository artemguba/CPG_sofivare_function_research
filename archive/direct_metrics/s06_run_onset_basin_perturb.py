"""06: Onset with CIs, explicit-IC basins, and perturbation return."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from experiment.article1_direct.common import (
    I_MAX,
    I_MIN,
    LONG_DURATION_MS,
    N_JOBS_DEFAULT,
    STATIC_DURATION_MS,
    assert_in_domain,
    incremental_jobs,
    resolve_run_dir,
    wilson_ci,
    write_json,
)
from experiment.article1_direct.sim import basin_spec, run_current_pair, run_pair
from experiment.article1_direct.windows import first_hold, score_static_last5, sliding_windows

ONSET_I = [round(float(x), 2) for x in np.arange(0.0, 20.01, 0.4)]
ONSET_SEEDS = list(range(14000, 14020))
BASIN_I = [round(float(x), 1) for x in np.arange(6.0, 20.01, 1.0)]
BASIN_ICS = list(range(15000, 15025))
PERTURB_I = [12.0, 13.0, 14.0, 16.0, 18.0, 19.0]
PERTURB_KICKS = [-4.0, -2.0, 2.0, 4.0]
PERTURB_KICK_MS_LIST = [200.0, 500.0]
PERTURB_SEED_START = 16000
PERTURB_SEEDS_MIN = 20
PERTURB_SEEDS_MAX = 150
PERTURB_PRE = 20_000.0


def _logistic(x, x0, k):
    return 1.0 / (1.0 + np.exp(-k * (x - x0)))


def _threshold_ci(i_vals: np.ndarray, p_vals: np.ndarray, level: float, n_boot: int = 2000) -> dict:
    i_vals = np.asarray(i_vals, dtype=float)
    p_vals = np.asarray(p_vals, dtype=float)
    order = np.argsort(i_vals)
    i_vals, p_vals = i_vals[order], p_vals[order]

    def _fit(x, y):
        try:
            popt, _ = curve_fit(_logistic, x, y, p0=(np.median(x), 1.0), maxfev=5000)
            x0, k = popt
            if abs(k) < 1e-6:
                return float("nan")
            return float(x0 + np.log(level / max(1e-6, 1 - level)) / k) if level not in (0.5,) else float(x0)
        except Exception:
            return float("nan")

    point = _fit(i_vals, p_vals)
    rng = np.random.default_rng(20260930)
    boots = []
    n = i_vals.size
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(_fit(i_vals[idx], p_vals[idx]))
    boots = np.asarray(boots, dtype=float)
    boots = boots[np.isfinite(boots)]
    lo = float(np.percentile(boots, 2.5)) if boots.size else float("nan")
    hi = float(np.percentile(boots, 97.5)) if boots.size else float("nan")
    return {"I": point, "ci_low": lo, "ci_high": hi, "level": level}


def worker_onset(i_stim: float, seed: int) -> dict:
    assert_in_domain(i_stim, i_stim)
    result = run_pair(i_stim, i_stim, int(seed), STATIC_DURATION_MS)
    scored = score_static_last5(result)
    scored.update(
        {
            "protocol": "onset",
            "i_stim": float(i_stim),
            "seed": int(seed),
            "duration_ms": STATIC_DURATION_MS,
            "analysis_start_ms": STATIC_DURATION_MS - 5_000.0,
            "analysis_end_ms": STATIC_DURATION_MS,
        }
    )
    return scored


def worker_basin(i_stim: float, ic_seed: int) -> dict:
    spec = basin_spec(int(ic_seed))
    result = run_pair(
        i_stim,
        i_stim,
        int(ic_seed),
        STATIC_DURATION_MS,
        basin=spec,
    )
    scored = score_static_last5(result)
    scored.update(
        {
            "protocol": "basin",
            "i_stim": float(i_stim),
            "ic_seed": int(ic_seed),
            "duration_ms": STATIC_DURATION_MS,
            "analysis_start_ms": STATIC_DURATION_MS - 5_000.0,
            "analysis_end_ms": STATIC_DURATION_MS,
            **{f"ic_{k}": v for k, v in spec.items()},
        }
    )
    return scored


def worker_perturb(i_hold: float, kick: float, kick_ms: float, seed: int) -> dict:
    i_kick = float(np.clip(i_hold + kick, I_MIN, I_MAX))
    t0 = PERTURB_PRE
    t1 = PERTURB_PRE + float(kick_ms)

    def current_fn(t_ms: float) -> tuple[float, float]:
        if t0 <= t_ms < t1:
            val = i_kick
        else:
            val = i_hold
        return val, val

    result = run_current_pair(current_fn, int(seed), LONG_DURATION_MS, i_flex_nominal=i_hold, i_ext_nominal=i_hold)
    windows = sliding_windows(result, 0.0, LONG_DURATION_MS)
    pre = [w for w in windows if w["t_end_ms"] <= t0]
    pre_ok = int(len(pre) >= 2 and pre[-1]["joint_working"] == 1 and pre[-2]["joint_working"] == 1)
    t_ret, cens = first_hold(windows, t_switch=t1, t_end=LONG_DURATION_MS)
    last = windows[-1] if windows else {}
    return {
        "protocol": "perturb",
        "i_hold": float(i_hold),
        "kick_pA": float(kick),
        "kick_ms": float(kick_ms),
        "i_kick": i_kick,
        "seed": int(seed),
        "duration_ms": LONG_DURATION_MS,
        "pre_established": pre_ok,
        "returned": int(pre_ok and not cens),
        "returned_given_pre": int((not cens) if pre_ok else 0),
        "T_return_ms": t_ret,
        "censored": int(cens if pre_ok else 1),
        "phase_error_end": last.get("muscle_phase_error_used", float("nan")),
        "freq_end": last.get("muscle_freq_hz", float("nan")),
    }


def main(run_dir: Path | None = None, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    run_dir = run_dir or resolve_run_dir()
    onset = incremental_jobs(
        [(i, s) for i in ONSET_I for s in ONSET_SEEDS],
        worker_onset,
        run_dir / "raw" / "onset.csv",
        n_jobs,
        ("i_stim", "seed"),
        chunk=max(12, n_jobs),
    )
    onset.to_csv(run_dir / "processed" / "onset.csv", index=False)
    curve = []
    for i, g in onset.groupby("i_stim"):
        n = len(g)
        k = int(g["joint_working"].sum())
        lo, hi = wilson_ci(k, n)
        curve.append({"i_stim": float(i), "p": k / n, "ci_low": lo, "ci_high": hi, "n": n})
    curve_df = pd.DataFrame(curve)
    curve_df.to_csv(run_dir / "processed" / "onset_curve.csv", index=False)
    i50 = _threshold_ci(curve_df["i_stim"], curve_df["p"], 0.5)
    i80 = _threshold_ci(curve_df["i_stim"], curve_df["p"], 0.8)

    basin = incremental_jobs(
        [(i, s) for i in BASIN_I for s in BASIN_ICS],
        worker_basin,
        run_dir / "raw" / "basin.csv",
        n_jobs,
        ("i_stim", "ic_seed"),
        chunk=max(10, n_jobs),
    )
    basin.to_csv(run_dir / "processed" / "basin.csv", index=False)
    basin_sum = (
        basin.groupby("i_stim")
        .agg(n=("ic_seed", "count"), basin_frac=("joint_working", "mean"))
        .reset_index()
    )
    basin_sum.to_csv(run_dir / "processed" / "basin_summary.csv", index=False)

    def _i50_from(df, col_i, col_p):
        sub = df.sort_values(col_i)
        return _threshold_ci(sub[col_i].to_numpy(), sub[col_p].to_numpy(), 0.5)

    perturb_jobs = [
        (i, k, km, s)
        for i in PERTURB_I
        for k in PERTURB_KICKS
        for km in PERTURB_KICK_MS_LIST
        for s in range(PERTURB_SEED_START, PERTURB_SEED_START + PERTURB_SEEDS_MIN)
    ]
    perturb = incremental_jobs(
        perturb_jobs,
        worker_perturb,
        run_dir / "raw" / "perturb.csv",
        n_jobs,
        ("i_hold", "kick_pA", "kick_ms", "seed"),
        chunk=max(8, n_jobs),
    )
    extra_round = 0
    while extra_round < 8:
        by = (
            perturb.groupby(["i_hold", "kick_pA", "kick_ms"], as_index=False)
            .agg(n_pre=("pre_established", "sum"), n=("seed", "count"))
        )
        need = by[(by["n_pre"] < PERTURB_SEEDS_MIN) & (by["n_pre"] > 0)]
        extra = []
        used = {
            (round(float(r.i_hold), 4), round(float(r.kick_pA), 4), round(float(r.kick_ms), 4), int(r.seed))
            for r in perturb.itertuples()
        }
        for r in need.itertuples():
            n_have = int(r.n)
            if n_have >= PERTURB_SEEDS_MAX:
                continue
            add = min(40, PERTURB_SEEDS_MAX - n_have)
            seed = PERTURB_SEED_START
            while add > 0 and seed < PERTURB_SEED_START + PERTURB_SEEDS_MAX:
                key = (round(float(r.i_hold), 4), round(float(r.kick_pA), 4), round(float(r.kick_ms), 4), seed)
                if key not in used:
                    extra.append((float(r.i_hold), float(r.kick_pA), float(r.kick_ms), seed))
                    used.add(key)
                    add -= 1
                seed += 1
        if not extra:
            break
        perturb = incremental_jobs(
            extra,
            worker_perturb,
            run_dir / "raw" / "perturb.csv",
            n_jobs,
            ("i_hold", "kick_pA", "kick_ms", "seed"),
            chunk=max(8, n_jobs),
        )
        extra_round += 1
    perturb.to_csv(run_dir / "processed" / "perturb.csv", index=False)
    perturb_sum = (
        perturb.groupby(["i_hold", "kick_pA", "kick_ms"])
        .agg(
            n=("seed", "count"),
            n_pre=("pre_established", "sum"),
            return_given_pre=("returned_given_pre", "mean"),
            censor_rate=("censored", "mean"),
        )
        .reset_index()
    )
    perturb_sum.to_csv(run_dir / "processed" / "perturb_summary.csv", index=False)

    established = perturb_sum[perturb_sum["n_pre"] > 0]
    min_pre = int(established["n_pre"].min()) if len(established) else 0
    stats = {
        "onset_I50": i50,
        "onset_I80": i80,
        "onset_n_currents": int(len(curve_df)),
        "basin_I50": _i50_from(basin_sum, "i_stim", "basin_frac"),
        "basin_n_currents": int(len(basin_sum)),
        "perturb_min_established": min_pre,
        "perturb_min_established_all_rows": int(perturb_sum["n_pre"].min()) if len(perturb_sum) else 0,
        "perturb_n_groups_ge20": int((perturb_sum["n_pre"] >= PERTURB_SEEDS_MIN).sum()),
        "perturb_n_groups": int(len(perturb_sum)),
        "perturb_summary": perturb_sum.to_dict(orient="records"),
        "ic_ensemble": (
            "Five families of initial conditions: V ~ N(0, 0.5 or 2 mV), "
            "flex/ext phase bias ±8–15 mV, U scaled 0.6–1.4, synaptic noise, "
            "nonzero muscle Cn/F, limb angle q0=π/2±0.4 and angular velocity ±2 rad/s."
        ),
    }
    write_json(run_dir / "stats" / "06_onset_basin_perturb.json", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None, args.n_jobs))
