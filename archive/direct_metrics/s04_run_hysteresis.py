"""04: Hysteresis protocols with reverse order, sham, reset and washout."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiment.article1_direct.common import (
    I_MAX,
    I_MIN,
    LONG_DURATION_MS,
    N_JOBS_DEFAULT,
    holm,
    incremental_jobs,
    resolve_run_dir,
    save_trace_csv,
    wilson_ci,
    write_json,
)
from experiment.article1_direct.sim import run_current_pair
from experiment.article1_direct.stats_extra import loop_area, permutation_mean_abs_delta
from experiment.article1_direct.windows import score_static_last5

TARGETS = [round(float(x), 1) for x in np.arange(8.0, 18.01, 1.0)]
SEEDS = list(range(11000, 11010))
HOLD_SEEDS = list(range(12000, 12008))
HOLD_MS_LIST = [5_000.0, 15_000.0, 30_000.0]
PROTOCOLS = ("up", "down", "sham", "reset", "washout", "up_up", "down_down")


def _clip(i: float) -> float:
    return float(np.clip(i, I_MIN, I_MAX))


def _current(protocol: str, target: float, t_ms: float) -> float:
    t = float(t_ms)
    i = float(target)
    if protocol == "up":
        if t < 10_000:
            return 0.0
        if t < 25_000:
            return _clip(0.0 + (i - 0.0) * (t - 10_000) / 15_000)
        return i
    if protocol == "down":
        if t < 10_000:
            return 20.0
        if t < 25_000:
            return _clip(20.0 + (i - 20.0) * (t - 10_000) / 15_000)
        return i
    if protocol == "sham":
        return i
    if protocol == "reset":
        if t < 20_000:
            return 0.0
        return i
    if protocol == "washout":
        if t < 15_000:
            return i
        if t < 35_000:
            return 0.0
        return i
    if protocol == "up_up":
        if t < 8_000:
            return 0.0
        if t < 20_000:
            return i
        if t < 32_000:
            return _clip(min(I_MAX, i + 4.0))
        return i
    if protocol == "down_down":
        if t < 8_000:
            return 20.0
        if t < 20_000:
            return i
        if t < 32_000:
            return _clip(max(I_MIN, i - 4.0))
        return i
    raise ValueError(protocol)


def worker(protocol: str, target: float, seed: int) -> dict:
    rng = np.random.default_rng(int(seed))
    order = list(PROTOCOLS)
    rng.shuffle(order)
    randomized_rank = order.index(protocol)

    def current_fn(t_ms: float) -> tuple[float, float]:
        val = _current(protocol, target, t_ms)
        return val, val

    result = run_current_pair(
        current_fn,
        int(seed),
        LONG_DURATION_MS,
        i_flex_nominal=target,
        i_ext_nominal=target,
    )
    scored = score_static_last5(result)
    scored.update(
        {
            "protocol": protocol,
            "i_target": float(target),
            "seed": int(seed),
            "duration_ms": LONG_DURATION_MS,
            "analysis_start_ms": LONG_DURATION_MS - 5_000.0,
            "analysis_end_ms": LONG_DURATION_MS,
            "randomized_rank": int(randomized_rank),
        }
    )
    return scored


def worker_hold(target: float, hold_ms: float, direction: str, seed: int) -> dict:
    start = 0.0 if direction == "up" else 20.0

    def current_fn(t_ms: float) -> tuple[float, float]:
        if t_ms < 10_000:
            val = start
        elif t_ms < 10_000 + hold_ms:
            frac = (t_ms - 10_000) / hold_ms
            val = start + frac * (target - start)
        else:
            val = target
        return val, val

    result = run_current_pair(current_fn, int(seed), LONG_DURATION_MS, i_flex_nominal=target, i_ext_nominal=target)
    scored = score_static_last5(result)
    scored.update(
        {
            "protocol": "hold_duration",
            "i_target": float(target),
            "hold_ms": float(hold_ms),
            "direction": direction,
            "seed": int(seed),
            "duration_ms": LONG_DURATION_MS,
            "analysis_start_ms": LONG_DURATION_MS - 5_000.0,
            "analysis_end_ms": LONG_DURATION_MS,
        }
    )
    return scored


def _mcnemar(a: np.ndarray, b: np.ndarray) -> float:
    both = (a == 1) & (b == 1)
    none = (a == 0) & (b == 0)
    del both, none
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    if n01 + n10 == 0:
        return 1.0
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    from scipy.stats import chi2

    return float(chi2.sf(stat, 1))


def main(run_dir: Path | None = None, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    run_dir = run_dir or resolve_run_dir()
    jobs = [(p, t, s) for t in TARGETS for p in PROTOCOLS for s in SEEDS]
    raw = incremental_jobs(
        jobs,
        worker,
        run_dir / "raw" / "hysteresis.csv",
        n_jobs,
        ("protocol", "i_target", "seed"),
        chunk=max(8, n_jobs),
    )
    raw.to_csv(run_dir / "processed" / "hysteresis.csv", index=False)

    hold_jobs = [
        (t, h, d, s)
        for t in TARGETS
        for h in HOLD_MS_LIST
        for d in ("up", "down")
        for s in HOLD_SEEDS
    ]
    hold = incremental_jobs(
        hold_jobs,
        worker_hold,
        run_dir / "raw" / "hysteresis_hold.csv",
        n_jobs,
        ("i_target", "hold_ms", "direction", "seed"),
        chunk=max(8, n_jobs),
    )
    hold.to_csv(run_dir / "processed" / "hysteresis_hold.csv", index=False)

    # Save one representative trace per protocol at 12 pA.
    for protocol in PROTOCOLS:
        hit = raw[(raw["protocol"] == protocol) & (raw["i_target"] == 12.0)]
        if not len(hit):
            continue
        seed = int(hit["seed"].iloc[0])
        result = run_current_pair(
            lambda t, p=protocol: (_current(p, 12.0, t), _current(p, 12.0, t)),
            seed,
            LONG_DURATION_MS,
            i_flex_nominal=12.0,
            i_ext_nominal=12.0,
        )
        save_trace_csv(
            run_dir / "traces" / "hysteresis" / f"{protocol}_12pA_s{seed}.csv",
            result["t_ms"],
            I_flex=result["I_flex"],
            F_flex=result["F_flex"],
            F_ext=result["F_ext"],
            V_cpg_flex=result["V_cpg_flex"],
            V_cpg_ext=result["V_cpg_ext"],
        )

    up = raw[raw["protocol"] == "up"]
    down = raw[raw["protocol"] == "down"]
    merged = up.merge(down, on=["i_target", "seed"], suffixes=("_up", "_down"))
    pvals = []
    rows = []
    for target, g in merged.groupby("i_target"):
        p_up = float(g["joint_working_up"].mean())
        p_down = float(g["joint_working_down"].mean())
        p_mc = _mcnemar(g["joint_working_up"].to_numpy(), g["joint_working_down"].to_numpy())
        try:
            wstat, wp = wilcoxon(
                g["muscle_phase_error_used_up"].fillna(90),
                g["muscle_phase_error_used_down"].fillna(90),
            )
        except ValueError:
            wstat, wp = float("nan"), float("nan")
        pvals.append(p_mc)
        n = len(g)
        k = int((g["joint_working_up"] != g["joint_working_down"]).sum())
        lo, hi = wilson_ci(int(g["joint_working_up"].sum()), n)
        rows.append(
            {
                "i_target": float(target),
                "p_up": p_up,
                "p_down": p_down,
                "delta_p": p_down - p_up,
                "mcnemar_p": p_mc,
                "wilcoxon_phase_p": float(wp) if np.isfinite(wp) else float("nan"),
                "n": n,
                "n_discordant": k,
                "p_up_ci_low": lo,
                "p_up_ci_high": hi,
            }
        )
    cmp = pd.DataFrame(rows)
    if len(cmp):
        cmp["mcnemar_p_holm"] = holm(list(cmp["mcnemar_p"]))
    cmp.to_csv(run_dir / "processed" / "hysteresis_up_vs_down.csv", index=False)

    hold_sum = (
        hold.groupby(["hold_ms", "direction"])["joint_working"]
        .mean()
        .reset_index()
        .rename(columns={"joint_working": "p_joint"})
    )
    hist_confirmed = bool(len(cmp) and (cmp["mcnemar_p_holm"] < 0.05).any())
    perm = permutation_mean_abs_delta(merged) if len(merged) else {"observed": float("nan"), "p": float("nan"), "n_perm": 0}
    area = (
        loop_area(cmp["i_target"].to_numpy(), cmp["p_up"].to_numpy(), cmp["p_down"].to_numpy())
        if len(cmp)
        else float("nan")
    )
    stats = {
        "hysteresis_detected": hist_confirmed,
        "up_vs_down": cmp.to_dict(orient="records"),
        "hold_summary": hold_sum.to_dict(orient="records"),
        "permutation_mean_abs_delta_p": perm,
        "loop_area_abs_dp": area,
        "n_targets": int(len(cmp)),
        "note": (
            "Null: state at the same current does not depend on history. "
            "If Holm-adjusted McNemar tests are all non-significant and the permutation "
            "test of mean |Δp| is non-significant, hysteresis is not detected."
        ),
    }
    write_json(run_dir / "stats" / "04_hysteresis.json", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None, args.n_jobs))
