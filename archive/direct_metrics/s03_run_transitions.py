"""03: 60 s current-switch experiments with censored settle times."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_direct.common import (
    I_MAX,
    I_MIN,
    LONG_DURATION_MS,
    N_JOBS_DEFAULT,
    incremental_jobs,
    resolve_run_dir,
    save_trace_csv,
    write_json,
)
from experiment.article1_direct.sim import run_current_pair
from experiment.article1_direct.windows import first_hold, kaplan_meier, sliding_windows

FROM_REST_SEEDS = list(range(10000, 10010))
PAIR_SEEDS = list(range(10100, 10110))
PRE_MS = 30_000.0
POST_MS = 30_000.0


def _pick_region(agg: pd.DataFrame, region: str) -> tuple[float, float]:
    sub = agg[agg["region_class"] == region]
    if not len(sub):
        sub = agg.sort_values("p_joint", ascending=region != "exterior")
    row = sub.sort_values("dist_to_center").iloc[0]
    return float(row.i_flex), float(row.i_ext)


def _symmetric(i: float) -> tuple[float, float]:
    i = float(np.clip(i, I_MIN, I_MAX))
    return i, i


def worker_from_rest(i_target: float, seed: int) -> dict:
    def current_fn(t_ms: float) -> tuple[float, float]:
        return _symmetric(i_target)

    result = run_current_pair(current_fn, int(seed), LONG_DURATION_MS, i_flex_nominal=i_target, i_ext_nominal=i_target)
    windows = sliding_windows(result, 0.0, LONG_DURATION_MS)
    t_set, cens = first_hold(windows, t_switch=0.0, t_end=LONG_DURATION_MS)
    last = windows[-1] if windows else {}
    return {
        "protocol": "from_rest",
        "transition_type": "from_rest",
        "i_start": 0.0,
        "i_end": float(i_target),
        "seed": int(seed),
        "duration_ms": LONG_DURATION_MS,
        "pre_established": 1,
        "success": int(1 - cens),
        "success_given_pre": int(1 - cens),
        "T_settle_ms": t_set,
        "censored": int(cens),
        "joint_working_end": int(last.get("joint_working", 0)),
        "phase_error_end": last.get("muscle_phase_error_used", float("nan")),
    }


def worker_pair(
    i_start: float,
    i_end: float,
    seed: int,
    transition_type: str,
) -> dict:
    def current_fn(t_ms: float) -> tuple[float, float]:
        i = i_start if t_ms < PRE_MS else i_end
        return _symmetric(i)

    result = run_current_pair(
        current_fn,
        int(seed),
        LONG_DURATION_MS,
        i_flex_nominal=i_end,
        i_ext_nominal=i_end,
    )
    windows = sliding_windows(result, 0.0, LONG_DURATION_MS)
    pre = [w for w in windows if w["t_end_ms"] <= PRE_MS]
    pre_ok = int(len(pre) >= 2 and pre[-1]["joint_working"] == 1 and pre[-2]["joint_working"] == 1)
    t_set, cens = first_hold(windows, t_switch=PRE_MS, t_end=LONG_DURATION_MS)
    last = windows[-1] if windows else {}
    out = {
        "protocol": "pair",
        "transition_type": transition_type,
        "i_start": float(i_start),
        "i_end": float(i_end),
        "seed": int(seed),
        "duration_ms": LONG_DURATION_MS,
        "pre_established": pre_ok,
        "success": int(pre_ok and not cens),
        "success_given_pre": int((not cens) if pre_ok else 0),
        "T_settle_ms": t_set,
        "censored": int(cens if pre_ok else 1),
        "joint_working_end": int(last.get("joint_working", 0)),
        "phase_error_end": last.get("muscle_phase_error_used", float("nan")),
    }
    return out


def _save_pair_trace(run_dir: Path, row: dict) -> dict:
    trace = row.pop("_trace", None)
    if trace is not None:
        name = f"{row['transition_type']}_{row['i_start']:.1f}_{row['i_end']:.1f}_s{row['seed']}.csv"
        save_trace_csv(
            run_dir / "traces" / "transitions" / name,
            trace["t_ms"],
            I_flex=trace["I_flex"],
            F_flex=trace["F_flex"],
            F_ext=trace["F_ext"],
            V_cpg_flex=trace["V_cpg_flex"],
            V_cpg_ext=trace["V_cpg_ext"],
        )
    return row


def main(run_dir: Path | None = None, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    run_dir = run_dir or resolve_run_dir()
    agg = pd.read_csv(run_dir / "processed" / "static_map.csv")
    rest_targets = [round(float(x), 1) for x in np.arange(4.0, 20.01, 1.0)]
    rest_jobs = [(i, s) for i in rest_targets for s in FROM_REST_SEEDS]
    rest = incremental_jobs(
        rest_jobs,
        worker_from_rest,
        run_dir / "raw" / "transitions_from_rest.csv",
        n_jobs,
        ("i_end", "seed"),
        chunk=max(8, n_jobs),
    )

    center = _pick_region(agg, "center")[0]
    interior = _pick_region(agg, "interior")[0] if (agg["region_class"] == "interior").any() else 14.0
    boundary = _pick_region(agg, "boundary")[0] if (agg["region_class"] == "boundary").any() else 8.0
    exterior = _pick_region(agg, "exterior")[0] if (agg["region_class"] == "exterior").any() else 4.0
    pairs = [
        (interior, interior + 2.0 if interior + 2 <= I_MAX else interior - 2.0, "inside_work"),
        (interior, min(I_MAX, interior + 4.0), "inside_work_far"),
        (boundary, center, "boundary_to_center"),
        (center, boundary, "center_to_boundary"),
        (center, exterior, "work_to_out"),
        (exterior, center, "out_to_work"),
        (boundary, exterior, "boundary_to_out"),
        (exterior, boundary, "out_to_boundary"),
    ]
    pair_jobs = [
        (float(a), float(np.clip(b, I_MIN, I_MAX)), seed, kind)
        for a, b, kind in pairs
        for seed in PAIR_SEEDS
    ]

    pairs_df = incremental_jobs(
        pair_jobs,
        worker_pair,
        run_dir / "raw" / "transitions_pairs.csv",
        n_jobs,
        ("i_start", "i_end", "seed", "transition_type"),
        chunk=max(6, n_jobs),
    )
    if "_trace" in pairs_df.columns:
        for _, row in pairs_df.iterrows():
            pass
        pairs_df = pairs_df.drop(columns=["_trace"], errors="ignore")
    rest.to_csv(run_dir / "processed" / "transitions_from_rest.csv", index=False)
    pairs_df.to_csv(run_dir / "processed" / "transitions_pairs.csv", index=False)
    for i_target in (6.0, 12.0, 14.0, 18.0):
        result = run_current_pair(
            lambda t, tgt=i_target: (tgt, tgt),
            FROM_REST_SEEDS[0],
            LONG_DURATION_MS,
            i_flex_nominal=i_target,
            i_ext_nominal=i_target,
        )
        save_trace_csv(
            run_dir / "traces" / "transitions" / f"from_rest_{i_target:.1f}.csv",
            result["t_ms"],
            I_flex=result["I_flex"],
            F_flex=result["F_flex"],
            F_ext=result["F_ext"],
            V_cpg_flex=result["V_cpg_flex"],
            V_cpg_ext=result["V_cpg_ext"],
        )
    for kind, i_start, i_end in [(p[2], p[0], p[1]) for p in pairs]:
        result = run_current_pair(
            lambda t, a=i_start, b=i_end: ((a, a) if t < PRE_MS else (b, b)),
            PAIR_SEEDS[0],
            LONG_DURATION_MS,
            i_flex_nominal=i_end,
            i_ext_nominal=i_end,
        )
        save_trace_csv(
            run_dir / "traces" / "transitions" / f"{kind}_{i_start:.1f}_{i_end:.1f}.csv",
            result["t_ms"],
            I_flex=result["I_flex"],
            F_flex=result["F_flex"],
            F_ext=result["F_ext"],
            V_cpg_flex=result["V_cpg_flex"],
            V_cpg_ext=result["V_cpg_ext"],
        )

    def _summ(df: pd.DataFrame, name: str) -> dict:
        km = kaplan_meier(df["T_settle_ms"].to_numpy(), df["censored"].to_numpy())
        return {
            "name": name,
            "n_planned": int(len(df)),
            "n_pre_established": int(df["pre_established"].sum()),
            "n_success": int(df["success"].sum()),
            "success_rate": float(df["success"].mean()) if len(df) else float("nan"),
            "success_given_pre": float(df.loc[df["pre_established"] == 1, "success_given_pre"].mean())
            if (df["pre_established"] == 1).any()
            else float("nan"),
            "n_censored": int(df["censored"].sum()),
            "km_median_ms": km["median"],
            "km_n_events": km["n_events"],
        }

    stats = {
        "from_rest": _summ(rest, "from_rest"),
        "pairs": [_summ(g, str(name)) for name, g in pairs_df.groupby("transition_type")],
        "km_from_rest": kaplan_meier(rest["T_settle_ms"].to_numpy(), rest["censored"].to_numpy()),
    }
    write_json(run_dir / "stats" / "03_transitions.json", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None, args.n_jobs))
