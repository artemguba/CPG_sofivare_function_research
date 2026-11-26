"""05: Strategies that change reachability relative to a direct-step control."""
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
    incremental_jobs,
    resolve_run_dir,
    write_json,
)
from experiment.article1_direct.sim import run_current_pair
from experiment.article1_direct.windows import first_hold, sliding_windows

SEEDS = list(range(13000, 13008))
METHODS = (
    "control_step",
    "prepulse",
    "via_interior",
    "longer_hold",
    "reset_washout",
    "avoid_boundary",
    "smooth_ramp",
)


def _clip(i: float) -> float:
    return float(np.clip(i, I_MIN, I_MAX))


def _profile(method: str, i_start: float, i_end: float, t_ms: float) -> float:
    t = float(t_ms)
    if method == "control_step":
        return i_start if t < 20_000 else i_end
    if method == "prepulse":
        if t < 18_000:
            return i_start
        if t < 20_000:
            return _clip(i_end + np.sign(i_end - i_start or 1) * 3.0)
        return i_end
    if method == "via_interior":
        if t < 15_000:
            return i_start
        if t < 35_000:
            return 14.0
        return i_end
    if method == "longer_hold":
        return i_start if t < 40_000 else i_end
    if method == "reset_washout":
        if t < 12_000:
            return i_start
        if t < 28_000:
            return 0.0
        return i_end
    if method == "avoid_boundary":
        if t < 12_000:
            return i_start
        if t < 24_000:
            return 16.0
        if t < 36_000:
            return 18.0
        return i_end
    if method == "smooth_ramp":
        if t < 15_000:
            return i_start
        if t < 40_000:
            frac = (t - 15_000) / 25_000
            return i_start + frac * (i_end - i_start)
        return i_end
    raise ValueError(method)


def worker(method: str, i_start: float, i_end: float, seed: int) -> dict:
    switch = {
        "control_step": 20_000.0,
        "prepulse": 20_000.0,
        "via_interior": 35_000.0,
        "longer_hold": 40_000.0,
        "reset_washout": 28_000.0,
        "avoid_boundary": 36_000.0,
        "smooth_ramp": 15_000.0,
    }[method]

    def current_fn(t_ms: float) -> tuple[float, float]:
        val = _profile(method, i_start, i_end, t_ms)
        return val, val

    result = run_current_pair(
        current_fn,
        int(seed),
        LONG_DURATION_MS,
        i_flex_nominal=i_end,
        i_ext_nominal=i_end,
    )
    windows = sliding_windows(result, 0.0, LONG_DURATION_MS)
    t_set, cens = first_hold(windows, t_switch=switch, t_end=LONG_DURATION_MS)
    last = windows[-1] if windows else {}
    di = np.abs(np.diff(result["I_flex"], prepend=result["I_flex"][0]))
    effort = float(np.trapezoid(di, result["t_ms"]))
    i = np.asarray(result["I_flex"], dtype=float)
    return {
        "method": method,
        "i_start": float(i_start),
        "i_end": float(i_end),
        "seed": int(seed),
        "duration_ms": LONG_DURATION_MS,
        "success": int(1 - cens),
        "T_settle_ms": t_set,
        "censored": int(cens),
        "phase_error_end": last.get("muscle_phase_error_used", float("nan")),
        "max_current": float(np.max(i)),
        "min_current": float(np.min(i)),
        "current_excursion": float(np.max(np.abs(i - i_start))),
        "intervention_ms": float(LONG_DURATION_MS - switch),
        "control_effort": effort,
    }


def main(run_dir: Path | None = None, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    run_dir = run_dir or resolve_run_dir()
    hyst = (run_dir / "stats" / "04_hysteresis.json")
    detected = False
    if hyst.exists():
        import json

        detected = bool(json.loads(hyst.read_text(encoding="utf-8")).get("hysteresis_detected", False))
    pairs = [
        (4.0, 14.0),
        (6.0, 16.0),
        (8.0, 16.0),
        (10.0, 18.0),
        (19.0, 10.0),
        (18.0, 12.0),
    ]
    jobs = [(m, a, b, s) for a, b in pairs for m in METHODS for s in SEEDS]
    raw = incremental_jobs(
        jobs,
        worker,
        run_dir / "raw" / "bypass.csv",
        n_jobs,
        ("method", "i_start", "i_end", "seed"),
        chunk=max(6, n_jobs),
    )
    raw.to_csv(run_dir / "processed" / "bypass.csv", index=False)
    ctrl = raw[raw["method"] == "control_step"]
    rows = []
    for method, g in raw.groupby("method"):
        mrg = g.merge(ctrl, on=["i_start", "i_end", "seed"], suffixes=("", "_ctrl"))
        d_success = mrg["success"] - mrg["success_ctrl"]
        try:
            _, p_t = wilcoxon(mrg["T_settle_ms"], mrg["T_settle_ms_ctrl"])
        except ValueError:
            p_t = float("nan")
        rows.append(
            {
                "method": method,
                "p_success": float(g["success"].mean()),
                "p_success_ctrl": float(mrg["success_ctrl"].mean()),
                "delta_success": float(d_success.mean()),
                "T_settle_mean": float(np.nanmean(g.loc[g["censored"] == 0, "T_settle_ms"]))
                if (g["censored"] == 0).any()
                else float("nan"),
                "phase_error_mean": float(np.nanmean(g["phase_error_end"])),
                "current_excursion_mean": float(g["current_excursion"].mean()),
                "intervention_ms_mean": float(g["intervention_ms"].mean()),
                "wilcoxon_T_vs_control_p": float(p_t) if np.isfinite(p_t) else float("nan"),
                "n": int(len(g)),
            }
        )
    summ = pd.DataFrame(rows)
    summ.to_csv(run_dir / "processed" / "bypass_vs_control.csv", index=False)
    stats = {
        "hysteresis_was_detected": detected,
        "interpretation": (
            "Pairwise changes versus control. "
            "If hysteresis was not detected, these are transition strategies, not hysteresis bypass."
        ),
        "methods": summ.to_dict(orient="records"),
    }
    write_json(run_dir / "stats" / "05_bypass.json", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None, args.n_jobs))
