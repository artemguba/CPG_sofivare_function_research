"""Windowed direct-regime scoring and censored settle times."""
from __future__ import annotations

from typing import Any

import numpy as np

from experiment.article1_direct.common import SUCCESS_HOLD_MS, WINDOW_MS, WINDOW_STEP_MS
from experiment.article1_direct.metrics import analyze_window
from experiment.article1_direct.regime import classify_regime
from experiment.article1_direct.sim import window_slice


def score_window(result: dict[str, Any], t0: float, t1: float) -> dict[str, Any]:
    sl = window_slice(result, t0, t1)
    metrics = analyze_window(
        sl["t_ms"],
        sl["V_cpg_flex"],
        sl["V_cpg_ext"],
        sl["F_flex"],
        sl["F_ext"],
    )
    classified = classify_regime(metrics)
    classified["t_start_ms"] = float(t0)
    classified["t_end_ms"] = float(t1)
    classified["t_center_ms"] = 0.5 * (t0 + t1)
    classified["analysis_ms"] = float(t1 - t0)
    return classified


def score_static_last5(result: dict[str, Any]) -> dict[str, Any]:
    duration = float(result["duration_ms"])
    return score_window(result, duration - 5_000.0, duration)


def sliding_windows(
    result: dict[str, Any],
    t0: float | None = None,
    t1: float | None = None,
    window_ms: float = WINDOW_MS,
    step_ms: float = WINDOW_STEP_MS,
) -> list[dict[str, Any]]:
    t = np.asarray(result["t_ms"], dtype=float)
    start = float(t[0] if t0 is None else t0)
    end = float(t[-1] if t1 is None else t1)
    rows = []
    left = start
    while left + window_ms <= end + 1e-9:
        rows.append(score_window(result, left, left + window_ms))
        left += step_ms
    return rows


def first_hold(
    windows: list[dict[str, Any]],
    t_switch: float,
    key: str = "joint_working",
    hold_ms: float = SUCCESS_HOLD_MS,
    t_end: float | None = None,
) -> tuple[float, int]:
    """First time after t_switch when `key` holds for hold_ms. Censored if never.

    Detection cannot precede the right edge of the first complete window.
    """
    if not windows:
        return float("nan"), 1
    if t_end is None:
        t_end = float(windows[-1]["t_end_ms"])
    half = 0.5 * float(windows[0]["analysis_ms"])
    detectable_from = t_switch + half
    run = 0.0
    last_t = None
    for row in windows:
        t_center = float(row["t_center_ms"])
        if t_center < detectable_from:
            continue
        ok = int(row.get(key, 0)) == 1
        if last_t is None:
            last_t = t_center
        dt = float(t_center - last_t)
        last_t = t_center
        if ok:
            run += max(dt, 0.0)
            if run >= hold_ms or (dt == 0.0 and hold_ms <= float(row["analysis_ms"])):
                # Report settle at the right edge of the confirming window.
                settle = max(0.0, float(row["t_end_ms"]) - t_switch)
                return settle, 0
        else:
            run = 0.0
    return float(t_end - t_switch), 1


def kaplan_meier(times: np.ndarray, censored: np.ndarray) -> dict[str, Any]:
    times = np.asarray(times, dtype=float)
    censored = np.asarray(censored, dtype=int)
    mask = np.isfinite(times)
    times, censored = times[mask], censored[mask]
    if times.size == 0:
        return {"times": [], "survival": [], "n": 0, "n_events": 0, "median": float("nan")}
    order = np.argsort(times)
    times, censored = times[order], censored[order]
    n = times.size
    at_risk = n
    surv = 1.0
    t_out = [0.0]
    s_out = [1.0]
    n_events = 0
    for t, c in zip(times, censored):
        if c == 0:
            surv *= 1.0 - 1.0 / max(at_risk, 1)
            n_events += 1
            t_out.append(float(t))
            s_out.append(float(surv))
        at_risk -= 1
    median = float("nan")
    for t, s in zip(t_out, s_out):
        if s <= 0.5:
            median = float(t)
            break
    return {
        "times": t_out,
        "survival": s_out,
        "n": int(n),
        "n_events": int(n_events),
        "n_censored": int(np.sum(censored == 1)),
        "median": median,
    }
