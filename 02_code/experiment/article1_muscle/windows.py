"""Muscle windows and transition events. CPG/joint keys are never used."""
from __future__ import annotations

from typing import Any

import numpy as np

from experiment.article1_muscle.common import N_CYCLES_MIN_STATIC, N_CYCLES_MIN_WINDOW, N_STABLE_WINDOWS, STABLE_HOLD_MS, WINDOW_MS, WINDOW_STEP_MS
from experiment.article1_muscle.metrics import muscle_metrics
from experiment.article1_muscle.regime import classify_muscle
from experiment.article1_muscle.sim import window_slice


def score_window(result: dict[str, Any], t0: float, t1: float, n_cycles_min: int | None = None) -> dict[str, Any]:
    sl = window_slice(result, t0, t1)
    nmin = N_CYCLES_MIN_WINDOW if n_cycles_min is None else int(n_cycles_min)
    metrics = muscle_metrics(sl["t_ms"], sl["F_flex"], sl["F_ext"], n_cycles_min=nmin)
    classified = classify_muscle(metrics, n_cycles_min=nmin)
    classified["t_start_ms"] = float(t0)
    classified["t_end_ms"] = float(t1)
    classified["t_center_ms"] = 0.5 * (t0 + t1)
    classified["analysis_ms"] = float(t1 - t0)
    return classified


def score_static_last5(result: dict[str, Any]) -> dict[str, Any]:
    duration = float(result["duration_ms"])
    return score_window(result, duration - 5_000.0, duration, n_cycles_min=N_CYCLES_MIN_STATIC)


def sliding_windows(result: dict[str, Any], t0: float | None = None, t1: float | None = None, window_ms: float = WINDOW_MS, step_ms: float = WINDOW_STEP_MS) -> list[dict[str, Any]]:
    t = np.asarray(result["t_ms"], dtype=float)
    start = float(t[0] if t0 is None else t0)
    end = float(t[-1] if t1 is None else t1)
    rows = []
    left = start
    while left + window_ms <= end + 1e-9:
        rows.append(score_window(result, left, left + window_ms, n_cycles_min=N_CYCLES_MIN_WINDOW))
        left += step_ms
    return rows


def event_times(windows: list[dict[str, Any]], t_switch: float, key: str, t_end: float, target_on: bool = True) -> dict[str, float | int]:
    post = [w for w in windows if float(w["t_start_ms"]) >= t_switch - 1e-6]
    if not post:
        return {
            "t_first_entry_ms": float("nan"),
            "t_stable_ms": float("nan"),
            "end_success": 0,
            "relapse": 0,
            "censored_first": 1,
            "censored_stable": 1,
            "n_windows_post": 0,
        }
    want = 1 if target_on else 0
    first = float("nan")
    for w in post:
        if int(w.get(key, 0)) == want:
            first = max(0.0, float(w["t_end_ms"]) - t_switch)
            break
    run = 0
    stable = float("nan")
    for i, w in enumerate(post):
        ok = int(w.get(key, 0)) == want
        if ok:
            run += 1
            if run >= N_STABLE_WINDOWS and not np.isfinite(stable):
                w0 = post[i - N_STABLE_WINDOWS + 1]
                span = float(w["t_end_ms"]) - float(w0["t_start_ms"])
                if span >= STABLE_HOLD_MS * 0.8:
                    stable = max(0.0, float(w["t_end_ms"]) - t_switch)
        else:
            run = 0
    end_ok = int(post[-1].get(key, 0)) == want
    relapse = 0
    if np.isfinite(stable):
        after = [w for w in post if float(w["t_end_ms"]) - t_switch > stable]
        if any(int(w.get(key, 0)) != want for w in after):
            relapse = 1
    return {
        "t_first_entry_ms": first,
        "t_stable_ms": stable,
        "end_success": end_ok,
        "relapse": relapse,
        "censored_first": int(not np.isfinite(first)),
        "censored_stable": int(not np.isfinite(stable)),
        "n_windows_post": len(post),
        "obs_horizon_ms": float(t_end - t_switch),
    }


def kaplan_meier(times: np.ndarray, censored: np.ndarray) -> dict[str, Any]:
    times = np.asarray(times, dtype=float)
    censored = np.asarray(censored, dtype=int)
    mask = np.isfinite(times)
    times, censored = times[mask], censored[mask]
    if times.size == 0:
        return {"times": [], "survival": [], "n": 0, "n_events": 0, "median": float("nan"), "rmst": float("nan")}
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
    tmax = float(np.max(times))
    rmst = 0.0
    for i in range(1, len(t_out)):
        rmst += s_out[i - 1] * (t_out[i] - t_out[i - 1])
    rmst += s_out[-1] * max(0.0, tmax - t_out[-1])
    return {
        "times": t_out,
        "survival": s_out,
        "n": int(n),
        "n_events": n_events,
        "n_censored": int(np.sum(censored == 1)),
        "median": median,
        "rmst": float(rmst),
        "rmst_horizon_ms": tmax,
    }
