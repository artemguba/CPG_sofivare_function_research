"""Kaplan–Meier with right censoring (NaN = not observed by the horizon) and restricted mean survival time."""
from __future__ import annotations

import numpy as np


def km_curve(times: np.ndarray, horizon: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(times, dtype=float)
    event = np.isfinite(t) & (t <= horizon)
    tt = np.where(event, t, horizon)
    order = np.argsort(tt)
    tt, event = tt[order], event[order]
    n = tt.size
    xs, ss = [0.0], [1.0]
    s = 1.0
    at_risk = n
    i = 0
    while i < n:
        j = i
        d = 0
        while j < n and tt[j] == tt[i]:
            d += int(event[j])
            j += 1
        if d:
            s *= 1.0 - d / at_risk
            xs.append(float(tt[i]))
            ss.append(s)
        at_risk -= j - i
        i = j
    return np.asarray(xs), np.asarray(ss)


def km_rmst(times: np.ndarray, horizon: float, n_boot: int = 1000, seed: int = 5) -> dict:
    """Survival S(t) = P(event not yet happened). RMST of the time-to-event, restricted to ``horizon``."""
    t = np.asarray(times, dtype=float)
    if t.size == 0:
        return {"median_ms": np.nan, "rmst_ms": np.nan, "rmst_ci": [np.nan, np.nan], "n": 0, "n_events": 0}

    def rmst(x):
        xs, ss = km_curve(x, horizon)
        edges = np.append(xs, horizon)
        return float(np.sum(ss * np.diff(edges)))

    xs, ss = km_curve(t, horizon)
    below = np.flatnonzero(ss <= 0.5)
    med = float(xs[below[0]]) if below.size else np.nan
    rng = np.random.default_rng(seed)
    boots = [rmst(t[rng.integers(0, t.size, t.size)]) for _ in range(n_boot)]
    return {"median_ms": med, "rmst_ms": rmst(t), "rmst_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "n": int(t.size),
            "n_events": int(np.sum(np.isfinite(t) & (t <= horizon)))}
