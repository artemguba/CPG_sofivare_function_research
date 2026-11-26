"""Cycle-wise 1:1 scoring. Does not change muscle_working thresholds."""
from __future__ import annotations

from typing import Any

import numpy as np

from experiment.article1_muscle.metrics import (
    _channel,
    _lowpass,
    error_from_180,
)


def cycle_pairs(t: np.ndarray, peaks_a: np.ndarray, peaks_b: np.ndarray) -> dict[str, Any]:
    """For cycles of A, count B peaks inside (t_a[k], t_a[k+1])."""
    if peaks_a.size < 2:
        empty = {
            "n_cycles": 0, "n_1to1": 0, "n_missed": 0, "n_extra": 0, "share_1to1": float("nan"),
            "phase_1to1_deg": float("nan"), "lags_rad": np.array([]), "counts": np.array([], dtype=int),
        }
        return empty
    ta, tb = t[peaks_a], t[peaks_b]
    counts, lags = [], []
    for k in range(ta.size - 1):
        per = ta[k + 1] - ta[k]
        inside = tb[(tb >= ta[k]) & (tb < ta[k + 1])]
        counts.append(int(inside.size))
        if inside.size == 1 and per > 0:
            lags.append(2 * np.pi * (inside[0] - ta[k]) / per)
    counts = np.asarray(counts, dtype=int)
    n = int(counts.size)
    n1 = int(np.sum(counts == 1))
    phase = float(np.degrees(np.angle(np.mean(np.exp(1j * np.asarray(lags)))))) if lags else float("nan")
    return {
        "n_cycles": n,
        "n_1to1": n1,
        "n_missed": int(np.sum(counts == 0)),
        "n_extra": int(np.sum(counts >= 2)),
        "share_1to1": float(n1 / n) if n else float("nan"),
        "phase_1to1_deg": phase,
        "lags_rad": np.asarray(lags, dtype=float),
        "counts": counts,
    }


def one_to_one(t: np.ndarray, ff: np.ndarray, fe: np.ndarray) -> dict[str, Any]:
    t = np.asarray(t, dtype=float)
    ff = np.asarray(ff, dtype=float)
    fe = np.asarray(fe, dtype=float)
    dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0
    fs = 1000.0 / dt
    cf = _channel(t, ff, _lowpass(ff, fs))
    ce = _channel(t, fe, _lowpass(fe, fs))
    fx = cycle_pairs(t, cf["peaks"], ce["peaks"])
    ex = cycle_pairs(t, ce["peaks"], cf["peaks"])
    share = float(min(fx["share_1to1"], ex["share_1to1"])) if np.isfinite(fx["share_1to1"]) and np.isfinite(ex["share_1to1"]) else float("nan")
    return {
        "n_flex_cycles": fx["n_cycles"],
        "n_ext_cycles": ex["n_cycles"],
        "n_flex_1to1": fx["n_1to1"],
        "n_ext_1to1": ex["n_1to1"],
        "n_flex_missed_ant": fx["n_missed"],
        "n_flex_extra_ant": fx["n_extra"],
        "n_ext_missed_ant": ex["n_missed"],
        "n_ext_extra_ant": ex["n_extra"],
        "share_1to1_flexref": fx["share_1to1"],
        "share_1to1_extref": ex["share_1to1"],
        "share_1to1": share,
        "phase_1to1_flexref_deg": fx["phase_1to1_deg"],
        "phase_1to1_extref_deg": ex["phase_1to1_deg"],
        "phase_error_1to1_flexref_deg": error_from_180(fx["phase_1to1_deg"]),
        "flex_cycle_ant_counts": fx["counts"],
        "ext_cycle_ant_counts": ex["counts"],
        "flex_1to1_lags_rad": fx["lags_rad"],
        "n_peaks_flex": int(cf["peaks"].size),
        "n_peaks_ext": int(ce["peaks"].size),
        "peak_idx_flex": cf["peaks"],
        "peak_idx_ext": ce["peaks"],
    }


def score_with_1to1(rec: dict[str, Any], score_ms: float = 5_000.0, t_end_ms: float | None = None) -> dict[str, Any]:
    from experiment.article1_muscle.metrics import static_score

    sc = static_score(rec, score_ms=score_ms, t_end_ms=t_end_ms)
    t = rec["t_ms"]
    t_end = float(t[-1]) if t_end_ms is None else float(t_end_ms)
    m = (t > t_end - score_ms) & (t <= t_end + 1e-9)
    if np.count_nonzero(m) < 8:
        return {**sc, "phase_valid": int(np.isfinite(sc.get("plv", np.nan))), "share_1to1": float("nan")}
    o2o = one_to_one(t[m], rec["F_flex"][m], rec["F_ext"][m])
    keep = {k: v for k, v in o2o.items() if k not in {"flex_cycle_ant_counts", "ext_cycle_ant_counts", "flex_1to1_lags_rad", "peak_idx_flex", "peak_idx_ext"}}
    return {**sc, **keep, "phase_valid": int(np.isfinite(sc.get("plv", np.nan)))}
