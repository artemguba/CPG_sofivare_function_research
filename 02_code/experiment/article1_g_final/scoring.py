"""Static and cycle scores; 0-400 ms raw window; no filtfilt through a switch."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from experiment.article1_g_close.scoring import _norm01, _run_widths_ms, extra_from_rec, overlap_identity
from experiment.article1_g_ext.scoring import numeric_fail_row
from experiment.article1_g_final.classify import atlas_type
from experiment.article1_g_final.common import EARLY_MS, EDGE_CYCLE_MS, PULSE_THR, SCORE_MS
from experiment.article1_map200.scoring import score_map200
from experiment.article1_muscle.metrics import MIN_PEAK_DIST_MS, PROMINENCE, wrap_deg


def _lowpass(y: np.ndarray, fs: float, cutoff: float = 20.0) -> np.ndarray:
    y = np.asarray(y, float)
    if y.size < 64 or fs <= 2 * cutoff:
        return y.copy()
    sos = butter(4, min(cutoff / (fs / 2.0), 0.99), btype="low", output="sos")
    return sosfiltfilt(sos, y)


def hilbert_suitable(sc: dict) -> int:
    duty = np.nanmean([sc.get("duty_flex_pulse", np.nan), sc.get("duty_ext_pulse", np.nan)])
    trough = np.nanmax([sc.get("trough_flex", np.nan), sc.get("trough_ext", np.nan)])
    n = float(sc.get("n_cycles", 0) or 0)
    if n < 5 or not np.isfinite(duty) or duty > 0.55:
        return 0
    if np.isfinite(trough) and trough > 0.35:
        return 0
    return 1


def _slice_pair_freq(rec: dict[str, Any], t0: float, t1: float) -> tuple[float, float]:
    t = np.asarray(rec["t_ms"], float)
    m = (t >= t0) & (t <= t1)
    if np.count_nonzero(m) < 64:
        return float("nan"), float("nan")
    sub = {"t_ms": t[m], "F_flex": np.asarray(rec["F_flex"])[m], "F_ext": np.asarray(rec["F_ext"])[m]}
    sc = score_map200(sub, score_ms=float(t1 - t0))
    ff, fe = sc.get("freq_flex_hz", np.nan), sc.get("freq_ext_hz", np.nan)
    return (float(ff) if np.isfinite(ff) else float("nan"),
            float(fe) if np.isfinite(fe) else float("nan"))


def window_dfreq_hz(rec: dict[str, Any], score_ms: float = SCORE_MS) -> float:
    """Max per-muscle |Δf| between [t_end-5000, t_end-3000] and [t_end-2000, t_end]. Frozen 18:24."""
    t = np.asarray(rec["t_ms"], float)
    if t.size < 64:
        return float("nan")
    t_end = float(t[-1])
    f1, e1 = _slice_pair_freq(rec, t_end - score_ms, t_end - 3000.0)
    f2, e2 = _slice_pair_freq(rec, t_end - 2000.0, t_end)
    diffs = []
    if np.isfinite(f1) and np.isfinite(f2):
        diffs.append(abs(f1 - f2))
    if np.isfinite(e1) and np.isfinite(e2):
        diffs.append(abs(e1 - e2))
    return float(max(diffs)) if diffs else float("nan")


def score_static_rec(rec: dict[str, Any]) -> dict[str, Any]:
    sc = score_map200(rec)
    sc.update(extra_from_rec(rec, score_ms=SCORE_MS))
    sc["window_dfreq_hz"] = window_dfreq_hz(rec, score_ms=SCORE_MS)
    sc["hilbert_suitable"] = hilbert_suitable(sc)
    if not sc["hilbert_suitable"]:
        sc["plv_usable"] = float("nan")
        sc["phase_deg_usable"] = float("nan")
    else:
        sc["plv_usable"] = sc.get("plv", float("nan"))
        sc["phase_deg_usable"] = sc.get("phase_deg", float("nan"))
    freq = sc.get("freq_hz", float("nan"))
    sc["period_ms"] = float(1000.0 / freq) if np.isfinite(freq) and freq else float("nan")
    sc.update(atlas_type(sc))
    return sc


def early_raw(t: np.ndarray, ff: np.ndarray, fe: np.ndarray, t0: float, dur: float = EARLY_MS) -> dict[str, float]:
    m = (t >= t0) & (t <= t0 + dur)
    a, b = np.asarray(ff[m], float), np.asarray(fe[m], float)
    if a.size < 8:
        return {"early_n": int(a.size), "early_C": float("nan"), "early_amp_flex": float("nan"),
                "early_amp_ext": float("nan"), "early_mean_flex": float("nan"), "early_mean_ext": float("nan")}
    u, v = _norm01(a), _norm01(b)
    ident = overlap_identity(u, v)
    return {
        "early_n": int(a.size),
        "early_C": ident["C"],
        "early_amp_flex": float(np.percentile(a, 95) - np.percentile(a, 5)),
        "early_amp_ext": float(np.percentile(b, 95) - np.percentile(b, 5)),
        "early_mean_flex": float(np.mean(a)),
        "early_mean_ext": float(np.mean(b)),
        "early_dF_flex": float(a[-1] - a[0]),
        "early_dF_ext": float(b[-1] - b[0]),
    }


def cycles_on_segment(t, ff, fe, t0, t1, drop_edge: bool = True) -> list[dict[str, float]]:
    m = (t >= t0) & (t <= t1)
    tt, a, b = np.asarray(t[m], float), np.asarray(ff[m], float), np.asarray(fe[m], float)
    if tt.size < 64:
        return []
    dt = float(np.median(np.diff(tt)))
    fs = 1000.0 / dt
    sa, sb = _lowpass(a, fs), _lowpass(b, fs)
    amp_a = float(np.percentile(a, 95) - np.percentile(a, 5))
    amp_b = float(np.percentile(b, 95) - np.percentile(b, 5))
    dist = max(1, int(round(MIN_PEAK_DIST_MS / dt)))
    pk_a, _ = find_peaks(sa, prominence=PROMINENCE * max(amp_a, 1e-12), distance=dist)
    pk_b, _ = find_peaks(sb, prominence=PROMINENCE * max(amp_b, 1e-12), distance=dist)
    u, v = _norm01(sa), _norm01(sb)
    t_ok0 = t0 + EDGE_CYCLE_MS if drop_edge else t0
    t_ok1 = t1 - EDGE_CYCLE_MS if drop_edge else t1
    rows = []
    if pk_a.size < 2:
        return rows
    for i in range(pk_a.size - 1):
        i0, i1 = int(pk_a[i]), int(pk_a[i + 1])
        t_a, t_next = float(tt[i0]), float(tt[i1])
        if t_a < t_ok0 or t_next > t_ok1:
            continue
        per = t_next - t_a
        sl = slice(i0, i1 + 1)
        ident = overlap_identity(u[sl], v[sl])
        inside = pk_b[(pk_b > i0) & (pk_b < i1)]
        lag = float(tt[int(inside[0])] - t_a) if inside.size else float("nan")
        peak_err = abs(wrap_deg((lag / per) * 360.0 - 180.0)) if np.isfinite(lag) and per > 0 else float("nan")
        wf = _run_widths_ms(u[sl], dt, PULSE_THR)
        we = _run_widths_ms(v[sl], dt, PULSE_THR)
        rows.append({
            "cycle_index": len(rows), "t_peak_flex_ms": t_a, "t_from_ref_ms": t_a - t0,
            "period_ms": per, "freq_hz": 1000.0 / per if per else float("nan"),
            "amp_flex": float(np.percentile(a[sl], 95) - np.percentile(a[sl], 5)),
            "amp_ext": float(np.percentile(b[sl], 95) - np.percentile(b[sl], 5)),
            "C": ident["C"], "peak_lag_ms": lag, "peak_err_deg": peak_err,
            "width_flex_ms": wf["width_ms"], "width_ext_ms": we["width_ms"],
            "duty_flex": wf["duty"], "duty_ext": we["duty"],
            "missed_ext": int(inside.size == 0), "extra_ext": int(max(inside.size - 1, 0)),
        })
    return rows
