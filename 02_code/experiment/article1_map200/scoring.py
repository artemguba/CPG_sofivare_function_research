"""Article working label unchanged; extra flags for high-current frequencies."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from experiment.article1_g_ext.scoring import downsample_forces, numeric_fail_row, score_ext
from experiment.article1_muscle.metrics import PROMINENCE


def _peak_freq(t: np.ndarray, y: np.ndarray, dist_ms: float) -> float:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.size < 32 or not np.isfinite(y).all():
        return float("nan")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        return float("nan")
    fs = 1000.0 / dt
    try:
        sos = butter(4, min(20.0 / (fs / 2.0), 0.99), btype="low", output="sos")
        sm = sosfiltfilt(sos, y)
    except ValueError:
        sm = y
    amp = float(np.percentile(y, 95) - np.percentile(y, 5))
    if amp < 1e-12:
        return float("nan")
    pk, _ = find_peaks(sm, prominence=PROMINENCE * amp, distance=max(1, int(round(dist_ms / dt))))
    if pk.size < 2:
        return float("nan")
    return float(1000.0 / np.mean(np.diff(t[pk])))


def score_map200(rec: dict[str, Any], score_ms: float = 5_000.0, t_end_ms: float | None = None) -> dict[str, Any]:
    sc = score_ext(rec, score_ms=score_ms, t_end_ms=t_end_ms)
    t_end = float(rec["t_ms"][-1]) if t_end_ms is None else float(t_end_ms)
    t0 = t_end - score_ms
    m = (rec["t_ms"] >= t0) & (rec["t_ms"] <= t_end)
    f50 = _peak_freq(rec["t_ms"][m], rec["F_flex"][m], 50.0)
    e50 = _peak_freq(rec["t_ms"][m], rec["F_ext"][m], 50.0)
    spec = [sc.get("spectrum_flex_hz", np.nan), sc.get("spectrum_ext_hz", np.nan), f50, e50]
    outside_spec = int(any(np.isfinite(f) and (f < 1.0 or f > 10.0) for f in spec))
    peak100_censor = int(
        any(np.isfinite(f) and f > 10.0 for f in (sc.get("spectrum_flex_hz", np.nan), sc.get("spectrum_ext_hz", np.nan), f50, e50))
        and not any(np.isfinite(f) and f > 10.0 for f in (sc.get("freq_flex_hz", np.nan), sc.get("freq_ext_hz", np.nan)))
    )
    if not sc.get("numeric_ok", 1):
        osc = "numeric_fail"
    elif int(sc.get("active_both", 0)) != 1:
        osc = "no_oscillation"
    elif outside_spec:
        osc = "osc_outside_band"
    elif int(sc.get("phase_valid", 0)) != 1:
        osc = "phase_unreliable"
    else:
        osc = sc.get("pattern_class", "other_fail")
    sc.update({
        "freq_flex_peak50_hz": f50,
        "freq_ext_peak50_hz": e50,
        "osc_outside_band": outside_spec,
        "peak100_censor": peak100_censor,
        "osc_flag": osc,
        "no_oscillation": int(osc == "no_oscillation"),
        "phase_unreliable": int(osc == "phase_unreliable"),
    })
    return sc
