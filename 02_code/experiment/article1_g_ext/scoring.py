"""Muscle scoring for the extended current map. Working label unchanged."""
from __future__ import annotations

from typing import Any

import numpy as np

from experiment.article1_g.phase import score_with_1to1
from experiment.article1_g_ext.common import REC_SAVE_MS, SCORE_MS
from experiment.article1_muscle.metrics import static_score

METRIC_KEEP = (
    "amp_flex", "amp_ext", "active_both", "n_cycles", "freq_hz", "freq_flex_hz", "freq_ext_hz", "freq_diff_hz",
    "cv", "plv", "phase_deg", "phase_error_deg", "phase_peaks_deg", "phase_error_peaks_deg", "duty", "coactivation",
    "invalid_reason", "hilbert_peak_angle_disagree", "muscle_working", "fail_reasons", "muscle_working_peaks",
    "phase_valid", "share_1to1", "share_1to1_flexref", "share_1to1_extref", "n_flex_missed_ant", "n_flex_extra_ant",
    "n_ext_missed_ant", "n_ext_extra_ant", "phase_error_1to1_flexref_deg",
)


def downsample_forces(rec: dict, rec_ms: float = REC_SAVE_MS) -> dict[str, np.ndarray]:
    t = np.asarray(rec["t_ms"], dtype=float)
    if t.size < 2:
        return {"t_ms": t, "F_flex": rec["F_flex"], "F_ext": rec["F_ext"]}
    dt = float(np.median(np.diff(t)))
    step = max(1, int(round(rec_ms / dt)))
    return {"t_ms": t[step - 1 :: step], "F_flex": rec["F_flex"][step - 1 :: step], "F_ext": rec["F_ext"][step - 1 :: step]}


def spectrum_peak_hz(t: np.ndarray, y: np.ndarray, t0: float, t1: float) -> float:
    m = (t >= t0) & (t <= t1)
    tt, yy = t[m], np.asarray(y[m], dtype=float)
    if tt.size < 32 or not np.isfinite(yy).all():
        return float("nan")
    yy = yy - np.mean(yy)
    dt = float(np.median(np.diff(tt)))
    if dt <= 0:
        return float("nan")
    spec = np.abs(np.fft.rfft(yy))
    freq = np.fft.rfftfreq(yy.size, d=dt / 1000.0)
    band = (freq >= 0.2) & (freq <= 30.0)
    if not np.any(band):
        return float("nan")
    k = int(np.argmax(spec[band]))
    return float(freq[band][k])


def pattern_class(sc: dict[str, Any]) -> str:
    if not sc.get("numeric_ok", 1):
        return "numeric_fail"
    if int(sc.get("active_both", 0)) != 1:
        return "no_activity"
    n_cyc = float(sc.get("n_cycles", 0) or 0)
    cv = sc.get("cv", float("nan"))
    if n_cyc < 5 or (np.isfinite(cv) and cv > 0.40):
        return "irregular"
    plv = sc.get("plv", float("nan"))
    err = sc.get("phase_error_deg", float("nan"))
    if np.isfinite(plv) and plv >= 0.70 and np.isfinite(err) and err > 30.0:
        return "high_plv_wrong_phase"
    if int(sc.get("muscle_working", 0)) == 1:
        return "stable_alternation"
    return "other_fail"


def score_ext(rec: dict[str, Any], score_ms: float = SCORE_MS, t_end_ms: float | None = None) -> dict[str, Any]:
    sc = score_with_1to1(rec, score_ms=score_ms, t_end_ms=t_end_ms)
    t_end = float(rec["t_ms"][-1]) if t_end_ms is None else float(t_end_ms)
    t0 = t_end - score_ms
    ff = spectrum_peak_hz(rec["t_ms"], rec["F_flex"], t0, t_end)
    fe = spectrum_peak_hz(rec["t_ms"], rec["F_ext"], t0, t_end)
    freqs = [sc.get("freq_flex_hz", np.nan), sc.get("freq_ext_hz", np.nan)]
    outside = int(any(np.isfinite(f) and (f < 1.0 or f > 10.0) for f in freqs))
    sc3 = static_score(rec, score_ms=3_000.0, t_end_ms=t_end)
    sc8 = static_score(rec, score_ms=8_000.0, t_end_ms=t_end)
    out = {k: sc.get(k) for k in METRIC_KEEP}
    out.update({
        "numeric_ok": 1,
        "phase_valid": int(np.isfinite(sc.get("plv", np.nan))),
        "freq_outside_band": outside,
        "spectrum_flex_hz": ff,
        "spectrum_ext_hz": fe,
        "mw_win3s": int(sc3["muscle_working"]),
        "mw_win8s": int(sc8["muscle_working"]),
        "pattern_class": pattern_class({**sc, "numeric_ok": 1}),
    })
    return out


def numeric_fail_row() -> dict[str, Any]:
    out = {k: np.nan for k in METRIC_KEEP}
    out.update({
        "numeric_ok": 0, "phase_valid": 0, "freq_outside_band": 0,
        "spectrum_flex_hz": np.nan, "spectrum_ext_hz": np.nan,
        "mw_win3s": 0, "mw_win8s": 0, "muscle_working": 0, "active_both": 0,
        "pattern_class": "numeric_fail", "fail_reasons": "numeric_fail", "invalid_reason": "numeric_fail",
    })
    return out
