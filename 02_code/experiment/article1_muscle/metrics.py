"""Muscle-only metrics on F_flex, F_ext. Hilbert phase is computed once per filter segment."""
from __future__ import annotations

from math import gcd
from typing import Any

import numpy as np
from scipy.signal import butter, find_peaks, hilbert, resample_poly, sosfiltfilt

from experiment.article1_muscle.common import (
    AMP_MIN,
    BAND_HZ,
    EDGE_MS,
    FS_PHASE_HZ,
    THRESHOLDS,
    WIN_MS,
    WIN_STEP_MS,
)

PROMINENCE = 0.15
MIN_PEAK_DIST_MS = 100.0
DUTY_FRACTION = 0.25
DISAGREE_DEG = 35.0

METRIC_KEYS = (
    "amp_flex", "amp_ext", "active_flex", "active_ext", "active_both",
    "n_peaks_flex", "n_peaks_ext", "n_cycles", "freq_flex_hz", "freq_ext_hz", "freq_hz", "freq_diff_hz",
    "cv", "plv", "phase_deg", "phase_error_deg", "phase_peaks_deg", "phase_error_peaks_deg",
    "duty", "coactivation", "invalid_reason", "hilbert_peak_angle_disagree",
)


def _resample(x: np.ndarray, fs: float, fs_target: float = FS_PHASE_HZ) -> tuple[np.ndarray, float]:
    x = np.asarray(x, dtype=float)
    if x.size < 16 or fs <= fs_target * 1.001:
        return x, float(fs)
    up, down = 1, int(round(fs / fs_target))
    g = gcd(up, down)
    return resample_poly(x, up // g, down // g), float(fs) * up / down


def _bandpass(x: np.ndarray, fs: float, band: tuple[float, float] = BAND_HZ) -> np.ndarray | None:
    if x.size < 64:
        return None
    nyq = fs / 2.0
    lo, hi = band[0] / nyq, min(band[1], 0.45 * fs) / nyq
    if not (0 < lo < hi < 1):
        return None
    sos = butter(3, [lo, hi], btype="band", output="sos")
    try:
        return sosfiltfilt(sos, x - np.mean(x))
    except ValueError:
        return None


def _lowpass(x: np.ndarray, fs: float, cutoff: float = 20.0) -> np.ndarray:
    if x.size < 64:
        return np.asarray(x, dtype=float).copy()
    sos = butter(4, min(cutoff / (fs / 2.0), 0.99), btype="low", output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=float))


def wrap_deg(x: float) -> float:
    return float((x + 180.0) % 360.0 - 180.0)


def error_from_180(phase_deg: float) -> float:
    return float(abs(wrap_deg(phase_deg - 180.0))) if np.isfinite(phase_deg) else float("nan")


class Segment:
    """Pre-computed phase/smooth signals for one constant-protocol filter segment."""

    def __init__(self, t_ms: np.ndarray, f_flex: np.ndarray, f_ext: np.ndarray, band: tuple[float, float] = BAND_HZ):
        self.t = np.asarray(t_ms, dtype=float)
        self.ff = np.asarray(f_flex, dtype=float)
        self.fe = np.asarray(f_ext, dtype=float)
        self.dt = float(np.median(np.diff(self.t))) if self.t.size > 1 else 1.0
        self.fs = 1000.0 / self.dt
        self.sf = _lowpass(self.ff, self.fs)
        self.se = _lowpass(self.fe, self.fs)
        rf, fs2 = _resample(self.ff, self.fs)
        re, _ = _resample(self.fe, self.fs)
        self.fs_phase = fs2
        self.t_phase = self.t[0] + np.arange(rf.size) * (1000.0 / fs2)
        bf, be = _bandpass(rf, fs2, band), _bandpass(re, fs2, band)
        self.filter_ok = bf is not None and be is not None
        if self.filter_ok:
            self.phi_f = np.angle(hilbert(bf))
            self.phi_e = np.angle(hilbert(be))
        else:
            self.phi_f = self.phi_e = np.full(rf.size, np.nan)
        n_edge = int(round(EDGE_MS * fs2 / 1000.0))
        self.phase_valid = np.zeros(rf.size, dtype=bool)
        if rf.size > 2 * n_edge + 10:
            self.phase_valid[n_edge : rf.size - n_edge] = True
        self.t_valid0 = self.t[0] + EDGE_MS
        self.t_valid1 = self.t[-1] - EDGE_MS

    def window(self, t0: float, t1: float, n_cycles_min: int) -> dict[str, Any]:
        m = (self.t >= t0) & (self.t < t1)
        mp = (self.t_phase >= t0) & (self.t_phase < t1) & self.phase_valid
        return _metrics(self.t[m], self.ff[m], self.fe[m], self.sf[m], self.se[m], self.phi_f[mp], self.phi_e[mp], self.filter_ok, n_cycles_min)


def _channel(t: np.ndarray, raw: np.ndarray, smooth: np.ndarray) -> dict[str, Any]:
    if raw.size < 10:
        return {"amp": 0.0, "peaks": np.array([], dtype=int), "freq": float("nan"), "cv": float("nan")}
    q05, q95 = np.percentile(raw, [5.0, 95.0])
    amp = float(q95 - q05)
    if amp < 1e-12:
        return {"amp": amp, "peaks": np.array([], dtype=int), "freq": float("nan"), "cv": float("nan")}
    dt = float(np.median(np.diff(t)))
    pk, _ = find_peaks(smooth, prominence=PROMINENCE * amp, distance=max(1, int(round(MIN_PEAK_DIST_MS / dt))))
    if pk.size >= 2:
        isi = np.diff(t[pk])
        freq = 1000.0 / float(np.mean(isi))
        cv = float(np.std(isi) / np.mean(isi))
    else:
        freq, cv = float("nan"), float("nan")
    return {"amp": amp, "peaks": pk, "freq": freq, "cv": cv}


def _coactivation(sf: np.ndarray, se: np.ndarray) -> float:
    def norm(x):
        lo, hi = np.percentile(x, [5.0, 95.0])
        return np.zeros_like(x) if hi - lo < 1e-12 else np.clip((x - lo) / (hi - lo), 0.0, 1.0)

    nf, ne = norm(sf), norm(se)
    den = float(np.mean(np.maximum(nf, ne)))
    return float(np.mean(np.minimum(nf, ne)) / den) if den > 1e-12 else float("nan")


def _duty(raw: np.ndarray, smooth: np.ndarray) -> float:
    q05, q95 = np.percentile(raw, [5.0, 95.0])
    amp = q95 - q05
    return float(np.mean(smooth >= q05 + DUTY_FRACTION * amp)) if amp > 1e-12 else float("nan")


def _peak_phase(t: np.ndarray, pf: np.ndarray, pe: np.ndarray) -> float:
    if pf.size < 2 or pe.size < 1:
        return float("nan")
    tf, te = t[pf], t[pe]
    lags = []
    for k in range(tf.size - 1):
        per = tf[k + 1] - tf[k]
        c = te[(te >= tf[k]) & (te < tf[k + 1])]
        if c.size:
            lags.append(2 * np.pi * (c[0] - tf[k]) / per)
    if not lags:
        return float("nan")
    return float(np.degrees(np.angle(np.mean(np.exp(1j * np.asarray(lags))))))


def _metrics(t, ff, fe, sf, se, phi_f, phi_e, filter_ok, n_cycles_min) -> dict[str, Any]:
    out: dict[str, Any] = {k: float("nan") for k in METRIC_KEYS}
    out.update({"invalid_reason": "", "n_cycles": 0.0, "active_both": 0, "active_flex": 0, "active_ext": 0, "hilbert_peak_angle_disagree": 0})
    if t.size < 64:
        out["invalid_reason"] = "too_short"
        return out
    cf, ce = _channel(t, ff, sf), _channel(t, fe, se)
    act_f = int(cf["amp"] >= AMP_MIN and cf["peaks"].size >= 2)
    act_e = int(ce["amp"] >= AMP_MIN and ce["peaks"].size >= 2)
    n_cyc = int(max(0, min(cf["peaks"].size, ce["peaks"].size) - 1))
    out.update(
        {
            "amp_flex": cf["amp"], "amp_ext": ce["amp"], "active_flex": act_f, "active_ext": act_e,
            "active_both": int(act_f and act_e), "n_peaks_flex": float(cf["peaks"].size), "n_peaks_ext": float(ce["peaks"].size),
            "n_cycles": float(n_cyc), "freq_flex_hz": cf["freq"], "freq_ext_hz": ce["freq"],
        }
    )
    reasons = []
    if not act_f and not act_e:
        reasons.append("inactive_both")
    elif not act_f:
        reasons.append("inactive_flex")
    elif not act_e:
        reasons.append("inactive_ext")
    if reasons:
        out["invalid_reason"] = reasons[0]
        return out
    out["freq_hz"] = float(np.nanmean([cf["freq"], ce["freq"]]))
    out["freq_diff_hz"] = float(abs(cf["freq"] - ce["freq"]))
    out["cv"] = float(np.nanmean([cf["cv"], ce["cv"]]))
    out["duty"] = float(np.nanmean([_duty(ff, sf), _duty(fe, se)]))
    out["coactivation"] = _coactivation(sf, se)
    pp = _peak_phase(t, cf["peaks"], ce["peaks"])
    out["phase_peaks_deg"] = pp
    out["phase_error_peaks_deg"] = error_from_180(pp)
    if not filter_ok:
        out["invalid_reason"] = "filter_fail"
    elif phi_f.size < 25:
        out["invalid_reason"] = "too_short"
    else:
        z = np.mean(np.exp(1j * (phi_f - phi_e)))
        out["plv"] = float(np.abs(z))
        out["phase_deg"] = float(np.degrees(np.angle(z)))
        out["phase_error_deg"] = error_from_180(out["phase_deg"])
        if np.isfinite(pp):
            out["hilbert_peak_angle_disagree"] = int(abs(wrap_deg(out["phase_deg"] - pp)) > DISAGREE_DEG)
    if n_cyc < n_cycles_min:
        out["invalid_reason"] = (out["invalid_reason"] + ",few_cycles").strip(",")
        for k in ("plv", "phase_deg", "phase_error_deg", "phase_peaks_deg", "phase_error_peaks_deg"):
            out[k] = float("nan")
        out["hilbert_peak_angle_disagree"] = 0
    return out


def classify(m: dict[str, Any], n_cycles_min: int, thr: dict | None = None, phase_key: str = "phase_error_deg") -> dict[str, Any]:
    t = dict(THRESHOLDS)
    if thr:
        t.update(thr)
    amp_min = float(t.get("amp_min", AMP_MIN))
    reasons = []
    active = m.get("active_both", 0) == 1 and m.get("amp_flex", 0) >= amp_min and m.get("amp_ext", 0) >= amp_min
    if not active:
        reasons.append("inactive")
    if not (m.get("n_cycles", 0) >= n_cycles_min):
        reasons.append("few_cycles")
    plv = m.get("plv", np.nan)
    if not (np.isfinite(plv) and plv >= t["plv"]):
        reasons.append("plv")
    err = m.get(phase_key, np.nan)
    if not (np.isfinite(err) and err <= t["phase_error_deg"]):
        reasons.append("phase")
    co = m.get("coactivation", np.nan)
    if not (np.isfinite(co) and co <= t["coactivation_max"]):
        reasons.append("coactivation")
    cv = m.get("cv", np.nan)
    if np.isfinite(cv) and cv > t["cv_max"]:
        reasons.append("cv")
    return {"muscle_working": int(not reasons), "fail_reasons": ",".join(reasons)}


def static_score(rec: dict[str, Any], score_ms: float = 5_000.0, band: tuple[float, float] = BAND_HZ, t_end_ms: float | None = None) -> dict[str, Any]:
    """Score the ``score_ms`` before ``t_end_ms`` (default: end of record) as one filter segment."""
    t = rec["t_ms"]
    t_end = float(t[-1]) if t_end_ms is None else float(t_end_ms)
    m = (t > t_end - score_ms) & (t <= t_end + 1e-9)
    seg = Segment(t[m], rec["F_flex"][m], rec["F_ext"][m], band)
    w = seg.window(seg.t[0], t_end + 1e-6, THRESHOLDS["n_cycles_static"])
    lab = classify(w, THRESHOLDS["n_cycles_static"])
    lab_pk = classify(w, THRESHOLDS["n_cycles_static"], phase_key="phase_error_peaks_deg")
    return {**w, **lab, "muscle_working_peaks": lab_pk["muscle_working"]}


def segment_windows(rec: dict[str, Any], t0: float, t1: float, win_ms: float = WIN_MS, step_ms: float = WIN_STEP_MS, band: tuple[float, float] = BAND_HZ, thr: dict | None = None) -> list[dict[str, Any]]:
    """Sliding windows inside one filter segment [t0, t1); windows begin at t0 + EDGE_MS and end by t1 - EDGE_MS."""
    t = rec["t_ms"]
    m = (t >= t0) & (t < t1)
    if np.count_nonzero(m) < 64:
        return []
    seg = Segment(t[m], rec["F_flex"][m], rec["F_ext"][m], band)
    rows = []
    left = t0 + EDGE_MS
    while left + win_ms <= t1 - EDGE_MS + 1e-6:
        w = seg.window(left, left + win_ms, THRESHOLDS["n_cycles_window"])
        lab = classify(w, THRESHOLDS["n_cycles_window"], thr)
        rows.append({**w, **lab, "t_start_ms": left, "t_end_ms": left + win_ms})
        left += step_ms
    return rows
