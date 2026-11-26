"""Canonical PLV, phase and burst metrics for CPG voltages and muscle force."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

from experiment.article1_direct.common import N_CYCLES_MIN

BAND_PRIMARY = (1.0, 10.0)
BAND_EXTRA = (2.0, 8.0)
HILBERT_EDGE_MS = 400.0
INACTIVE_STD = 1e-10


def ensure_uniform(t_ms: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    t_ms = np.asarray(t_ms, dtype=float)
    arrays = tuple(np.asarray(a, dtype=float) for a in arrays)
    if t_ms.size < 8:
        return (t_ms,) + arrays
    dt = np.diff(t_ms)
    if np.allclose(dt, dt[0], rtol=1e-4, atol=1e-6):
        return (t_ms,) + arrays
    dt_med = float(np.median(dt[dt > 0]))
    t_new = np.arange(t_ms[0], t_ms[-1] + 0.5 * dt_med, dt_med)
    out = [t_new]
    for arr in arrays:
        out.append(np.interp(t_new, t_ms, arr))
    return tuple(out)


def _resample(x: np.ndarray, fs: float, fs_target: float) -> tuple[np.ndarray, float]:
    x = np.asarray(x, dtype=float)
    if fs <= fs_target * 1.05 or x.size < 8:
        return x, fs
    duration = (x.size - 1) / fs
    n = max(16, int(round(duration * fs_target)) + 1)
    t_old = np.arange(x.size) / fs
    t_new = np.linspace(0.0, duration, n)
    return np.interp(t_new, t_old, x), fs_target


def _bandpass(x: np.ndarray, fs: float, band: tuple[float, float]) -> np.ndarray | None:
    x = np.asarray(x, dtype=float)
    if x.size < 32 or fs <= 0:
        return None
    nyq = fs / 2.0
    lo_hz = max(float(band[0]), 0.2)
    hi_hz = min(float(band[1]), 0.45 * fs)
    if hi_hz <= lo_hz * 1.2:
        return None
    low, high = lo_hz / nyq, hi_hz / nyq
    if not (1e-4 < low < high < 0.99):
        return None
    try:
        sos = butter(3, [low, high], btype="band", output="sos")
        return sosfiltfilt(sos, x - np.mean(x))
    except (ValueError, np.linalg.LinAlgError):
        return None


def _lowpass(x: np.ndarray, fs: float, cutoff: float = 20.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size < 30:
        return x.copy()
    nyq = fs / 2.0
    wn = min(cutoff / nyq, 0.99)
    if wn <= 0:
        return x.copy()
    sos = butter(4, wn, btype="low", output="sos")
    return sosfiltfilt(sos, x)


def wrapped_phase_error_rad(mean_phase_rad: float, target: float = np.pi) -> float:
    return float(np.abs(np.angle(np.exp(1j * (mean_phase_rad - target)))))


def plv_pair(
    x_flex: np.ndarray,
    x_ext: np.ndarray,
    fs: float,
    band: tuple[float, float] = BAND_PRIMARY,
    edge_ms: float = HILBERT_EDGE_MS,
) -> dict[str, float]:
    nan = {
        "plv": float("nan"),
        "mean_phase_rad": float("nan"),
        "mean_phase_deg": float("nan"),
        "phase_error_180_rad": float("nan"),
        "phase_error_180_deg": float("nan"),
        "valid": 0,
        "n_samples_used": 0,
    }
    fs0 = float(fs)
    x_flex, fs = _resample(np.asarray(x_flex, dtype=float), fs0, 250.0)
    x_ext, _ = _resample(np.asarray(x_ext, dtype=float), fs0, 250.0)
    vf = _bandpass(x_flex, fs, band)
    ve = _bandpass(x_ext, fs, band)
    if vf is None or ve is None:
        return nan
    if float(np.std(vf)) < INACTIVE_STD or float(np.std(ve)) < INACTIVE_STD:
        return nan
    phi_f = np.angle(hilbert(vf))
    phi_e = np.angle(hilbert(ve))
    n_edge = int(round(edge_ms * fs / 1000.0))
    if phi_f.size <= 2 * n_edge + 10:
        return nan
    if n_edge > 0:
        phi_f = phi_f[n_edge:-n_edge]
        phi_e = phi_e[n_edge:-n_edge]
    valid = np.isfinite(phi_f) & np.isfinite(phi_e)
    if np.count_nonzero(valid) < 10:
        return nan
    z = np.mean(np.exp(1j * (phi_f[valid] - phi_e[valid])))
    mean_phase = float(np.angle(z))
    err = wrapped_phase_error_rad(mean_phase, np.pi)
    return {
        "plv": float(np.abs(z)),
        "mean_phase_rad": mean_phase,
        "mean_phase_deg": float(np.degrees(mean_phase)),
        "phase_error_180_rad": err,
        "phase_error_180_deg": float(np.degrees(err)),
        "valid": 1,
        "n_samples_used": int(np.count_nonzero(valid)),
    }


def detect_peaks(
    t_ms: np.ndarray,
    sig: np.ndarray,
    *,
    prominence_fraction: float,
    min_peak_distance_ms: float,
) -> np.ndarray:
    t_ms = np.asarray(t_ms, dtype=float)
    sig = np.asarray(sig, dtype=float)
    if sig.size < 20:
        return np.array([], dtype=int)
    dt_ms = float(np.median(np.diff(t_ms))) if t_ms.size > 1 else 1.0
    q05, q95 = np.percentile(sig, [5.0, 95.0])
    amp = float(q95 - q05)
    if amp < 1e-12:
        return np.array([], dtype=int)
    dist = max(1, int(round(min_peak_distance_ms / max(dt_ms, 1e-9))))
    peaks, _ = find_peaks(sig, prominence=prominence_fraction * amp, distance=dist)
    return peaks


def peak_phase(
    t_ms: np.ndarray,
    flex: np.ndarray,
    ext: np.ndarray,
    *,
    prominence_fraction: float = 0.15,
    min_peak_distance_ms: float = 100.0,
) -> dict[str, float]:
    pf = detect_peaks(t_ms, flex, prominence_fraction=prominence_fraction, min_peak_distance_ms=min_peak_distance_ms)
    pe = detect_peaks(t_ms, ext, prominence_fraction=prominence_fraction, min_peak_distance_ms=min_peak_distance_ms)
    nan = {
        "phase_peaks_deg": float("nan"),
        "phase_error_peaks_180_deg": float("nan"),
        "n_cycle_lags": 0,
        "period_ms": float("nan"),
    }
    if len(pf) < 2 or len(pe) < 2:
        return nan
    t_f = t_ms[pf]
    t_e = t_ms[pe]
    period = float(np.median(np.diff(t_f)))
    if period <= 0:
        return nan
    lags = []
    for tf in t_f:
        te = t_e[np.argmin(np.abs(t_e - tf))]
        lag = (te - tf + period / 2.0) % period - period / 2.0
        lags.append(lag / period)
    if not lags:
        return nan
    z = np.mean(np.exp(2j * np.pi * np.asarray(lags)))
    phase_deg = float(np.degrees(np.angle(z)))
    err = float(np.degrees(wrapped_phase_error_rad(np.angle(z), np.pi)))
    return {
        "phase_peaks_deg": phase_deg,
        "phase_error_peaks_180_deg": err,
        "n_cycle_lags": int(len(lags)),
        "period_ms": period,
        "cycle_lags": np.asarray(lags, dtype=float),
    }


def burst_channel(
    t_ms: np.ndarray,
    sig: np.ndarray,
    *,
    prominence_fraction: float,
    min_peak_distance_ms: float,
    duty_fraction: float,
) -> dict[str, float]:
    dt_ms = float(np.median(np.diff(t_ms))) if t_ms.size > 1 else 1.0
    fs = 1000.0 / dt_ms
    smooth = _lowpass(sig, fs)
    q05, q95 = np.percentile(smooth, [5.0, 95.0])
    amp = float(q95 - q05)
    peaks = detect_peaks(
        t_ms,
        smooth,
        prominence_fraction=prominence_fraction,
        min_peak_distance_ms=min_peak_distance_ms,
    )
    n_bursts = int(len(peaks))
    if n_bursts >= 2:
        isi = np.diff(t_ms[peaks]) / 1000.0
        isi = isi[isi > 0]
        freq = float(1.0 / np.mean(isi)) if isi.size else 0.0
        cv = float(np.std(isi) / np.mean(isi)) if isi.size >= 2 else float("nan")
        n_cycles = int(max(0, n_bursts - 1))
    else:
        freq = 0.0
        cv = float("nan")
        n_cycles = 0
    thr = float(q05 + duty_fraction * amp)
    duty = float(np.mean(smooth >= thr)) if amp > 0 else 0.0
    return {
        "n_bursts": float(n_bursts),
        "n_cycles": float(n_cycles),
        "amp": amp,
        "freq_hz": freq,
        "cv_isi": cv,
        "duty": duty,
        "active": int(amp > 1e-8 and n_bursts >= 1),
        "peaks": peaks,
        "smooth": smooth,
    }


def coactivation_alternation(flex: np.ndarray, ext: np.ndarray) -> dict[str, float]:
    def _norm(sig: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(sig, [5.0, 95.0])
        if hi - lo < 1e-12:
            return np.zeros_like(sig)
        return np.clip((sig - lo) / (hi - lo), 0.0, 1.0)

    nf, ne = _norm(flex), _norm(ext)
    denom = float(np.mean(np.maximum(nf, ne)))
    coact = float(np.mean(np.minimum(nf, ne)) / denom) if denom > 1e-12 else float("nan")
    alt = float(1.0 - coact) if np.isfinite(coact) else float("nan")
    return {"coactivation_index": coact, "alternation_index": alt}


def pair_metrics(
    t_ms: np.ndarray,
    x_flex: np.ndarray,
    x_ext: np.ndarray,
    *,
    kind: str,
    prominence_fraction: float | None = None,
    min_peak_distance_ms: float = 100.0,
    duty_fraction: float = 0.25,
) -> dict[str, Any]:
    t_ms, x_flex, x_ext = ensure_uniform(t_ms, x_flex, x_ext)
    prefix = "cpg" if kind == "cpg" else "muscle"
    if prominence_fraction is None:
        prominence_fraction = 0.20 if kind == "cpg" else 0.15
    empty = {
        f"{prefix}_plv": float("nan"),
        f"{prefix}_phase_deg": float("nan"),
        f"{prefix}_phase_error_180": float("nan"),
        f"{prefix}_phase_peaks_deg": float("nan"),
        f"{prefix}_phase_error_peaks_180": float("nan"),
        f"{prefix}_n_bursts_flex": 0.0,
        f"{prefix}_n_bursts_ext": 0.0,
        f"{prefix}_n_cycles": 0.0,
        f"{prefix}_freq_hz": 0.0,
        f"{prefix}_cv_isi": float("nan"),
        f"{prefix}_duty": 0.0,
        f"{prefix}_amp_flex": 0.0,
        f"{prefix}_amp_ext": 0.0,
        f"{prefix}_active_both": 0,
        f"{prefix}_alternation": float("nan"),
        f"{prefix}_coactivation": float("nan"),
        f"{prefix}_plv_band_1_10": float("nan"),
        f"{prefix}_plv_band_extra": float("nan"),
        f"{prefix}_plv_band_f0": float("nan"),
        f"{prefix}_hilbert_peak_disagree_180": 0,
        f"{prefix}_enough_cycles": 0,
        f"{prefix}_valid_plv": 0,
    }
    if t_ms.size < 32:
        return empty
    dt_ms = float(np.median(np.diff(t_ms)))
    fs = 1000.0 / dt_ms
    flex_ch = burst_channel(
        t_ms,
        x_flex,
        prominence_fraction=prominence_fraction,
        min_peak_distance_ms=min_peak_distance_ms,
        duty_fraction=duty_fraction,
    )
    ext_ch = burst_channel(
        t_ms,
        x_ext,
        prominence_fraction=prominence_fraction,
        min_peak_distance_ms=min_peak_distance_ms,
        duty_fraction=duty_fraction,
    )
    n_cycles = int(min(flex_ch["n_cycles"], ext_ch["n_cycles"]))
    freq = float(np.nanmean([flex_ch["freq_hz"], ext_ch["freq_hz"]]))
    cv_vals = np.asarray([flex_ch["cv_isi"], ext_ch["cv_isi"]], dtype=float)
    cv = float(np.nanmean(cv_vals)) if np.any(np.isfinite(cv_vals)) else float("nan")
    duty = float(np.nanmean([flex_ch["duty"], ext_ch["duty"]]))
    plv = plv_pair(x_flex, x_ext, fs, BAND_PRIMARY)
    plv_extra = plv_pair(x_flex, x_ext, fs, BAND_EXTRA)
    if freq >= 0.4:
        half = 1.5
        f0_band = (max(0.3, freq - half), freq + half)
        plv_f0 = plv_pair(x_flex, x_ext, fs, f0_band)
    else:
        plv_f0 = {"plv": float("nan")}
    peaks = peak_phase(
        t_ms,
        flex_ch["smooth"],
        ext_ch["smooth"],
        prominence_fraction=prominence_fraction,
        min_peak_distance_ms=min_peak_distance_ms,
    )
    ca = coactivation_alternation(flex_ch["smooth"], ext_ch["smooth"])
    hilbert_deg = plv["mean_phase_deg"]
    peak_deg = peaks["phase_peaks_deg"]
    disagree = 0
    if np.isfinite(hilbert_deg) and np.isfinite(peak_deg):
        delta = abs((hilbert_deg - peak_deg + 180.0) % 360.0 - 180.0)
        if abs(delta - 180.0) <= 35.0 or (150.0 <= delta <= 210.0):
            disagree = 1
    amp_thr = 2.0 if kind == "cpg" else 1e-5
    active_both = int(
        flex_ch["amp"] > amp_thr
        and ext_ch["amp"] > amp_thr
        and flex_ch["n_bursts"] >= 1
        and ext_ch["n_bursts"] >= 1
    )
    out = {
        f"{prefix}_plv": plv["plv"],
        f"{prefix}_phase_deg": plv["mean_phase_deg"],
        f"{prefix}_phase_error_180": plv["phase_error_180_deg"],
        f"{prefix}_phase_peaks_deg": peaks["phase_peaks_deg"],
        f"{prefix}_phase_error_peaks_180": peaks["phase_error_peaks_180_deg"],
        f"{prefix}_n_bursts_flex": flex_ch["n_bursts"],
        f"{prefix}_n_bursts_ext": ext_ch["n_bursts"],
        f"{prefix}_n_cycles": float(n_cycles),
        f"{prefix}_freq_hz": freq,
        f"{prefix}_cv_isi": cv,
        f"{prefix}_duty": duty,
        f"{prefix}_amp_flex": flex_ch["amp"],
        f"{prefix}_amp_ext": ext_ch["amp"],
        f"{prefix}_active_both": active_both,
        f"{prefix}_alternation": ca["alternation_index"],
        f"{prefix}_coactivation": ca["coactivation_index"],
        f"{prefix}_plv_band_1_10": plv["plv"],
        f"{prefix}_plv_band_extra": plv_extra["plv"],
        f"{prefix}_plv_band_f0": plv_f0["plv"],
        f"{prefix}_hilbert_peak_disagree_180": disagree,
        f"{prefix}_enough_cycles": int(n_cycles >= N_CYCLES_MIN),
        f"{prefix}_valid_plv": int(plv["valid"]),
        f"{prefix}_n_samples_plv": plv["n_samples_used"],
        f"{prefix}_period_ms": peaks["period_ms"],
    }
    return out


def analyze_window(
    t_ms: np.ndarray,
    v_flex: np.ndarray,
    v_ext: np.ndarray,
    f_flex: np.ndarray,
    f_ext: np.ndarray,
) -> dict[str, Any]:
    cpg = pair_metrics(t_ms, v_flex, v_ext, kind="cpg")
    mus = pair_metrics(t_ms, f_flex, f_ext, kind="muscle")
    return {**cpg, **mus}
