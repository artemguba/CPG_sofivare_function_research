"""Phase synchronization metrics."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, hilbert

from experiment.config import (
    CPG_N_EXT_IDX,
    CPG_N_FLEX_IDX,
    PHASE_TARGET_DEG,
    PHASE_THRESHOLD_DEG,
    PLV_THRESHOLD,
)


def _bandpass(x: np.ndarray, fs: float, band=(1.0, 10.0)) -> np.ndarray:
    nyq = fs / 2.0
    low, high = band[0] / nyq, min(band[1] / nyq, 0.99)
    b, a = butter(3, [low, high], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def _phase_pair(
    v_flex: np.ndarray,
    v_ext: np.ndarray,
    fs: float,
    band=(1.0, 10.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Return valid analytic phases; inactive signals produce NaNs."""
    vf = _bandpass(np.asarray(v_flex, dtype=float), fs, band)
    ve = _bandpass(np.asarray(v_ext, dtype=float), fs, band)
    if np.std(vf) < 1e-10 or np.std(ve) < 1e-10:
        nan_f = np.full(vf.shape, np.nan, dtype=float)
        nan_e = np.full(ve.shape, np.nan, dtype=float)
        return nan_f, nan_e
    return np.angle(hilbert(vf)), np.angle(hilbert(ve))


def plv_hilbert(v_flex: np.ndarray, v_ext: np.ndarray, fs: float, band=(1.0, 10.0)) -> float:
    phi_f, phi_e = _phase_pair(v_flex, v_ext, fs, band)
    valid = np.isfinite(phi_f) & np.isfinite(phi_e)
    if np.count_nonzero(valid) < 10:
        return float("nan")
    return float(np.abs(np.mean(np.exp(1j * (phi_f[valid] - phi_e[valid])))))


def phase_lag_hilbert_deg(
    v_flex: np.ndarray,
    v_ext: np.ndarray,
    fs: float,
    band=(1.0, 10.0),
) -> float:
    """Circular mean phase lag in [-180, 180] degrees."""
    phi_f, phi_e = _phase_pair(v_flex, v_ext, fs, band)
    valid = np.isfinite(phi_f) & np.isfinite(phi_e)
    if np.count_nonzero(valid) < 10:
        return float("nan")
    vector = np.mean(np.exp(1j * (phi_f[valid] - phi_e[valid])))
    return float(np.degrees(np.angle(vector)))


def phase_shift_deg(
    v_flex: np.ndarray,
    v_ext: np.ndarray,
    fs: float,
    period_ms: float,
    band=(1.0, 10.0),
) -> float:
    # DC protocols have no external period. A circular Hilbert lag is valid
    # both for DC and periodic stimulation and preserves the lag direction.
    del period_ms
    return phase_lag_hilbert_deg(v_flex, v_ext, fs, band)


def plv_sliding_std(
    v_flex: np.ndarray,
    v_ext: np.ndarray,
    fs: float,
    period_ms: float,
    window_ms: float = 1000.0,
    band=(1.0, 10.0),
) -> float:
    win = max(int(window_ms * fs / 1000.0), 10)
    n = len(v_flex)
    if n <= win:
        return float("nan")
    plvs = []
    for start in range(0, n - win, win // 2):
        end = start + win
        plvs.append(plv_hilbert(v_flex[start:end], v_ext[start:end], fs, band))
    plvs = [x for x in plvs if np.isfinite(x)]
    return float(np.std(plvs)) if plvs else float("nan")


def anti_phase_flag(plv: float, phi_deg: float) -> int:
    if not np.isfinite(plv) or not np.isfinite(phi_deg):
        return 0
    delta = abs((phi_deg - PHASE_TARGET_DEG + 180.0) % 360.0 - 180.0)
    if plv >= PLV_THRESHOLD and delta <= PHASE_THRESHOLD_DEG:
        return 1
    return 0


def compute_metrics(
    v_flex: np.ndarray,
    v_ext: np.ndarray,
    fs: float,
    period_ms: float,
) -> dict:
    plv = plv_hilbert(v_flex, v_ext, fs)
    phi = phase_shift_deg(v_flex, v_ext, fs, period_ms)
    plv_std = plv_sliding_std(v_flex, v_ext, fs, period_ms)
    return {
        "plv": plv,
        "phase_shift": phi,
        "plv_std": plv_std,
        "anti_phase": anti_phase_flag(plv, phi),
    }
