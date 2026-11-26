"""Sequential classes. Zeros are valid; NaN is missing. Frozen before reprocessing."""
from __future__ import annotations

from typing import Any

import numpy as np

from experiment.article1_muscle.common import AMP_MIN, THRESHOLDS
from experiment.article1_muscle.metrics import wrap_deg

DISAGREE_DEG = 35.0
# Frozen 13.10.2026 18:24 before confirmatory reclassification
AMP_MIN_F = AMP_MIN  # 0.10
N_MIN = 5
N_MIN_BOTH = 2
CV_MAX = THRESHOLDS["cv_max"]  # 0.40
C_MAX = THRESHOLDS["coactivation_max"]  # 0.25
PEAK_ERR_MAX = THRESHOLDS["phase_error_deg"]  # 30
FREQ_DIFF_ABS_HZ = 1.5
FREQ_DIFF_REL = 0.25
SHARE_1TO1_MIN = 0.50
WINDOW_DRIFT_HZ = 1.5

FROZEN = {
    "amp_min": AMP_MIN_F, "n_min": N_MIN, "cv_max": CV_MAX, "c_max": C_MAX,
    "peak_err_max": PEAK_ERR_MAX, "freq_diff_abs_hz": FREQ_DIFF_ABS_HZ,
    "freq_diff_rel": FREQ_DIFF_REL, "share_1to1_min": SHARE_1TO1_MIN,
    "window_drift_hz": WINDOW_DRIFT_HZ, "n_min_both": N_MIN_BOTH,
}


def _num(row: dict[str, Any], *keys: str) -> float:
    """Keep 0.0; only None / '' / absent / non-castable → NaN."""
    for k in keys:
        if k not in row:
            continue
        v = row[k]
        if v is None:
            continue
        if isinstance(v, str) and v.strip() == "":
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return float("nan")


def freq_mismatch(row: dict[str, Any], abs_hz: float = FREQ_DIFF_ABS_HZ, rel: float = FREQ_DIFF_REL) -> bool:
    ff, fe = _num(row, "freq_flex_hz"), _num(row, "freq_ext_hz")
    if not (np.isfinite(ff) and np.isfinite(fe) and ff > 0 and fe > 0):
        d = _num(row, "freq_diff_hz")
        return bool(np.isfinite(d) and d > abs_hz)
    mean = 0.5 * (ff + fe)
    return abs(ff - fe) > max(abs_hz, rel * mean)


def atlas_type(row: dict[str, Any], **thr) -> dict[str, Any]:
    amp_min = float(thr.get("amp_min", AMP_MIN_F))
    n_min = int(thr.get("n_min", N_MIN))
    n_min_both = int(thr.get("n_min_both", N_MIN_BOTH))
    cv_max = float(thr.get("cv_max", CV_MAX))
    c_max = float(thr.get("c_max", C_MAX))
    peak_err_max = float(thr.get("peak_err_max", PEAK_ERR_MAX))
    share_min = float(thr.get("share_1to1_min", SHARE_1TO1_MIN))
    drift_hz = float(thr.get("window_drift_hz", WINDOW_DRIFT_HZ))
    abs_hz = float(thr.get("freq_diff_abs_hz", FREQ_DIFF_ABS_HZ))
    rel = float(thr.get("freq_diff_rel", FREQ_DIFF_REL))

    amp_f = _num(row, "amp_flex")
    amp_e = _num(row, "amp_ext")
    n_cyc = _num(row, "n_cycles")
    if not np.isfinite(n_cyc):
        n_cyc = 0.0
    cv = _num(row, "cv")
    c = _num(row, "C", "coactivation")
    peak_err = _num(row, "phase_error_peaks_deg")
    h_ph = _num(row, "phase_deg")
    p_ph = _num(row, "phase_peaks_deg")
    share = _num(row, "share_1to1", "share_1to1_flexref")
    drift = _num(row, "window_dfreq_hz")
    act_f = np.isfinite(amp_f) and amp_f >= amp_min
    act_e = np.isfinite(amp_e) and amp_e >= amp_min
    circ = abs(wrap_deg(h_ph - p_ph)) if np.isfinite(h_ph) and np.isfinite(p_ph) else float("nan")

    if (not act_f) and (not act_e):
        kind, reason = "inactive", "both_inactive"
    elif act_f != act_e:
        kind, reason = "unilateral", "unilateral"
    elif n_cyc < n_min_both:
        kind, reason = "irregular", "few_cycles"
    elif freq_mismatch(row, abs_hz=abs_hz, rel=rel):
        kind, reason = "irregular", "freq_mismatch"
    elif np.isfinite(drift) and drift > drift_hz:
        kind, reason = "irregular", "window_drift"
    elif n_cyc < n_min or (np.isfinite(cv) and cv > cv_max):
        kind, reason = "irregular", "irregular_rhythm"
    elif np.isfinite(share) and share < share_min:
        kind, reason = "irregular", "peaks_unpaired"
    elif not np.isfinite(c) or c > c_max:
        kind, reason = "high_overlap", "high_coactivation"
    elif not np.isfinite(peak_err):
        kind, reason = "irregular", "peaks_unreliable"
    elif peak_err <= peak_err_max:
        kind, reason = "antiphase_peaks", "ok"
    else:
        kind, reason = "shifted_peaks", "peak_phase_off"
    return {
        "atlas_type": kind, "atlas_reason": reason,
        "hilbert_peak_circ_diff_deg": circ,
        "hilbert_peak_disagree": int(np.isfinite(circ) and circ > DISAGREE_DEG),
        "phase_hilbert_defined": int(np.isfinite(h_ph)),
        "phase_peaks_defined": int(np.isfinite(peak_err)),
        "class_inactive_both": int(kind == "inactive"),
        "class_unilateral": int(kind == "unilateral"),
        "C_is_zero": int(np.isfinite(c) and c == 0.0),
        "peak_err_is_zero": int(np.isfinite(peak_err) and peak_err == 0.0),
    }


def reclassify_frame(df, **thr):
    rows = [atlas_type(r, **thr) for r in df.to_dict(orient="records")]
    out = df.copy()
    if not rows:
        return out
    for k in rows[0]:
        out[k] = [r[k] for r in rows]
    return out
