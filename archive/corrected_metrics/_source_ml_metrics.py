"""ML mode metrics (HistGB on muscle PLV features)."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = PROJECT_ROOT / "portable_mode_pipeline_bundle"
sys.path.insert(0, str(BUNDLE_ROOT))

from _muscle_plv_worker import compute_plv_for_muscle_csv
from gb_compare_muscle_features import build_feature_matrix
from infer_histgb_softgate_from_muscle_csv import load_softgate, vector_plv_composite_soft_opt

HISTGB_PATH = PROJECT_ROOT / "output" / "models" / "histgb_dc_labeled.joblib"
HISTGB_FALLBACK = BUNDLE_ROOT / "data" / "histgb_anti_phase_vs_not_anti_phase.joblib"
SOFTGATE_PATH = BUNDLE_ROOT / "data" / "best_plv_composite_softgate.json"

_MODEL = None
_SOFTGATE = None
_MODEL_PATH_LOADED: Path | None = None


def _resolve_histgb_path() -> Path:
    override = os.environ.get("CPG_HISTGB_MODEL")
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"CPG_HISTGB_MODEL does not exist: {path}")
        return path
    if HISTGB_PATH.is_file():
        return HISTGB_PATH
    return HISTGB_FALLBACK


def _load_model():
    global _MODEL, _MODEL_PATH_LOADED
    path = _resolve_histgb_path()
    if _MODEL is None or _MODEL_PATH_LOADED != path:
        if not path.is_file():
            raise FileNotFoundError(f"HistGB model not found: {path}")
        _MODEL = joblib.load(path)
        _MODEL_PATH_LOADED = path
    return _MODEL


def _load_softgate():
    global _SOFTGATE
    if _SOFTGATE is None:
        w, names, alpha = load_softgate(SOFTGATE_PATH)
        _SOFTGATE = (w, alpha)
    return _SOFTGATE


def compute_plv_features(t: np.ndarray, f_flex: np.ndarray, f_ext: np.ndarray) -> dict[str, float]:
    """Compute muscle PLV feature vector via portable bundle worker."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as tmp:
        pd.DataFrame({"t": t, "F_flex": f_flex, "F_ext": f_ext}).to_csv(tmp.name, index=False)
        path = Path(tmp.name)
    try:
        return compute_plv_for_muscle_csv(path)
    finally:
        path.unlink(missing_ok=True)


def compute_plv_features_fast(
    t: np.ndarray,
    f_flex: np.ndarray,
    f_ext: np.ndarray,
) -> dict[str, float]:
    """Array-based PLV features without tempfile / bootstrap (for sliding M_dyn)."""
    from _muscle_plv_worker import (
        FREQ_BAND,
        _amplitude_balance_score,
        _envelope_peak_count,
        _phase_antiphase_score_deg,
        _soft_gate_from_env_peaks,
        bandpass_filter,
        calculate_phase_lag_peaks,
        extract_phase,
        infer_sampling_rate_from_t,
    )

    T = np.asarray(t, dtype=float)
    F_flex = np.asarray(f_flex, dtype=float)
    F_ext = np.asarray(f_ext, dtype=float)
    min_len = min(len(F_flex), len(F_ext), len(T))
    F_flex, F_ext, T = F_flex[:min_len], F_ext[:min_len], T[:min_len]

    out: dict[str, float] = {
        "plv_hilbert": np.nan,
        "plv_hilbert_std": np.nan,
        "plv_hilbert_ci_lower": np.nan,
        "plv_hilbert_ci_upper": np.nan,
        "phase_shift_hilbert_deg": np.nan,
        "plv_composite_anti": np.nan,
        "plv_comp_amp_score": np.nan,
        "plv_comp_phase_score": np.nan,
        "plv_comp_env_peaks_flex": np.nan,
        "plv_comp_env_peaks_ext": np.nan,
        "plv_comp_zeroed_by_peaks": np.nan,
        "plv_comp_gate_alpha": np.nan,
        "plv_comp_gate_g": np.nan,
        "plv_comp_w_plv": 0.50,
        "plv_comp_w_amp": 0.20,
        "plv_comp_w_phase": 0.30,
        "plv_phase_lag_deg": np.nan,
        "plv_phase_lag_std": np.nan,
        "plv_filtered_corr": np.nan,
        "plv_n_peaks_flex": np.nan,
        "plv_n_peaks_ext": np.nan,
        "plv_sampling_hz": np.nan,
        "plv_error": np.nan,
    }
    if min_len < 10:
        out["plv_error"] = 4.0
        return out

    sampling_rate = infer_sampling_rate_from_t(T)
    out["plv_sampling_hz"] = float(sampling_rate)
    F_flex_filt = bandpass_filter(F_flex - np.mean(F_flex), sampling_rate, *FREQ_BAND)
    F_ext_filt = bandpass_filter(F_ext - np.mean(F_ext), sampling_rate, *FREQ_BAND)
    phase_flex = extract_phase(F_flex, sampling_rate, FREQ_BAND)
    phase_ext = extract_phase(F_ext, sampling_rate, FREQ_BAND)
    edge = int(min(min_len // 10, round(sampling_rate * 0.25)))
    if edge > 0 and min_len > 2 * edge + 10:
        phase_flex = phase_flex[edge:-edge]
        phase_ext = phase_ext[edge:-edge]
    valid = np.isfinite(phase_flex) & np.isfinite(phase_ext)
    if np.count_nonzero(valid) >= 10:
        phase_diff = np.angle(np.exp(1j * (phase_flex[valid] - phase_ext[valid])))
        vector = np.mean(np.exp(1j * phase_diff))
        plv_base = float(np.abs(vector))
        mean_phase_lag_deg = float(np.degrees(np.angle(vector)))
    else:
        plv_base = float("nan")
        mean_phase_lag_deg = float("nan")
    plv_results = {
        "plv": plv_base,
        "mean_phase_lag_deg": mean_phase_lag_deg,
        "plv_std": 0.0,
        "plv_ci_lower": plv_base,
        "plv_ci_upper": plv_base,
    }
    peak_results = calculate_phase_lag_peaks(F_flex, F_ext, T, sampling_rate, FREQ_BAND)

    if min_len > 2:
        s1 = np.asarray(F_flex_filt, dtype=np.float64)
        s2 = np.asarray(F_ext_filt, dtype=np.float64)
        if np.std(s1) > 1e-12 and np.std(s2) > 1e-12:
            corr_val = float(np.corrcoef(s1, s2)[0, 1])
        else:
            corr_val = np.nan
    else:
        corr_val = np.nan

    out["plv_hilbert"] = float(plv_results["plv"])
    out["plv_hilbert_std"] = float(plv_results["plv_std"])
    out["plv_hilbert_ci_lower"] = float(plv_results["plv_ci_lower"])
    out["plv_hilbert_ci_upper"] = float(plv_results["plv_ci_upper"])
    out["phase_shift_hilbert_deg"] = float(plv_results["mean_phase_lag_deg"])
    out["plv_phase_lag_deg"] = float(peak_results.get("phase_lag_deg", np.nan))
    out["plv_phase_lag_std"] = float(peak_results.get("phase_lag_std", np.nan))
    out["plv_n_peaks_flex"] = float(peak_results.get("n_peaks_1", np.nan))
    out["plv_n_peaks_ext"] = float(peak_results.get("n_peaks_2", np.nan))
    out["plv_filtered_corr"] = float(corr_val) if np.isfinite(corr_val) else np.nan

    amp_score = _amplitude_balance_score(F_flex_filt, F_ext_filt)
    phase_score = _phase_antiphase_score_deg(out["phase_shift_hilbert_deg"])
    env_peaks_flex = _envelope_peak_count(F_flex_filt, sampling_rate)
    env_peaks_ext = _envelope_peak_count(F_ext_filt, sampling_rate)
    out["plv_comp_amp_score"] = float(amp_score) if np.isfinite(amp_score) else np.nan
    out["plv_comp_phase_score"] = float(phase_score) if np.isfinite(phase_score) else np.nan
    out["plv_comp_env_peaks_flex"] = float(env_peaks_flex)
    out["plv_comp_env_peaks_ext"] = float(env_peaks_ext)

    w_plv, w_amp, w_phase = 0.50, 0.20, 0.30
    base = float(out["plv_hilbert"])
    if np.isfinite(base) and np.isfinite(amp_score) and np.isfinite(phase_score):
        comp = (w_plv * base + w_amp * float(amp_score) + w_phase * float(phase_score)) / (
            w_plv + w_amp + w_phase
        )
    else:
        comp = float("nan")
    g = _soft_gate_from_env_peaks(env_peaks_flex, env_peaks_ext, 1.0)
    out["plv_comp_gate_alpha"] = 1.0
    out["plv_comp_gate_g"] = float(g)
    out["plv_comp_zeroed_by_peaks"] = 1.0 if ((env_peaks_flex > 2) or (env_peaks_ext > 2)) else 0.0
    out["plv_composite_anti"] = float(g * comp) if np.isfinite(comp) else np.nan
    return out


def _scores_from_feats(feats: dict, threshold: float) -> dict:
    row = pd.DataFrame([feats])
    w, alpha = _load_softgate()
    row["plv_composite_soft_opt"] = vector_plv_composite_soft_opt(row, w, alpha)
    bundle = _load_model()
    clf = bundle["estimator"]
    use_native_nan = bundle.get("preprocessing") == "nan_native_v2"
    X, _ = build_feature_matrix(row, impute=not use_native_nan)
    p_base = float(clf.predict_proba(X)[0, 1])
    p = p_base
    phase_hilbert = float(feats.get("phase_shift_hilbert_deg", np.nan))
    phase_gate_deg = bundle.get("phase_gate_deg")
    if phase_gate_deg is not None:
        if np.isfinite(phase_hilbert):
            phase_distance = abs((phase_hilbert - 180.0 + 180.0) % 360.0 - 180.0)
            if phase_distance > float(phase_gate_deg):
                p = 0.0
        else:
            p = 0.0
    plv_gate_min = bundle.get("plv_gate_min")
    if plv_gate_min is not None:
        plv_for_gate = float(feats.get("plv_hilbert", np.nan))
        if not np.isfinite(plv_for_gate) or plv_for_gate < float(plv_gate_min):
            p = 0.0
    phase = feats.get("phase_shift_hilbert_deg", np.nan)
    if not np.isfinite(phase):
        phase = feats.get("plv_phase_lag_deg", np.nan)
    plv_muscle = float(feats.get("plv_hilbert", np.nan))
    plv_std = float(feats.get("plv_hilbert_std", np.nan))
    return {
        "plv": p,
        "phase_shift": float(phase) if np.isfinite(phase) else 0.0,
        "plv_std": plv_std if np.isfinite(plv_std) else 0.0,
        "anti_phase": int(p >= threshold),
        "ml_p_anti_phase": p,
        "ml_base_score": p_base,
        "plv_muscle_hilbert": plv_muscle,
        "plv_composite_soft_opt": float(row["plv_composite_soft_opt"].iloc[0]),
        "phase_shift_peaks_deg": float(feats.get("plv_phase_lag_deg", np.nan)),
        "activity_valid": bool(np.isfinite(plv_muscle)),
        "model_path": str(_MODEL_PATH_LOADED) if _MODEL_PATH_LOADED else None,
        "ml_mode_label": "anti_phase" if p >= threshold else "not_anti_phase",
    }


def predict_ml_mode(t: np.ndarray, f_flex: np.ndarray, f_ext: np.ndarray, threshold: float = 0.5) -> dict:
    """Return ML scores using deterministic array features (no bootstrap)."""
    return _scores_from_feats(compute_plv_features_fast(t, f_flex, f_ext), threshold)


def predict_ml_mode_fast(
    t: np.ndarray,
    f_flex: np.ndarray,
    f_ext: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Fast HistGB M for sliding windows (no CSV, no bootstrap)."""
    return _scores_from_feats(compute_plv_features_fast(t, f_flex, f_ext), threshold)
