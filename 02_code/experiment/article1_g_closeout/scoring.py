"""Closeout scoring wrappers: 401-sample early window; PLV reason; rest N/A."""
from __future__ import annotations

from typing import Any

import numpy as np

from experiment.article1_g_close.scoring import _norm01, overlap_identity
from experiment.article1_g_closeout.common import EARLY_INCLUSIVE_MS, EARLY_N_AT_1MS
from experiment.article1_g_final.classify import atlas_type, _num
from experiment.article1_g_final.scoring import cycles_on_segment, score_static_rec, window_dfreq_hz


def plv_flag(row: dict[str, Any]) -> dict[str, Any]:
    n = _num(row, "n_cycles")
    if not np.isfinite(n):
        n = 0.0
    duty = np.nanmean([_num(row, "duty_flex_pulse"), _num(row, "duty_ext_pulse")])
    trough = np.nanmax([_num(row, "trough_flex"), _num(row, "trough_ext")])
    amp_f, amp_e = _num(row, "amp_flex"), _num(row, "amp_ext")
    rest = not (np.isfinite(amp_f) and amp_f >= 0.10) and not (np.isfinite(amp_e) and amp_e >= 0.10)
    if rest:
        reason, ok = "inactive", 0
    elif n < 5:
        reason, ok = "few_cycles", 0
    elif not np.isfinite(duty) or duty > 0.55:
        reason, ok = "duty_high", 0
    elif np.isfinite(trough) and trough > 0.35:
        reason, ok = "trough_high", 0
    else:
        reason, ok = "ok", 1
    plv = _num(row, "plv")
    return {
        "plv_usable": (plv if ok and np.isfinite(plv) else float("nan")),
        "plv_suitable": ok,
        "plv_unusable_reason": "" if ok else reason,
    }


def rest_na(row: dict[str, Any]) -> dict[str, Any]:
    """Both-rest: frequency, C, phase are N/A, not numeric zeros."""
    amp_f, amp_e = _num(row, "amp_flex"), _num(row, "amp_ext")
    rest = not (np.isfinite(amp_f) and amp_f >= 0.10) and not (np.isfinite(amp_e) and amp_e >= 0.10)
    out = dict(row)
    if rest:
        for k in ("freq_hz", "freq_flex_hz", "freq_ext_hz", "C", "coactivation",
                  "phase_deg", "phase_error_peaks_deg", "phase_peaks_deg", "plv",
                  "plv_usable", "period_ms"):
            out[k] = float("nan")
        out["metric_status_freq"] = "N/A_rest"
        out["metric_status_C"] = "N/A_rest"
        out["metric_status_phase"] = "N/A_rest"
    else:
        out["metric_status_freq"] = "defined" if np.isfinite(_num(row, "freq_hz")) else "undefined"
        out["metric_status_C"] = "defined" if np.isfinite(_num(row, "C", "coactivation")) else "undefined"
        out["metric_status_phase"] = "defined" if np.isfinite(_num(row, "phase_error_peaks_deg")) else "undefined"
    return out


def early_raw_401(t, ff, fe, t0: float, dur: float = EARLY_INCLUSIVE_MS) -> dict[str, float]:
    t = np.asarray(t, float)
    m = (t >= t0 - 1e-9) & (t <= t0 + dur + 1e-9)
    a, b = np.asarray(ff[m], float), np.asarray(fe[m], float)
    rec = {"early_n": int(a.size), "early_n_expected": EARLY_N_AT_1MS,
           "early_window_note": "inclusive [t_sw, t_sw+400] ms; 401 samples at 1 ms rec"}
    if a.size < 8:
        rec.update({k: float("nan") for k in
                    ("early_C", "early_amp_flex", "early_amp_ext", "early_mean_flex",
                     "early_mean_ext", "early_dF_flex", "early_dF_ext")})
        rec["early_applicable"] = 0
        rec["early_skip_reason"] = "short_window"
        return rec
    u, v = _norm01(a), _norm01(b)
    ident = overlap_identity(u, v)
    rec.update({
        "early_C": ident["C"],
        "early_amp_flex": float(np.percentile(a, 95) - np.percentile(a, 5)),
        "early_amp_ext": float(np.percentile(b, 95) - np.percentile(b, 5)),
        "early_mean_flex": float(np.mean(a)),
        "early_mean_ext": float(np.mean(b)),
        "early_dF_flex": float(a[-1] - a[0]),
        "early_dF_ext": float(b[-1] - b[0]),
        "early_applicable": 1,
        "early_skip_reason": "",
    })
    return rec


def cycles_from_npz(t, ff, fe, t_sw: float, t_end: float) -> list[dict]:
    rows = cycles_on_segment(t, ff, fe, t_sw, t_end, drop_edge=True)
    for r in rows:
        r["cycle_window_note"] = "flex-peak cycles with peak in (t_sw+400, t_end-400); not immediately after switch"
        r["missing_reason"] = ""
    return rows
