"""Working label unchanged; overlap identity and frozen pulse metrics."""
from __future__ import annotations

from typing import Any

import numpy as np

from experiment.article1_g_ext.scoring import downsample_forces, numeric_fail_row
from experiment.article1_map200.scoring import score_map200
from experiment.article1_muscle.metrics import DUTY_FRACTION, Segment, _channel
from experiment.article1_g_close.common import PULSE_THR, PULSE_THR_HI, PULSE_THR_LO, SCORE_MS


def _norm01(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, [5.0, 95.0])
    return np.zeros_like(x) if hi - lo < 1e-12 else np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def overlap_identity(u: np.ndarray, v: np.ndarray) -> dict[str, float]:
    s = float(np.mean(u + v))
    a = float(np.mean(np.abs(u - v)))
    mx = float(np.mean(np.maximum(u, v)))
    mn = float(np.mean(np.minimum(u, v)))
    c = mn / mx if mx > 1e-12 else float("nan")
    c_id = (s - a) / (s + a) if (s + a) > 1e-12 else float("nan")
    a_over_s = a / s if s > 1e-12 else float("nan")
    return {
        "S": s, "A": a, "C": c, "C_from_SA": c_id, "A_over_S": a_over_s,
        "C_identity_abs_err": abs(c - c_id) if np.isfinite(c) and np.isfinite(c_id) else float("nan"),
        "AS_ge_0p60": int(np.isfinite(a_over_s) and a_over_s >= 0.60),
        "C_le_0p25": int(np.isfinite(c) and c <= 0.25),
    }


def _run_widths_ms(u: np.ndarray, dt_ms: float, thr: float) -> dict[str, float]:
    on = u >= thr
    if not np.any(on):
        return {"n_pulses": 0.0, "width_ms": float("nan"), "duty": float(np.mean(on))}
    idx = np.where(np.diff(on.astype(int)))[0] + 1
    parts = np.split(on, idx)
    widths = [p.size * dt_ms for p in parts if p.size and p[0]]
    return {
        "n_pulses": float(len(widths)),
        "width_ms": float(np.mean(widths)) if widths else float("nan"),
        "duty": float(np.mean(on)),
    }


def _trough(u: np.ndarray, thr: float) -> float:
    off = u < thr
    return float(np.mean(u[off])) if np.any(off) else float("nan")


def peak_order_from_times(tf: np.ndarray, te: np.ndarray) -> dict[str, Any]:
    """Peak order from forward delays, not from which muscle starts the window.

    delay_flex_to_ext: median time from a flex peak to the next ext peak.
    delay_ext_to_flex: median time from an ext peak to the next flex peak.
    In antiphase both are ~half-period. Shorter delay means that muscle's
    peak is followed more quickly by the other (asymmetric pulse placement).
    Independent nearest-neighbour sign gives p_flex_first (no greedy lock).
    """
    tf = np.sort(np.asarray(tf, float))
    te = np.sort(np.asarray(te, float))
    empty = {
        "n_peak_pairs": 0, "n_flex_first": 0, "n_ext_first": 0,
        "p_flex_first": float("nan"), "peak_order": "undefined",
        "delay_flex_to_ext_ms": float("nan"), "delay_ext_to_flex_ms": float("nan"),
    }
    if tf.size < 2 or te.size < 2:
        return empty

    def _fwd(a, b):
        out = []
        for t0 in a:
            nxt = b[b > t0 + 1e-9]
            if nxt.size:
                out.append(float(nxt[0] - t0))
        return np.asarray(out, float)

    d_fe, d_ef = _fwd(tf, te), _fwd(te, tf)
    med_fe = float(np.nanmedian(d_fe)) if d_fe.size else float("nan")
    med_ef = float(np.nanmedian(d_ef)) if d_ef.size else float("nan")
    n_f = n_e = 0
    for tfp in tf:
        j = int(np.argmin(np.abs(te - tfp)))
        if tfp < te[j] - 1e-9:
            n_f += 1
        elif tfp > te[j] + 1e-9:
            n_e += 1
    n = n_f + n_e
    p = n_f / n if n else float("nan")
    if n < 3 or not (np.isfinite(med_fe) and np.isfinite(med_ef)):
        order = "undefined"
    elif med_fe < 0.9 * med_ef:
        order = "flex_leads"
    elif med_ef < 0.9 * med_fe:
        order = "ext_leads"
    else:
        order = "alternating"
    return {
        "n_peak_pairs": n, "n_flex_first": n_f, "n_ext_first": n_e,
        "p_flex_first": float(p) if n else float("nan"), "peak_order": order,
        "delay_flex_to_ext_ms": med_fe, "delay_ext_to_flex_ms": med_ef,
    }


def extra_from_rec(rec: dict[str, Any], score_ms: float = SCORE_MS) -> dict[str, float]:
    t = np.asarray(rec["t_ms"], float)
    t_end = float(t[-1])
    m = (t > t_end - score_ms) & (t <= t_end + 1e-9)
    if np.count_nonzero(m) < 64:
        return {}
    seg = Segment(t[m], rec["F_flex"][m], rec["F_ext"][m])
    u, v = _norm01(seg.sf), _norm01(seg.se)
    dt = float(seg.dt)
    ident = overlap_identity(u, v)
    wf = _run_widths_ms(u, dt, PULSE_THR)
    we = _run_widths_ms(v, dt, PULSE_THR)
    wf20, we20 = _run_widths_ms(u, dt, PULSE_THR_LO), _run_widths_ms(v, dt, PULSE_THR_LO)
    wf30, we30 = _run_widths_ms(u, dt, PULSE_THR_HI), _run_widths_ms(v, dt, PULSE_THR_HI)
    both = (u >= PULSE_THR) & (v >= PULSE_THR)
    cf, ce = _channel(seg.t, seg.ff, seg.sf), _channel(seg.t, seg.fe, seg.se)
    order = peak_order_from_times(seg.t[cf["peaks"]], seg.t[ce["peaks"]])
    return {
        **ident, **order,
        "pulse_width_flex_ms": wf["width_ms"], "pulse_width_ext_ms": we["width_ms"],
        "pulse_width_mean_ms": float(np.nanmean(np.array([wf["width_ms"], we["width_ms"]], dtype=float))),
        "duty_flex_pulse": wf["duty"], "duty_ext_pulse": we["duty"],
        "coact_duration_frac": float(np.mean(both)),
        "trough_flex": _trough(u, PULSE_THR), "trough_ext": _trough(v, PULSE_THR),
        "cv_flex": float(cf["cv"]), "cv_ext": float(ce["cv"]),
        "pulse_width_flex_ms_thr20": wf20["width_ms"], "pulse_width_ext_ms_thr20": we20["width_ms"],
        "pulse_width_flex_ms_thr30": wf30["width_ms"], "pulse_width_ext_ms_thr30": we30["width_ms"],
        "identity_ok": int(np.isfinite(ident["C_identity_abs_err"]) and ident["C_identity_abs_err"] < 1e-10),
        "C_equiv_AS": int(ident["C_le_0p25"] == ident["AS_ge_0p60"] or not np.isfinite(ident["C"])),
        "duty_code": DUTY_FRACTION, "pulse_thr": PULSE_THR,
    }


def score_close(rec: dict[str, Any]) -> dict[str, Any]:
    sc = score_map200(rec)
    sc.update(extra_from_rec(rec))
    sc["phase_valid"] = int(np.isfinite(sc.get("plv", np.nan)))
    return sc
