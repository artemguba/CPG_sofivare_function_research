"""Synthetic phase tests: in-phase, anti-phase, uncorrelated, inactive, wide pulses."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_close.common import append_log, write_json
from experiment.article1_g_close.s00_setup import current_run
from experiment.article1_g_close.scoring import extra_from_rec, overlap_identity, _norm01
from experiment.article1_muscle.metrics import Segment, static_score


def burst(t_ms, f_hz, phase_deg, amp=3.6, power=2.0):
    ph = 2 * np.pi * f_hz * t_ms / 1000.0 + np.radians(phase_deg)
    return amp * np.clip(np.cos(ph), 0, None) ** power


def rec_of(ff, fe, t):
    return {"t_ms": t, "F_flex": ff, "F_ext": fe}


def main() -> None:
    run = current_run()
    rng = np.random.default_rng(12)
    t = np.arange(1, 10001) * 1.0
    nse = lambda: rng.normal(0, 0.02, t.size)
    rows = []

    def add(name, ff, fe, expect):
        rec = rec_of(ff, fe, t)
        sc = static_score(rec, score_ms=5000.0)
        ex = extra_from_rec(rec)
        ok = True
        for k, (lo, hi) in expect.items():
            v = sc.get(k, ex.get(k))
            if lo is None:
                ok &= not np.isfinite(v) if hi is None else True
            else:
                ok &= np.isfinite(v) and lo <= float(v) <= hi
        rows.append({
            "test": name, "pass": bool(ok), "plv": sc["plv"], "phase_error_deg": sc["phase_error_deg"],
            "phase_error_peaks_deg": sc["phase_error_peaks_deg"], "coactivation": sc["coactivation"],
            "muscle_working": sc["muscle_working"], "invalid_reason": sc["invalid_reason"],
            "C": ex.get("C"), "A_over_S": ex.get("A_over_S"), "C_identity_abs_err": ex.get("C_identity_abs_err"),
            "hilbert_peak_disagree": sc.get("hilbert_peak_angle_disagree"),
        })

    add("anti_phase", burst(t, 5, 0) + nse(), burst(t, 5, 180) + nse(),
        {"plv": (0.9, 1.0), "phase_error_deg": (0, 8), "coactivation": (0, 0.15)})
    add("in_phase", burst(t, 5, 0) + nse(), burst(t, 5, 0) + nse(),
        {"phase_error_deg": (160, 180), "coactivation": (0.7, 1.0)})
    add("uncorrelated", burst(t, 5, 0) + nse(), burst(t, 7.3, 40) + nse(),
        {"plv": (0.0, 0.7)})
    add("inactive", np.zeros_like(t), np.zeros_like(t), {"plv": (None, None)})
    add("wide_antiphase_highC", burst(t, 5, 0, power=0.4) + nse(), burst(t, 5, 180, power=0.4) + nse(),
        {"plv": (0.7, 1.0), "phase_error_deg": (0, 20)})
    # identity on anti-phase
    rec = rec_of(burst(t, 5, 0), burst(t, 5, 180), t)
    seg = Segment(t, rec["F_flex"], rec["F_ext"])
    ident = overlap_identity(_norm01(seg.sf), _norm01(seg.se))
    ident_ok = ident["C_identity_abs_err"] < 1e-10
    df = pd.DataFrame(rows)
    df.to_csv(run / "03_tests" / "phase_synth.csv", index=False)
    write_json(run / "03_tests" / "phase_synth.json", {
        "n": int(len(df)), "n_pass": int(df["pass"].sum()), "all_pass": bool(df["pass"].all()),
        "identity_err": ident["C_identity_abs_err"], "identity_ok": ident_ok,
        "wide_pulse_note": "wide_antiphase: high PLV expected; C may exceed 0.25 — PLV≠alternation",
    })
    if not bool(df["pass"].all()) or not ident_ok:
        raise RuntimeError(f"phase synth failed: {df.loc[~df['pass'], 'test'].tolist()} ident={ident_ok}")
    append_log(run, f"s02: phase synth {int(df['pass'].sum())}/{len(df)} identity_ok={ident_ok}")


if __name__ == "__main__":
    main()
