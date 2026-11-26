"""Synthetic measurement tests: expected numbers AND class. Frozen 18:24 extras included."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_close.s02_phase_synth import burst
from experiment.article1_g_final.classify import atlas_type
from experiment.article1_g_final.s00_setup import current_run
from experiment.article1_g_final.scoring import cycles_on_segment, early_raw, score_static_rec
from experiment.article1_g_final.common import append_log, write_json


def rec_of(t, ff, fe):
    return {"t_ms": t, "F_flex": np.asarray(ff, float), "F_ext": np.asarray(fe, float)}


def main() -> None:
    run = current_run()
    rng = np.random.default_rng(13)
    t = np.arange(1, 10001) * 1.0
    nse = lambda s=0.02: rng.normal(0, s, t.size)
    rows = []

    def add(name, ff, fe, expect_cls, expect):
        sc = score_static_rec(rec_of(t, ff, fe))
        allow = (expect_cls,) if isinstance(expect_cls, str) else tuple(expect_cls)
        ok = sc["atlas_type"] in allow
        for k, (lo, hi) in expect.items():
            v = sc.get(k, np.nan)
            if lo is None and hi is None:
                ok &= not np.isfinite(v)
            else:
                ok &= np.isfinite(v) and lo <= float(v) <= hi
        rows.append({"test": name, "pass": bool(ok), "atlas_type": sc["atlas_type"],
                     "expect_type": str(expect_cls), "C": sc.get("C"), "plv": sc.get("plv"),
                     "plv_usable": sc.get("plv_usable"), "phase_error_peaks_deg": sc.get("phase_error_peaks_deg"),
                     "hilbert_suitable": sc.get("hilbert_suitable"), "n_cycles": sc.get("n_cycles"),
                     "window_dfreq_hz": sc.get("window_dfreq_hz"), "amp_flex": sc.get("amp_flex"),
                     "amp_ext": sc.get("amp_ext"), "atlas_reason": sc.get("atlas_reason")})

    add("anti", burst(t, 5, 0) + nse(), burst(t, 5, 180) + nse(), "antiphase_peaks",
        {"C": (0.0, 0.15), "phase_error_peaks_deg": (0, 12)})
    add("overlap", burst(t, 5, 0) + nse(), burst(t, 5, 0) + nse(), "high_overlap",
        {"C": (0.7, 1.0)})
    add("asymmetric", burst(t, 5, 0, amp=2.0, power=2.5) + nse(), burst(t, 5, 180, amp=5.0, power=0.6) + nse(),
        ("antiphase_peaks", "shifted_peaks"), {"phase_error_peaks_deg": (0, 45)})
    irr_f = burst(t, 5, 0)
    irr_e = burst(t, 5, 180)
    irr_e[4000:7000] = burst(t[4000:7000], 3.2, 40)
    add("irregular_mid", irr_f + nse(0.05), irr_e + nse(0.05), "irregular", {})
    add("inactive", np.zeros_like(t), np.zeros_like(t), "inactive", {"plv_usable": (None, None)})
    add("diff_freq", burst(t, 4, 0) + nse(), burst(t, 7, 180) + nse(), "irregular", {})
    add("noisy_anti", burst(t, 5, 0) + nse(0.4), burst(t, 5, 180) + nse(0.4), "antiphase_peaks",
        {"phase_error_peaks_deg": (0, 25)})
    ff, fe = burst(t, 5, 0), burst(t, 5, 180)
    ff[5000:] = burst(t[5000:], 5, 0)
    fe[5000:] = burst(t[5000:], 5, 0)
    add("switch_to_overlap_last5s", ff, fe, "high_overlap", {"C": (0.6, 1.0)})

    add("zero_peak_err", burst(t, 5, 0), burst(t, 5, 180), "antiphase_peaks",
        {"phase_error_peaks_deg": (0.0, 1e-6)})
    # Table-level zeros must not become missing (the or-np.nan bug).
    zrow = atlas_type({
        "amp_flex": 2.0, "amp_ext": 2.0, "n_cycles": 10.0, "cv": 0.05,
        "C": 0.0, "phase_error_peaks_deg": 0.0, "share_1to1": 1.0,
        "freq_flex_hz": 5.0, "freq_ext_hz": 5.0,
    })
    rows.append({"test": "zero_C", "pass": bool(zrow["atlas_type"] == "antiphase_peaks" and zrow["C_is_zero"] == 1),
                 "atlas_type": zrow["atlas_type"], "expect_type": "antiphase_peaks",
                 "C": 0.0, "plv": np.nan, "plv_usable": np.nan, "phase_error_peaks_deg": 0.0,
                 "hilbert_suitable": np.nan, "n_cycles": 10.0, "window_dfreq_hz": np.nan,
                 "amp_flex": 2.0, "amp_ext": 2.0, "atlas_reason": zrow["atlas_reason"]})
    zpe = atlas_type({
        "amp_flex": 2.0, "amp_ext": 2.0, "n_cycles": 10.0, "cv": 0.05,
        "C": 0.12, "phase_error_peaks_deg": 0.0, "share_1to1": 1.0,
        "freq_flex_hz": 5.0, "freq_ext_hz": 5.0,
    })
    rows.append({"test": "zero_peak_err_row", "pass": bool(zpe["atlas_type"] == "antiphase_peaks" and zpe["peak_err_is_zero"] == 1),
                 "atlas_type": zpe["atlas_type"], "expect_type": "antiphase_peaks",
                 "C": 0.12, "plv": np.nan, "plv_usable": np.nan, "phase_error_peaks_deg": 0.0,
                 "hilbert_suitable": np.nan, "n_cycles": 10.0, "window_dfreq_hz": np.nan,
                 "amp_flex": 2.0, "amp_ext": 2.0, "atlas_reason": zpe["atlas_reason"]})
    add("unilateral_flex", burst(t, 5, 0), np.zeros_like(t), "unilateral", {})
    add("unilateral_ext", np.zeros_like(t), burst(t, 5, 180), "unilateral", {})
    add("both_inactive", np.zeros_like(t), np.full_like(t, 0.02), "inactive", {})
    drift_e = burst(t, 5, 180)
    drift_e[:7000] = burst(t[:7000], 3.2, 180)
    add("phase_drift", burst(t, 5, 0), drift_e, "irregular", {})
    sw_f, sw_e = burst(t, 5, 0), burst(t, 5, 180)
    sw_f[4000:] = burst(t[4000:], 5, 0)
    sw_e[4000:] = burst(t[4000:], 5, 0)
    add("mid_record_switch", sw_f, sw_e, "high_overlap", {"C": (0.6, 1.0)})

    rec = rec_of(t, burst(t, 5, 0), burst(t, 5, 180))
    rec["F_flex"][5000:] = burst(t[5000:], 5, 0)
    rec["F_ext"][5000:] = burst(t[5000:], 5, 0)
    early = early_raw(rec["t_ms"], rec["F_flex"], rec["F_ext"], 5000.0, 400.0)
    cyc = cycles_on_segment(rec["t_ms"], rec["F_flex"], rec["F_ext"], 5000.0, 10000.0, drop_edge=True)
    mid_ok = np.isfinite(early["early_C"]) and early["early_C"] > 0.5

    df = pd.DataFrame(rows)
    df.to_csv(run / "03_tests" / "synth_measure.csv", index=False)
    write_json(run / "03_tests" / "synth_measure.json", {
        "n": int(len(df)), "n_pass": int(df["pass"].sum()), "all_pass": bool(df["pass"].all()),
        "early_C_after_switch": early["early_C"], "n_cycles_post": len(cyc), "mid_ok": bool(mid_ok),
        "failed": df.loc[~df["pass"], "test"].tolist(),
    })
    append_log(run, f"s01: synth {int(df['pass'].sum())}/{len(df)} mid_ok={mid_ok}")


if __name__ == "__main__":
    main()
