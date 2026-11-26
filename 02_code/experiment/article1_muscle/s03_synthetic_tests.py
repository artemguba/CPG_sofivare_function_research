"""TZ §3: synthetic tests of the muscle metrics and of the sliding-window event detector."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import STABLE_MS, WIN_STEP_MS, append_log, md_table, write_json
from experiment.article1_muscle.events import detect_events
from experiment.article1_muscle.metrics import segment_windows, static_score
from experiment.article1_muscle.s00_setup import current_run

FS = 1000.0


def burst(t_ms: np.ndarray, f_hz: float, phase_deg: float, amp: float = 3.6, drift_hz: float = 0.0) -> np.ndarray:
    ph = 2 * np.pi * (f_hz * t_ms / 1000.0 + 0.5 * drift_hz * (t_ms / 1000.0) ** 2) + np.radians(phase_deg)
    return amp * np.clip(np.cos(ph), 0, None) ** 2


def rec_of(ff: np.ndarray, fe: np.ndarray, t: np.ndarray) -> dict:
    return {"t_ms": t, "F_flex": ff, "F_ext": fe}


def case(name: str, ff, fe, t, expect_working: int | None, expect: dict) -> dict:
    sc = static_score(rec_of(ff, fe, t), score_ms=float(t[-1] - t[0] + 1.0))
    ok = True
    if expect_working is not None:
        ok &= sc["muscle_working"] == expect_working
    for k, (lo, hi) in expect.items():
        v = sc[k]
        if isinstance(lo, str):
            ok &= lo in str(v)
        elif lo is None:
            ok &= not np.isfinite(v)
        else:
            ok &= np.isfinite(v) and lo <= v <= hi
    return {"test": name, "pass": bool(ok), "muscle_working": sc["muscle_working"], "plv": sc["plv"], "phase_deg": sc["phase_deg"], "phase_error_deg": sc["phase_error_deg"],
            "phase_error_peaks_deg": sc["phase_error_peaks_deg"], "freq_flex_hz": sc["freq_flex_hz"], "freq_ext_hz": sc["freq_ext_hz"], "coactivation": sc["coactivation"],
            "duty": sc["duty"], "n_cycles": sc["n_cycles"], "invalid_reason": sc["invalid_reason"], "fail_reasons": sc["fail_reasons"], "expected": str(expect), "expected_working": expect_working}


def main() -> None:
    run = current_run()
    rng = np.random.default_rng(3)
    t = np.arange(1, 5001) * 1.0
    noise = lambda: rng.normal(0, 0.02, t.size)
    rows = [
        case("anti_phase_6Hz", burst(t, 6, 0) + noise(), burst(t, 6, 180) + noise(), t, 1, {"plv": (0.9, 1.0), "phase_error_deg": (0, 5), "coactivation": (0, 0.1)}),
        case("anti_phase_4Hz", burst(t, 4, 0) + noise(), burst(t, 4, 180) + noise(), t, 1, {"phase_error_deg": (0, 5)}),
        case("in_phase", burst(t, 6, 0) + noise(), burst(t, 6, 0) + noise(), t, 0, {"phase_error_deg": (170, 180), "coactivation": (0.8, 1.0)}),
        case("quadrature_90deg", burst(t, 6, 0) + noise(), burst(t, 6, 90) + noise(), t, 0, {"phase_error_deg": (80, 100)}),
        case("phase_drift_0.3Hz", burst(t, 6, 0) + noise(), burst(t, 6.3, 180) + noise(), t, 0, {"plv": (0.0, 0.7)}),
        case("unequal_freq_6_vs_4", burst(t, 6, 0) + noise(), burst(t, 4, 180) + noise(), t, 0, {"freq_flex_hz": (5.7, 6.3), "freq_ext_hz": (3.7, 4.3)}),
        case("no_force", np.zeros(t.size), np.zeros(t.size), t, 0, {"plv": (None, None), "invalid_reason": ("inactive_both", None)}),
        case("one_muscle_silent", burst(t, 6, 0), np.zeros(t.size), t, 0, {"plv": (None, None), "invalid_reason": ("inactive_ext", None)}),
        case("weak_signal_amp0.05", 0.05 / 3.6 * burst(t, 6, 0), 0.05 / 3.6 * burst(t, 6, 180), t, 0, {"invalid_reason": ("inactive", None)}),
    ]
    ts = np.arange(1, 1001) * 1.0
    rows.append(case("short_window_1s", burst(ts, 6, 0), burst(ts, 6, 180), ts, 0, {"plv": (None, None)}))
    for f in (4.0, 5.0, 6.0):
        t2 = np.arange(1, 10001) * 1.0
        r = rec_of(burst(t2, f, 0) + rng.normal(0, 0.02, t2.size), burst(t2, f, 180) + rng.normal(0, 0.02, t2.size), t2)
        w = pd.DataFrame(segment_windows(r, 0.0, 10000.0))
        rows.append({"test": f"window_2s_reliability_{f:g}Hz", "pass": bool(len(w) and w["muscle_working"].all() and w["n_cycles"].min() >= 4),
                     "muscle_working": int(w["muscle_working"].mean() == 1), "n_cycles": float(w["n_cycles"].min()), "plv": float(w["plv"].min()), "expected": "all 2 s windows working, ≥4 cycles", "expected_working": 1})
    t3 = np.arange(1, 40001) * 1.0
    sw = 20000.0
    ff = burst(t3, 6, 0)
    fe = np.where(t3 < sw, burst(t3, 6, 0), burst(t3, 6, 180))
    r = rec_of(ff + rng.normal(0, 0.02, t3.size), fe + rng.normal(0, 0.02, t3.size), t3)
    ev = detect_events(pd.DataFrame(segment_windows(r, sw, 40000.0)), sw)
    rows.append({"test": "step_in_to_anti_phase_detection_delay", "pass": bool(np.isfinite(ev["t_stable_ms"]) and ev["t_stable_ms"] <= 3500.0),
                 "expected": "stable detected ≤ 3.5 s after switch", "t_first_entry_ms": ev["t_first_ms"], "t_stable_ms": ev["t_stable_ms"], "expected_working": 1})
    fe2 = np.where(t3 < sw, burst(t3, 6, 180), burst(t3, 6, 0))
    r2 = rec_of(ff + rng.normal(0, 0.02, t3.size), fe2 + rng.normal(0, 0.02, t3.size), t3)
    ev2 = detect_events(pd.DataFrame(segment_windows(r2, sw, 40000.0)), sw)
    rows.append({"test": "step_anti_to_in_phase_never_stable", "pass": bool(not np.isfinite(ev2["t_stable_ms"]) and ev2["end_working"] == 0),
                 "expected": "no stable entry, end state 0", "t_stable_ms": ev2["t_stable_ms"], "expected_working": 0})
    df = pd.DataFrame(rows)
    df.to_csv(run / "03_tests" / "synthetic_metric_tests.csv", index=False)
    write_json(run / "03_tests" / "synthetic_metric_tests_summary.json", {"n": len(df), "n_pass": int(df["pass"].sum()), "failed": df.loc[~df["pass"], "test"].tolist(),
                                                                         "note": "Окно 1 с с обрезкой 400 мс внутри окна не используется (запрещено планом §4)."})
    (run / "03_tests" / "synthetic_metric_tests.md").write_text("# Синтетические тесты мышечных метрик\n\n" + md_table(df.drop(columns=["expected"]), ".3g") + "\n", encoding="utf-8")
    append_log(run, f"s03: synthetic tests {int(df['pass'].sum())}/{len(df)} pass; failed={df.loc[~df['pass'], 'test'].tolist()}")


if __name__ == "__main__":
    main()
