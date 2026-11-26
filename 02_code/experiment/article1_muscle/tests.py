"""Synthetic muscle-wave tests, Hilbert vs peaks, and short-window PLV trap."""
from __future__ import annotations

import unittest

import numpy as np

from experiment.article1_muscle.metrics import muscle_metrics, plv_pair
from experiment.article1_muscle.regime import classify_muscle
from experiment.article1_muscle.windows import event_times


def _sine(fs, seconds, freq, phase=0.0, amp=1.0, noise=0.0, seed=0, offset=0.0):
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    x = offset + amp * np.sin(2 * np.pi * freq * t + phase)
    if noise:
        x = x + rng.normal(0.0, noise, size=n)
    return t * 1000.0, x


class MuscleMetricTests(unittest.TestCase):
    def test_antiphase_working(self):
        t, a = _sine(1000.0, 8.0, 5.5, 0.0, amp=1.0, offset=1.0)
        _, b = _sine(1000.0, 8.0, 5.5, np.pi, amp=1.0, offset=1.0)
        m = classify_muscle(muscle_metrics(t, a, b, n_cycles_min=5))
        self.assertEqual(m["muscle_working"], 1)
        self.assertGreater(m["muscle_plv"], 0.95)
        self.assertLess(m["muscle_phase_error_180"], 10.0)

    def test_inphase_not_working(self):
        t, a = _sine(1000.0, 8.0, 5.5, 0.0, amp=1.0, offset=1.0)
        m = classify_muscle(muscle_metrics(t, a, a, n_cycles_min=5))
        self.assertEqual(m["muscle_working"], 0)
        self.assertIn("phase", m["muscle_fail_reasons"])
        self.assertGreater(m["muscle_plv"], 0.95)

    def test_quarter_high_plv_not_antiphase(self):
        t, a = _sine(1000.0, 8.0, 5.5, 0.0, amp=1.0, offset=1.0)
        _, b = _sine(1000.0, 8.0, 5.5, np.pi / 2, amp=1.0, offset=1.0)
        m = muscle_metrics(t, a, b)
        self.assertGreater(m["muscle_plv"], 0.95)
        self.assertGreater(m["muscle_phase_error_180"], 60.0)
        self.assertEqual(classify_muscle(m)["muscle_working"], 0)

    def test_zero_nan(self):
        z = np.zeros(8000)
        t = np.arange(8000)
        m = muscle_metrics(t, z, z)
        self.assertFalse(np.isfinite(m["muscle_plv"]))
        self.assertFalse(np.isfinite(m["muscle_freq_hz"]))
        self.assertFalse(np.isfinite(m["muscle_duty"]))
        self.assertIn("inactive", m["muscle_invalid_reason"])

    def test_weak_signal_inactive(self):
        t, a = _sine(1000.0, 8.0, 5.5, 0.0, amp=1e-8, offset=0.0)
        _, b = _sine(1000.0, 8.0, 5.5, np.pi, amp=1e-8, offset=0.0)
        m = muscle_metrics(t, a, b)
        self.assertEqual(m["muscle_active_both"], 0)

    def test_unequal_frequency(self):
        t, a = _sine(1000.0, 8.0, 5.0, 0.0, amp=1.0, offset=1.0)
        _, b = _sine(1000.0, 8.0, 7.5, np.pi, amp=1.0, offset=1.0)
        m = muscle_metrics(t, a, b)
        self.assertGreater(m["muscle_freq_diff_hz"], 1.5)
        self.assertLess(m["muscle_plv"], 0.7)

    def test_phase_drift_lowers_plv(self):
        fs, seconds, f0 = 1000.0, 8.0, 5.5
        n = int(seconds * fs)
        t = np.arange(n) / fs
        a = 1.0 + np.sin(2 * np.pi * f0 * t)
        b = 1.0 + np.sin(2 * np.pi * f0 * t + np.pi + 0.8 * t)
        m = muscle_metrics(t * 1000.0, a, b)
        t2, a2 = _sine(fs, seconds, f0, 0.0, amp=1.0, offset=1.0)
        _, b2 = _sine(fs, seconds, f0, np.pi, amp=1.0, offset=1.0)
        m2 = muscle_metrics(t2, a2, b2)
        self.assertLess(m["muscle_plv"], m2["muscle_plv"])

    def test_short_window_edge_trap(self):
        t, a = _sine(1000.0, 1.0, 5.5, 0.0, amp=1.0, offset=1.0)
        _, b = _sine(1000.0, 1.0, 5.5, np.pi, amp=1.0, offset=1.0)
        out = plv_pair(a, b, 1000.0, edge_ms=400.0)
        self.assertLess(out["usable_s"], 0.35)
        t2, a2 = _sine(1000.0, 2.0, 5.5, 0.0, amp=1.0, offset=1.0)
        _, b2 = _sine(1000.0, 2.0, 5.5, np.pi, amp=1.0, offset=1.0)
        out2 = plv_pair(a2, b2, 1000.0, edge_ms=400.0)
        self.assertGreater(out2["usable_s"], 1.0)

    def test_hilbert_peak_agree_on_antiphase(self):
        t, a = _sine(1000.0, 8.0, 5.5, 0.0, amp=1.0, offset=1.0)
        _, b = _sine(1000.0, 8.0, 5.5, np.pi, amp=1.0, offset=1.0)
        m = muscle_metrics(t, a, b)
        self.assertEqual(m["muscle_hilbert_peak_disagree"], 0)
        self.assertTrue(np.isfinite(m["muscle_phase_peaks_deg"]))
        delta = abs((m["muscle_phase_deg"] - m["muscle_phase_peaks_deg"] + 180.0) % 360.0 - 180.0)
        self.assertLess(delta, 35.0)

    def test_events_first_vs_stable(self):
        windows = []
        for i in range(20):
            ok = 1 if 5 <= i < 8 or i >= 12 else 0
            windows.append(
                {
                    "t_start_ms": 10000 + i * 200,
                    "t_end_ms": 10000 + i * 200 + 2000,
                    "t_center_ms": 10000 + i * 200 + 1000,
                    "muscle_working": ok,
                    "analysis_ms": 2000,
                }
            )
        ev = event_times(windows, 10000.0, "muscle_working", 16000.0, True)
        self.assertTrue(np.isfinite(ev["t_first_entry_ms"]))
        self.assertTrue(np.isfinite(ev["t_stable_ms"]))
        self.assertGreaterEqual(ev["t_stable_ms"], ev["t_first_entry_ms"])
        self.assertEqual(ev["relapse"], 1)

    def test_post_window_starts_after_switch(self):
        windows = [
            {"t_start_ms": 8000.0, "t_end_ms": 10000.0, "t_center_ms": 9000.0, "muscle_working": 0, "analysis_ms": 2000},
            {"t_start_ms": 9000.0, "t_end_ms": 11000.0, "t_center_ms": 10000.0, "muscle_working": 1, "analysis_ms": 2000},
            {"t_start_ms": 10000.0, "t_end_ms": 12000.0, "t_center_ms": 11000.0, "muscle_working": 1, "analysis_ms": 2000},
            {"t_start_ms": 10200.0, "t_end_ms": 12200.0, "t_center_ms": 11200.0, "muscle_working": 1, "analysis_ms": 2000},
            {"t_start_ms": 10400.0, "t_end_ms": 12400.0, "t_center_ms": 11400.0, "muscle_working": 1, "analysis_ms": 2000},
        ]
        ev = event_times(windows, 10000.0, "muscle_working", 12400.0, True)
        self.assertAlmostEqual(ev["t_first_entry_ms"], 2000.0)


def run_tests() -> dict:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MuscleMetricTests)
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    return {
        "tests_run": result.testsRun,
        "passed": result.wasSuccessful(),
        "failures": [str(x[0]) for x in result.failures],
        "errors": [str(x[0]) for x in result.errors],
    }
