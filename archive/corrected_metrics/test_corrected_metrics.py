"""Synthetic regression tests for corrected phase and rhythm metrics."""
from __future__ import annotations

import unittest

import numpy as np

from experiment.article1_additional.common import burst_metrics
from experiment.metrics import phase_lag_hilbert_deg, plv_hilbert
from portable_mode_pipeline_bundle._muscle_plv_worker import calculate_phase_lag_peaks


class CorrectedMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fs = 1000.0
        self.t_s = np.arange(0.0, 5.0, 1.0 / self.fs)
        self.t_ms = self.t_s * 1000.0
        self.x = np.sin(2.0 * np.pi * 5.0 * self.t_s)

    def test_plv_measures_locking_not_antiphase(self) -> None:
        self.assertGreater(plv_hilbert(self.x, self.x, self.fs), 0.99)
        self.assertGreater(plv_hilbert(self.x, -self.x, self.fs), 0.99)

    def test_hilbert_phase_is_circularly_correct(self) -> None:
        phase_in = phase_lag_hilbert_deg(self.x, self.x, self.fs)
        phase_anti = phase_lag_hilbert_deg(self.x, -self.x, self.fs)
        self.assertLess(abs(phase_in), 1.0)
        self.assertLess(abs(abs(phase_anti) - 180.0), 1.0)

    def test_inactive_plv_is_nan(self) -> None:
        zero = np.zeros_like(self.x)
        self.assertTrue(np.isnan(plv_hilbert(zero, zero, self.fs)))
        self.assertTrue(np.isnan(phase_lag_hilbert_deg(zero, zero, self.fs)))

    def test_peak_phase_uses_relative_times(self) -> None:
        cases = {
            "in": (self.x, 0.0),
            "quarter": (np.sin(2.0 * np.pi * 5.0 * self.t_s + np.pi / 2.0), 90.0),
            "anti": (-self.x, 180.0),
        }
        for name, (other, expected) in cases.items():
            with self.subTest(name=name):
                result = calculate_phase_lag_peaks(
                    self.x,
                    other,
                    self.t_ms,
                    self.fs,
                    (1.0, 10.0),
                )
                self.assertLess(abs(result["phase_lag_deg"] - expected), 5.0)

    def test_burst_metrics_recover_frequency_and_alternation(self) -> None:
        flex = 1.0 + self.x
        ext = 1.0 - self.x
        metrics = burst_metrics(self.t_ms, flex, ext)
        self.assertLess(abs(metrics["freq_mean_hz"] - 5.0), 0.2)
        self.assertLess(metrics["phase_hilbert_abs_from_180"], 3.0)
        self.assertGreater(metrics["alternation_index"], 0.75)


if __name__ == "__main__":
    unittest.main()
