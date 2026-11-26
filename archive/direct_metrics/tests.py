"""Synthetic tests for canonical PLV and peak-phase lag."""
from __future__ import annotations

import unittest

import numpy as np

from experiment.article1_direct.metrics import peak_phase, plv_pair


def _sine(fs: float, seconds: float, freq: float, phase: float = 0.0, noise: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * freq * t + phase)
    if noise:
        x = x + rng.normal(0.0, noise, size=n)
    return t * 1000.0, x


class DirectMetricTests(unittest.TestCase):
    def test_identical_sines(self) -> None:
        _, a = _sine(1000.0, 8.0, 2.0, 0.0)
        out = plv_pair(a, a, 1000.0)
        self.assertGreater(out["plv"], 0.98)
        self.assertLess(abs(out["mean_phase_deg"]), 8.0)

    def test_inverted_sines(self) -> None:
        _, a = _sine(1000.0, 8.0, 2.0, 0.0)
        out = plv_pair(a, -a, 1000.0)
        self.assertGreater(out["plv"], 0.98)
        self.assertLess(out["phase_error_180_deg"], 10.0)
        self.assertLess(abs(abs(out["mean_phase_deg"]) - 180.0), 8.0)

    def test_quarter_period(self) -> None:
        _, a = _sine(1000.0, 8.0, 2.0, 0.0)
        _, b = _sine(1000.0, 8.0, 2.0, np.pi / 2)
        out = plv_pair(a, b, 1000.0)
        self.assertGreater(out["plv"], 0.98)
        self.assertLess(abs(abs(out["mean_phase_deg"]) - 90.0), 10.0)

    def test_different_frequencies_plv_falls_with_duration(self) -> None:
        short_a = np.sin(2 * np.pi * 2.0 * np.arange(2000) / 1000.0)
        short_b = np.sin(2 * np.pi * 3.1 * np.arange(2000) / 1000.0)
        long_a = np.sin(2 * np.pi * 2.0 * np.arange(20000) / 1000.0)
        long_b = np.sin(2 * np.pi * 3.1 * np.arange(20000) / 1000.0)
        plv_short = plv_pair(short_a, short_b, 1000.0, edge_ms=100.0)["plv"]
        plv_long = plv_pair(long_a, long_b, 1000.0, edge_ms=100.0)["plv"]
        self.assertTrue(np.isfinite(plv_short) and np.isfinite(plv_long))
        self.assertLess(plv_long, plv_short)

    def test_noise_reduces_plv(self) -> None:
        _, a = _sine(1000.0, 8.0, 2.0, 0.0)
        _, b_clean = _sine(1000.0, 8.0, 2.0, np.pi)
        _, b_noisy = _sine(1000.0, 8.0, 2.0, np.pi, noise=1.2, seed=3)
        clean = plv_pair(a, b_clean, 1000.0)["plv"]
        noisy = plv_pair(a, b_noisy, 1000.0)["plv"]
        self.assertGreater(clean, noisy)

    def test_zero_signals_nan(self) -> None:
        z = np.zeros(8000)
        out = plv_pair(z, z, 1000.0)
        self.assertFalse(np.isfinite(out["plv"]))

    def test_time_origin_shift_preserves_lag(self) -> None:
        t, a = _sine(1000.0, 8.0, 2.0, 0.0)
        _, b = _sine(1000.0, 8.0, 2.0, np.pi)
        base = plv_pair(a, b, 1000.0)
        shifted = plv_pair(a[200:], b[200:], 1000.0)
        delta = abs((base["mean_phase_deg"] - shifted["mean_phase_deg"] + 180.0) % 360.0 - 180.0)
        self.assertLess(delta, 8.0)

    def test_channel_swap_flips_phase_sign(self) -> None:
        _, a = _sine(1000.0, 8.0, 2.0, 0.0)
        _, b = _sine(1000.0, 8.0, 2.0, 0.6)
        ab = plv_pair(a, b, 1000.0)
        ba = plv_pair(b, a, 1000.0)
        self.assertLess(abs(ab["plv"] - ba["plv"]), 0.02)
        self.assertLess(abs(ab["mean_phase_deg"] + ba["mean_phase_deg"]), 8.0)

    def test_peak_phase_uses_relative_lag(self) -> None:
        fs = 1000.0
        t = np.arange(0.0, 8.0, 1.0 / fs) * 1000.0
        period = 400.0
        flex = np.exp(-(((t % period) - 80.0) / 25.0) ** 2)
        ext = np.exp(-(((t % period) - 280.0) / 25.0) ** 2)
        out = peak_phase(t, flex, ext, prominence_fraction=0.2, min_peak_distance_ms=200.0)
        self.assertGreater(out["n_cycle_lags"], 5)
        self.assertLess(abs(abs(out["phase_peaks_deg"]) - 180.0), 25.0)

    def test_nonsinusoidal_bursts_antiphase(self) -> None:
        fs = 1000.0
        t = np.arange(0.0, 10.0, 1.0 / fs)
        flex = (np.sin(2 * np.pi * 1.5 * t) > 0.3).astype(float)
        ext = (np.sin(2 * np.pi * 1.5 * t + np.pi) > 0.3).astype(float)
        flex = flex + 0.05 * np.sin(20 * np.pi * t)
        ext = ext + 0.05 * np.sin(20 * np.pi * t)
        out = plv_pair(flex, ext, fs)
        self.assertGreater(out["plv"], 0.7)
        self.assertLess(out["phase_error_180_deg"], 30.0)


def run_tests() -> dict:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DirectMetricTests)
    result = unittest.TestResult()
    suite.run(result)
    return {
        "tests_run": result.testsRun,
        "passed": result.wasSuccessful(),
        "failures": [str(x[1]) for x in result.failures],
        "errors": [str(x[1]) for x in result.errors],
    }


if __name__ == "__main__":
    unittest.main()
