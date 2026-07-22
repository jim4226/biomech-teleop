"""Unit tests for the adaptive-frequency oscillator and gait-phase estimator."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from biomech_teleop.gait import AdaptiveOscillator, GaitPhaseEstimator  # noqa: E402


class TestAdaptiveOscillator(unittest.TestCase):
    def test_locks_to_input_frequency(self):
        f0 = 1.3  # Hz
        osc = AdaptiveOscillator(freq_hz0=0.8, coupling=4.0)
        dt = 0.005
        t = 0.0
        for _ in range(int(40 / dt)):  # 40 s to converge
            osc.update(math.sin(2 * math.pi * f0 * t), dt)
            t += dt
        self.assertAlmostEqual(osc.frequency_hz, f0, delta=0.05)

    def test_amplitude_settles_near_sqrt_mu(self):
        osc = AdaptiveOscillator(freq_hz0=1.0, mu=1.0, coupling=0.0)  # no drive
        for _ in range(2000):
            osc.update(0.0, 0.01)
        self.assertAlmostEqual(osc.amplitude, 1.0, delta=1e-2)

    def test_relocks_after_frequency_step(self):
        osc = AdaptiveOscillator(freq_hz0=1.0, coupling=4.0)
        dt = 0.005
        t = 0.0
        for _ in range(int(30 / dt)):
            osc.update(math.sin(2 * math.pi * 1.0 * t), dt); t += dt
        for _ in range(int(40 / dt)):  # step up to 1.7 Hz
            osc.update(math.sin(2 * math.pi * 1.7 * t), dt); t += dt
        self.assertAlmostEqual(osc.frequency_hz, 1.7, delta=0.08)


class TestGaitPhaseEstimator(unittest.TestCase):
    def test_phase_in_unit_interval_and_cadence(self):
        est = GaitPhaseEstimator(freq_hz0=0.8)
        stride_hz = 0.95  # ~114 steps/min
        dt = 0.01
        t = 0.0
        phase = 0.0
        for _ in range(int(60 / dt)):
            # a realistic non-sinusoidal thigh-angle-like signal (offset + harmonics)
            sig = 20.0 + 15.0 * math.sin(2 * math.pi * stride_hz * t) \
                + 4.0 * math.sin(4 * math.pi * stride_hz * t + 0.5)
            phase = est.update(sig, dt)
            t += dt
            self.assertGreaterEqual(phase, 0.0)
            self.assertLess(phase, 1.0)
        self.assertAlmostEqual(est.frequency_hz, stride_hz, delta=0.06)
        self.assertAlmostEqual(est.cadence_spm, stride_hz * 120.0, delta=8.0)

    def test_phase_advances_monotonically_between_wraps(self):
        est = GaitPhaseEstimator(freq_hz0=1.0)
        dt = 0.01
        t = 0.0
        # let it lock first
        for _ in range(4000):
            est.update(math.sin(2 * math.pi * 1.0 * t), dt); t += dt
        prev = est.phase
        wraps = 0
        ascending = 0
        for _ in range(400):
            est.update(math.sin(2 * math.pi * 1.0 * t), dt); t += dt
            p = est.phase
            if p < prev:
                wraps += 1
            else:
                ascending += 1
            prev = p
        # over ~4 s at 1 Hz we expect ~4 wraps and mostly-ascending phase
        self.assertGreaterEqual(ascending, 380)
        self.assertGreaterEqual(wraps, 2)


if __name__ == "__main__":
    unittest.main()
