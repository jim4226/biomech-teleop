"""Ground-contact event tests using deterministic force pulses."""

import tempfile
import unittest

from fixtures import NoNetworkMixin
from fixtures.physionet_gait_factory import create_trial
from biomech_teleop.datasets.physionet_gait import QCFailure, read_force_plate_csv
from biomech_teleop.evaluation.physionet_gait import (
    _event_f1,
    _match_events,
    _phase_wrap_events,
    detect_heel_strikes,
)


class TestHeelStrikeDetection(NoNetworkMixin, unittest.TestCase):
    def test_contact_timestamp_is_the_high_threshold_crossing(self):
        times = tuple(index / 1000.0 for index in range(1000))
        force = []
        for time_s in times:
            if 0.2 <= time_s < 0.6:
                force.append(1000.0 * min(1.0, (time_s - 0.2) / 0.1))
            else:
                force.append(0.0)
        events = detect_heel_strikes(
            times, tuple(force), threshold_n=100.0, hysteresis_n=50.0,
            min_contact_s=0.02, min_swing_s=0.02, refractory_s=0.1,
            lowpass_hz=None,
        )
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0], 0.211, places=3)

    def test_event_matching_is_maximum_cardinality_and_shared(self):
        reference = (0.0, 0.09)
        predicted = (-0.09, 0.01)
        matches, false_positive, false_negative = _match_events(
            reference, predicted, 0.1
        )
        self.assertEqual(len(matches), 2)
        self.assertEqual((false_positive, false_negative), (0, 0))
        self.assertEqual(_event_f1(reference, predicted, 0.1), 1.0)

    def test_event_matching_minimizes_error_after_maximizing_count(self):
        matches, _, _ = _match_events((0.0, 0.15), (0.1,), 0.1)
        self.assertEqual(matches, ((0.15, 0.1),))

    def test_phase_wrap_detection_ignores_small_backward_corrections(self):
        times = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
        phases = (0.35, 0.42, 0.40, 0.78, 0.97, 0.03)
        self.assertEqual(_phase_wrap_events(times, phases, 0.0, 1.0), (0.5,))

    def test_detects_known_left_and_right_strikes_within_twenty_ms(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=5.0, stride_hz=1.0)
            force = read_force_plate_csv(paths.force_plate)

        left = detect_heel_strikes(force.time_s, force.left_fz_n)
        right = detect_heel_strikes(force.time_s, force.right_fz_n)
        expected_left = (1.0, 2.0, 3.0, 4.0)
        expected_right = (1.5, 2.5, 3.5, 4.5)
        self.assertEqual(len(left), len(expected_left))
        self.assertEqual(len(right), len(expected_right))
        for got, expected in zip(left, expected_left):
            self.assertLessEqual(abs(got - expected), 0.020)
        for got, expected in zip(right, expected_right):
            self.assertLessEqual(abs(got - expected), 0.020)

    def test_refractory_period_rejects_double_contacts(self):
        times = tuple(i / 1000.0 for i in range(1500))
        force = [0.0] * len(times)
        for start in (200, 600, 1100):
            for index in range(start, min(start + 250, len(force))):
                force[index] = 200.0
        events = detect_heel_strikes(
            times, tuple(force), refractory_s=0.5, lowpass_hz=None
        )
        self.assertEqual(events, (0.2, 1.1))

    def test_hysteresis_requires_release_before_new_event(self):
        times = tuple(i / 1000.0 for i in range(1000))
        force = [0.0] * len(times)
        for index in range(100, 700):
            force[index] = 70.0 if index % 2 else 45.0
        events = detect_heel_strikes(
            times, tuple(force), threshold_n=50.0, hysteresis_n=20.0,
            refractory_s=0.1, min_contact_s=0.0, lowpass_hz=None,
        )
        self.assertEqual(events, (0.101,))

    def test_empty_and_subthreshold_inputs_have_explicit_outcomes(self):
        with self.assertRaises(QCFailure) as raised:
            detect_heel_strikes((), ())
        self.assertEqual(raised.exception.code, "insufficient_samples")
        times = (0.0, 0.1, 0.2)
        self.assertEqual(
            detect_heel_strikes(
                times, (0.0, 49.0, 0.0), threshold_n=50.0,
                hysteresis_n=20.0, min_contact_s=0.0, lowpass_hz=None,
            ),
            (),
        )

    def test_adaptive_detector_handles_negative_force_polarity(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = create_trial(tmp, duration_s=5.0, force_polarity=-1.0)
            force = read_force_plate_csv(paths.force_plate)
        events = detect_heel_strikes(force.time_s, force.left_fz_n)
        self.assertEqual(len(events), 4)

    def test_short_contact_spike_is_rejected(self):
        times = tuple(i / 1000.0 for i in range(1000))
        force = [0.0] * len(times)
        for index in range(200, 300):  # 100 ms < frozen 200 ms minimum
            force[index] = 500.0
        events = detect_heel_strikes(
            times, tuple(force), threshold_n=50.0, hysteresis_n=20.0,
            lowpass_hz=None,
        )
        self.assertEqual(events, ())

    def test_short_swing_does_not_create_second_strike(self):
        times = tuple(i / 1000.0 for i in range(1500))
        force = [0.0] * len(times)
        for index in range(100, 1200):
            force[index] = 500.0
        for index in range(500, 600):  # 100 ms < frozen 200 ms swing
            force[index] = 0.0
        events = detect_heel_strikes(
            times, tuple(force), threshold_n=50.0, hysteresis_n=20.0,
            lowpass_hz=None,
        )
        self.assertEqual(events, (0.1,))

    def test_adaptive_threshold_scales_with_load(self):
        times = tuple(i / 1000.0 for i in range(3000))
        base = [0.0] * len(times)
        for start in (200, 1200, 2200):
            for index in range(start, start + 350):
                base[index] = 100.0
        low = detect_heel_strikes(times, tuple(base), lowpass_hz=None)
        high = detect_heel_strikes(
            times, tuple(10.0 * value for value in base), lowpass_hz=None
        )
        self.assertEqual(low, high)

    def test_length_mismatch_and_bad_parameters_are_rejected(self):
        with self.assertRaises(QCFailure) as raised:
            detect_heel_strikes((0.0, 0.1), (0.0,))
        self.assertEqual(raised.exception.code, "insufficient_samples")
        with self.assertRaises(QCFailure) as raised:
            detect_heel_strikes((0.0,), (0.0,), threshold_n=-1.0)
        self.assertIn(raised.exception.code, {"insufficient_samples", "invalid_configuration"})
        with self.assertRaises(QCFailure) as raised:
            detect_heel_strikes((0.0,), (0.0,), refractory_s=-1.0)
        self.assertIn(raised.exception.code, {"insufficient_samples", "invalid_configuration"})

    def test_nonfinite_signal_and_time_are_rejected(self):
        with self.assertRaises(QCFailure) as raised:
            detect_heel_strikes((0.0, 0.1, 0.2), (0.0, float("nan"), 10.0))
        self.assertEqual(raised.exception.code, "nonfinite_force_signal")
        with self.assertRaises(QCFailure) as raised:
            detect_heel_strikes((0.0, float("inf"), 0.2), (0.0, 10.0, 0.0))
        self.assertEqual(raised.exception.code, "nonfinite_time")


if __name__ == "__main__":
    unittest.main()
