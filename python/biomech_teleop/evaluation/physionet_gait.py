"""Causal gait-phase evaluation against force-plate heel strikes."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from biomech_teleop.datasets.physionet_gait import (
    ForcePlateSeries,
    KinematicsSeries,
    QCFailure,
    read_force_plate_csv,
    read_joint_angles_csv,
)
from biomech_teleop.gait import GaitPhaseEstimator

ANALYSIS_PLAN_VERSION = "1.1.0"


@dataclass(frozen=True)
class TrialResult:
    status: str
    protocol_version: str
    analysis_plan_version: str
    execution_scope: str
    protocol_compliant: bool
    protocol_deviations: Tuple[str, ...]
    side: str
    sources: Mapping[str, str]
    time_sources: Mapping[str, str]
    windows_s: Mapping[str, float]
    parameters: Mapping[str, object]
    sample_counts: Mapping[str, int]
    event_counts: Mapping[str, int]
    phase_offset_cycles: float
    calibration_resultant_length: float
    metrics: Mapping[str, float]
    qc: Tuple[Mapping[str, object], ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "protocol_version": self.protocol_version,
            "analysis_plan_version": self.analysis_plan_version,
            "execution_scope": self.execution_scope,
            "protocol_compliant": self.protocol_compliant,
            "protocol_deviations": list(self.protocol_deviations),
            "side": self.side,
            "sources": dict(self.sources),
            "time_sources": dict(self.time_sources),
            "windows_s": dict(self.windows_s),
            "parameters": dict(self.parameters),
            "sample_counts": dict(self.sample_counts),
            "event_counts": dict(self.event_counts),
            "phase_offset_cycles": self.phase_offset_cycles,
            "calibration_resultant_length": self.calibration_resultant_length,
            "metrics": dict(self.metrics),
            "qc": [dict(item) for item in self.qc],
        }


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise QCFailure("invalid_force_signal", "Force signal is empty.")
    position = (len(ordered) - 1) * quantile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _biquad_lowpass(values: Sequence[float], sample_rate_hz: float, cutoff_hz: Optional[float]) -> Tuple[float, ...]:
    """Dependency-free, zero-phase second-order Butterworth low-pass."""
    if cutoff_hz is None or cutoff_hz <= 0 or cutoff_hz >= sample_rate_hz * 0.5:
        return tuple(values)
    k = math.tan(math.pi * cutoff_hz / sample_rate_hz)
    norm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
    b0 = k * k * norm
    b1 = 2.0 * b0
    b2 = b0
    a1 = 2.0 * (k * k - 1.0) * norm
    a2 = (1.0 - math.sqrt(2.0) * k + k * k) * norm

    def pass_once(signal: Sequence[float]) -> List[float]:
        if len(signal) < 3:
            return list(signal)
        x1 = x2 = signal[0]
        y1 = y2 = signal[0]
        output: List[float] = []
        for x0 in signal:
            y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            output.append(y0)
            x2, x1 = x1, x0
            y2, y1 = y1, y0
        return output

    forward = pass_once(values)
    return tuple(reversed(pass_once(tuple(reversed(forward)))))


def detect_foot_contacts(
    times: Sequence[float],
    fz: Sequence[float],
    *,
    threshold_n: Optional[float] = None,
    hysteresis_n: Optional[float] = None,
    refractory_s: float = 0.5,
    high_threshold_fraction: float = 0.10,
    release_threshold_fraction: float = 0.05,
    min_contact_s: float = 0.20,
    min_swing_s: float = 0.20,
    lowpass_hz: Optional[float] = 20.0,
) -> Tuple[float, ...]:
    """Detect vertical-GRF foot-contact onsets with hysteresis and debounce.

    The event timestamp is the first upward crossing of the high threshold,
    retained only after the signal remains above that threshold for the
    required contact duration.  Vertical force establishes foot contact; it
    does not prove anatomical heel-first contact.
    """
    if len(times) != len(fz) or len(times) < 2:
        raise QCFailure("insufficient_samples", "Force time and signal arrays must have equal length >= 2.")
    if any(not math.isfinite(value) for value in times):
        raise QCFailure("nonfinite_time", "Force timestamps must contain only finite values.")
    if any(not math.isfinite(value) for value in fz):
        raise QCFailure("nonfinite_force_signal", "Force signal must contain only finite values.")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise QCFailure("non_monotonic_time", "Force timestamps must be strictly increasing.")
    finite_parameters = (
        refractory_s, high_threshold_fraction, release_threshold_fraction,
        min_contact_s, min_swing_s,
    )
    if any(not math.isfinite(value) for value in finite_parameters):
        raise QCFailure("invalid_configuration", "Event parameters must be finite.")
    if threshold_n is not None and not math.isfinite(threshold_n):
        raise QCFailure("invalid_configuration", "Contact threshold must be finite.")
    if hysteresis_n is not None and not math.isfinite(hysteresis_n):
        raise QCFailure("invalid_configuration", "Hysteresis must be finite.")
    if lowpass_hz is not None and not math.isfinite(lowpass_hz):
        raise QCFailure("invalid_configuration", "Low-pass cutoff must be finite.")
    if refractory_s < 0 or min_contact_s < 0 or min_swing_s < 0:
        raise QCFailure("invalid_configuration", "Event timing constraints must be non-negative.")
    if high_threshold_fraction <= 0 or release_threshold_fraction < 0:
        raise QCFailure("invalid_configuration", "Adaptive force-threshold fractions are invalid.")
    dt_values = [b - a for a, b in zip(times, times[1:])]
    dt = _percentile(dt_values, 0.5)
    sample_rate_hz = 1.0 / dt
    filtered = _biquad_lowpass(fz, sample_rate_hz, lowpass_hz)
    q05 = _percentile(filtered, 0.05)
    q95 = _percentile(filtered, 0.95)
    # Bertec exports may use either force polarity.  Treat the tail farther
    # from zero as contact and the opposite tail as the unloaded baseline.
    if abs(q05) > abs(q95):
        signal = tuple(q95 - value for value in filtered)
    else:
        signal = tuple(value - q05 for value in filtered)
    p95 = _percentile(signal, 0.95)
    if not math.isfinite(p95) or p95 <= 0:
        return ()
    high = threshold_n if threshold_n is not None else high_threshold_fraction * p95
    release = (high - hysteresis_n) if hysteresis_n is not None else release_threshold_fraction * p95
    if not (0 <= release < high):
        raise QCFailure("invalid_configuration", "Release threshold must be non-negative and below contact threshold.", {"release_n": release, "threshold_n": high})
    contact_samples = max(1, int(math.ceil(min_contact_s / dt)))
    swing_samples = max(1, int(math.ceil(min_swing_s / dt)))
    events: List[float] = []
    loaded = signal[0] >= high
    above = below = 0
    candidate_index = 0
    last_event = -math.inf
    for i, value in enumerate(signal):
        if loaded:
            if value <= release:
                below += 1
                if below >= swing_samples:
                    loaded = False
                    above = 0
            else:
                below = 0
        else:
            if value >= high:
                if above == 0:
                    candidate_index = i
                above += 1
                if above >= contact_samples:
                    event = times[candidate_index]
                    if event - last_event >= refractory_s:
                        events.append(event)
                        last_event = event
                    loaded = True
                    below = 0
            else:
                above = 0
    return tuple(events)


# Backward-compatible name retained for callers written before the reference
# event was labeled precisely. New code and public output use foot contact.
detect_heel_strikes = detect_foot_contacts


def _interp(times: Sequence[float], values: Sequence[float], target: float) -> float:
    index = bisect.bisect_left(times, target)
    if index <= 0:
        return values[0]
    if index >= len(times):
        return values[-1]
    t0, t1 = times[index - 1], times[index]
    alpha = (target - t0) / (t1 - t0)
    # Phase is circular; interpolate along the shortest arc.
    delta = ((values[index] - values[index - 1] + 0.5) % 1.0) - 0.5
    return (values[index - 1] + alpha * delta) % 1.0


def _circular_difference(a: float, b: float) -> float:
    return ((a - b + 0.5) % 1.0) - 0.5


def _circular_mean_and_resultant(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        raise QCFailure("insufficient_calibration_events", "Circular calibration is empty.")
    sine = sum(math.sin(2.0 * math.pi * value) for value in values)
    cosine = sum(math.cos(2.0 * math.pi * value) for value in values)
    mean = (math.atan2(sine, cosine) / (2.0 * math.pi)) % 1.0
    resultant = math.sqrt(sine * sine + cosine * cosine) / len(values)
    return mean, resultant


def _reference_phase(events: Sequence[float], target: float) -> Optional[float]:
    index = bisect.bisect_right(events, target) - 1
    if index < 0 or index + 1 >= len(events):
        return None
    stride = events[index + 1] - events[index]
    return (target - events[index]) / stride if stride > 0 else None


def _phase_wrap_events(
    times: Sequence[float],
    phases: Sequence[float],
    start: float,
    end: float,
) -> Tuple[float, ...]:
    """Return true unit-cycle wraps, not small backward phase corrections.

    Coupling can make an adaptive oscillator's reported phase move slightly
    backward even while it remains in the same cycle.  Treating every decrease
    as a wrap creates false heel-strike predictions on measured signals.  A
    genuine wrap must cross from the final quarter of one cycle into the first
    quarter of the next.
    """
    events = []
    for i in range(1, len(phases)):
        wrapped = phases[i - 1] >= 0.75 and phases[i] <= 0.25
        if start <= times[i] <= end and wrapped:
            events.append(times[i])
    return tuple(events)


def _match_events(
    reference: Sequence[float],
    predicted: Sequence[float],
    tolerance_s: float = 0.1,
) -> Tuple[Tuple[Tuple[float, float], ...], int, int]:
    """Maximize match count, then minimize total absolute timing error.

    Dynamic programming is cheap at gait-event counts and makes the timing MAE
    independent of an arbitrary greedy tie. Chronological matching is valid for
    one-dimensional ordered event sequences.
    """
    if not math.isfinite(tolerance_s) or tolerance_s < 0:
        raise QCFailure("invalid_configuration", "Event tolerance must be finite and non-negative.")
    refs = tuple(sorted(reference))
    preds = tuple(sorted(predicted))
    # Each state is (match_count, total_error, matched_pairs). A higher count
    # wins; within equal count, lower total error wins deterministically.
    empty: Tuple[int, float, Tuple[Tuple[float, float], ...]] = (0, 0.0, ())
    table = [[empty for _ in range(len(preds) + 1)] for _ in range(len(refs) + 1)]

    def better(left, right):
        if left[0] != right[0]:
            return left if left[0] > right[0] else right
        if not math.isclose(left[1], right[1], rel_tol=0.0, abs_tol=1e-15):
            return left if left[1] < right[1] else right
        return left if left[2] <= right[2] else right

    for i in range(1, len(refs) + 1):
        for j in range(1, len(preds) + 1):
            best = better(table[i - 1][j], table[i][j - 1])
            error = abs(refs[i - 1] - preds[j - 1])
            if error <= tolerance_s:
                prior = table[i - 1][j - 1]
                matched = (
                    prior[0] + 1,
                    prior[1] + error,
                    prior[2] + ((refs[i - 1], preds[j - 1]),),
                )
                best = better(best, matched)
            table[i][j] = best
    matches = table[-1][-1][2]
    return tuple(matches), len(preds) - len(matches), len(refs) - len(matches)


def _event_f1(reference: Sequence[float], predicted: Sequence[float], tolerance_s: float = 0.1) -> float:
    """Maximum-cardinality one-to-one event F1 within a fixed tolerance."""
    matches, false_positives, false_negatives = _match_events(
        reference, predicted, tolerance_s
    )
    true_positives = len(matches)
    denominator = 2 * true_positives + false_positives + false_negatives
    return (2.0 * true_positives / denominator) if denominator else 1.0


def evaluate_trial(
    kinematics: KinematicsSeries,
    force_plate: ForcePlateSeries,
    *,
    side: str = "right",
    calibration_start_s: float = 0.0,
    calibration_s: float = 10.0,
    score_start_s: float = 10.0,
    score_end_s: float = 50.0,
    threshold_n: Optional[float] = None,
    hysteresis_n: Optional[float] = None,
    refractory_s: float = 0.5,
    high_threshold_fraction: float = 0.10,
    release_threshold_fraction: float = 0.05,
    min_contact_s: float = 0.20,
    min_swing_s: float = 0.20,
    lowpass_hz: Optional[float] = 20.0,
    freq_hz0: float = 0.9,
    dc_tau: float = 1.0,
    max_kinematics_gap_s: float = 0.25,
    minimum_calibration_resultant_length: float = 0.5,
) -> TrialResult:
    side = side.casefold()
    if side not in {"left", "right"}:
        raise QCFailure("invalid_configuration", "Side must be 'left' or 'right'.", {"side": side})
    if not all(
        math.isfinite(value)
        for value in (
            calibration_start_s, calibration_s, score_start_s, score_end_s
        )
    ) or not (
        0 <= calibration_start_s < calibration_s <= score_start_s < score_end_s
    ):
        raise QCFailure(
            "invalid_configuration",
            "Expected 0 <= calibration start < calibration end <= score start < score end.",
        )
    if not math.isfinite(freq_hz0) or freq_hz0 <= 0 or not math.isfinite(dc_tau) or dc_tau <= 0:
        raise QCFailure("invalid_configuration", "Estimator frequency and DC time constant must be finite and positive.")
    if not math.isfinite(max_kinematics_gap_s) or max_kinematics_gap_s <= 0:
        raise QCFailure("invalid_configuration", "Maximum kinematics gap must be finite and positive.")
    if (
        not math.isfinite(minimum_calibration_resultant_length)
        or not 0.0 <= minimum_calibration_resultant_length <= 1.0
    ):
        raise QCFailure(
            "invalid_configuration",
            "Minimum calibration resultant length must be within [0, 1].",
        )
    if len(kinematics.time_s) != len(kinematics.knee_flexion_deg) or len(kinematics.time_s) < 2:
        raise QCFailure("insufficient_samples", "Kinematics arrays must have equal length >= 2.")
    if any(b <= a for a, b in zip(kinematics.time_s, kinematics.time_s[1:])):
        raise QCFailure("non_monotonic_time", "Kinematics timestamps must be strictly increasing.")
    kinematics_gaps = [b - a for a, b in zip(kinematics.time_s, kinematics.time_s[1:])]
    largest_gap = max(kinematics_gaps)
    if largest_gap > max_kinematics_gap_s:
        raise QCFailure(
            "kinematics_gap",
            "Kinematics timestamps contain a gap too large for causal oscillator integration.",
            {"largest_gap_s": largest_gap, "maximum_allowed_s": max_kinematics_gap_s},
        )
    overlap_end = min(kinematics.time_s[-1], force_plate.time_s[-1])
    if overlap_end < score_end_s:
        raise QCFailure("insufficient_duration", "Aligned inputs do not cover the frozen scoring window.", {"available_end_s": overlap_end, "required_end_s": score_end_s})

    force = force_plate.right_fz_n if side == "right" else force_plate.left_fz_n
    reference_events = detect_foot_contacts(
        force_plate.time_s, force,
        threshold_n=threshold_n, hysteresis_n=hysteresis_n,
        refractory_s=refractory_s,
        high_threshold_fraction=high_threshold_fraction,
        release_threshold_fraction=release_threshold_fraction,
        min_contact_s=min_contact_s, min_swing_s=min_swing_s,
        lowpass_hz=lowpass_hz,
    )
    calibration_events = tuple(
        event for event in reference_events
        if calibration_start_s <= event < calibration_s
    )
    score_events = tuple(event for event in reference_events if score_start_s <= event <= score_end_s)
    stride_intervals = [
        b - a for a, b in zip(reference_events, reference_events[1:])
        if b >= 0.0 and a <= score_end_s
    ]
    implausible = [interval for interval in stride_intervals if not 0.6 <= interval <= 2.0]
    if implausible:
        raise QCFailure(
            "implausible_stride_interval",
            "Reference heel strikes contain stride intervals outside 0.6-2.0 s.",
            {"count": len(implausible), "minimum_s": min(implausible), "maximum_s": max(implausible)},
        )
    if len(calibration_events) < 3:
        raise QCFailure("insufficient_calibration_events", "Calibration window contains fewer than three foot contacts.", {"count": len(calibration_events)})
    if len(score_events) < 5:
        raise QCFailure("insufficient_score_events", "Scoring window contains fewer than five foot contacts.", {"count": len(score_events)})

    estimator = GaitPhaseEstimator(freq_hz0=freq_hz0, dc_tau=dc_tau)
    phases: List[float] = []
    cadences: List[float] = []
    previous = kinematics.time_s[0]
    for i, (time_s, angle_deg) in enumerate(zip(kinematics.time_s, kinematics.knee_flexion_deg)):
        dt = (time_s - previous) if i else (kinematics.time_s[1] - kinematics.time_s[0])
        phases.append(estimator.update(math.radians(angle_deg), dt))
        cadences.append(estimator.cadence_spm)
        previous = time_s

    calibration_phases = [_interp(kinematics.time_s, phases, event) for event in calibration_events]
    phase_offset, calibration_resultant = _circular_mean_and_resultant(
        calibration_phases
    )
    if calibration_resultant < minimum_calibration_resultant_length:
        raise QCFailure(
            "unstable_phase_calibration",
            "Calibration contact phases are too dispersed to define a stable offset.",
            {
                "resultant_length": calibration_resultant,
                "minimum_required": minimum_calibration_resultant_length,
            },
        )
    aligned_phases = [((phase - phase_offset) % 1.0) for phase in phases]
    score_indices = [i for i, t in enumerate(kinematics.time_s) if score_start_s <= t <= score_end_s]
    phase_errors: List[float] = []
    for i in score_indices:
        reference = _reference_phase(reference_events, kinematics.time_s[i])
        if reference is not None:
            phase_errors.append(_circular_difference(aligned_phases[i], reference))
    if not phase_errors:
        raise QCFailure("insufficient_score_events", "No kinematic samples were bracketed by reference heel strikes.")

    predicted_events = _phase_wrap_events(
        kinematics.time_s, aligned_phases, score_start_s, score_end_s
    )
    if not predicted_events:
        raise QCFailure("no_predicted_events", "Estimator produced no phase-wrap events in the scoring window.")
    matched_events, false_positives, false_negatives = _match_events(
        score_events, predicted_events, 0.1
    )
    if not matched_events:
        raise QCFailure(
            "no_matched_contact_events",
            "No force-calibrated predicted contact matched a reference contact within 100 ms.",
        )
    timing_errors = [abs(predicted - reference) for reference, predicted in matched_events]
    reference_intervals = [b - a for a, b in zip(score_events, score_events[1:])]
    reference_stride = _percentile(reference_intervals, 0.5)
    reference_cadence = 120.0 / reference_stride
    score_cadences = [cadences[i] for i in score_indices]
    estimated_cadence = _percentile(score_cadences, 0.5)
    absolute_phase_errors = [abs(error) for error in phase_errors]
    phase_mae = sum(absolute_phase_errors) / len(absolute_phase_errors)
    phase_rmse = math.sqrt(sum(error * error for error in phase_errors) / len(phase_errors))
    phase_p95 = _percentile(absolute_phase_errors, 0.95)
    timing_mae = sum(timing_errors) / len(timing_errors)

    metrics = {
        "circular_phase_mae_cycles": phase_mae,
        "circular_phase_rmse_cycles": phase_rmse,
        "circular_phase_p95_cycles": phase_p95,
        "calibrated_circular_phase_mae_percent_cycle": 100.0 * phase_mae,
        "calibrated_circular_phase_p95_percent_cycle": 100.0 * phase_p95,
        "force_calibrated_foot_contact_timing_mae_s": timing_mae,
        "force_calibrated_foot_contact_timing_mae_ms": 1000.0 * timing_mae,
        "force_calibrated_foot_contact_event_f1_at_100ms": _event_f1(
            score_events, predicted_events, 0.1
        ),
        "reference_cadence_spm": reference_cadence,
        "estimated_cadence_spm": estimated_cadence,
        "cadence_mae_spm": abs(estimated_cadence - reference_cadence),
        "score_duration_s": score_end_s - score_start_s,
    }
    return TrialResult(
        status="ok",
        protocol_version="custom",
        analysis_plan_version=ANALYSIS_PLAN_VERSION,
        execution_scope="single_trial_diagnostic",
        protocol_compliant=False,
        protocol_deviations=("not_subject_held_out_cohort",),
        side=side,
        sources={"joint_angles_csv": Path(kinematics.source_path).name, "force_plate_csv": Path(force_plate.source_path).name},
        time_sources={"kinematics": kinematics.time_source, "force_plate": force_plate.time_source},
        windows_s={"calibration_start": calibration_start_s, "calibration_end": calibration_s, "score_start": score_start_s, "score_end": score_end_s},
        parameters={
            "freq_hz0": freq_hz0,
            "dc_tau": dc_tau,
            "max_kinematics_gap_s": max_kinematics_gap_s,
            "lowpass_hz": lowpass_hz,
            "threshold_n": threshold_n,
            "hysteresis_n": hysteresis_n,
            "high_threshold_fraction": high_threshold_fraction,
            "release_threshold_fraction": release_threshold_fraction,
            "refractory_s": refractory_s,
            "min_contact_s": min_contact_s,
            "min_swing_s": min_swing_s,
            "minimum_calibration_resultant_length": minimum_calibration_resultant_length,
        },
        sample_counts={"kinematics_total": len(kinematics.time_s), "force_plate_total": len(force_plate.time_s), "kinematics_score": len(score_indices)},
        event_counts={
            "calibration_reference": len(calibration_events),
            "score_reference": len(score_events),
            "score_estimated": len(predicted_events),
            "score_matched": len(matched_events),
            "score_false_positive": false_positives,
            "score_false_negative": false_negatives,
        },
        phase_offset_cycles=phase_offset,
        calibration_resultant_length=calibration_resultant,
        metrics=metrics,
        qc=(),
    )


def evaluate_paths(
    joint_angles_path,
    force_plate_path,
    *,
    sample_rate_kinematics: float = 60.0,
    sample_rate_force: float = 1000.0,
    **kwargs,
) -> TrialResult:
    side = kwargs.get("side", "right")
    kinematics = read_joint_angles_csv(joint_angles_path, sample_rate_hz=sample_rate_kinematics, side=side)
    force_plate = read_force_plate_csv(force_plate_path, sample_rate_hz=sample_rate_force)
    return evaluate_trial(kinematics, force_plate, **kwargs)
