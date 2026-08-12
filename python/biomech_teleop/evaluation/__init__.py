"""Evaluation routines for reproducible public-data benchmarks."""

from .physionet_gait import (
    TrialResult,
    detect_foot_contacts,
    detect_heel_strikes,
    evaluate_paths,
    evaluate_trial,
)
from .physionet_cohort import CohortTrial, discover_cohort, render_cohort_json, run_cohort

__all__ = [
    "CohortTrial",
    "TrialResult",
    "detect_foot_contacts",
    "detect_heel_strikes",
    "discover_cohort",
    "evaluate_paths",
    "evaluate_trial",
    "render_cohort_json",
    "run_cohort",
]
