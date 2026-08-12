# PhysioNet real-gait benchmark

This benchmark is a prespecified, subject-held-out evaluation of the existing
`GaitPhaseEstimator` on measured human walking data. It asks one deliberately
narrow question:

> How accurately can a causal adaptive oscillator estimate cadence and
> force-plate-calibrated gait phase from Xsens right-knee flexion across unseen
> participants and three treadmill speeds?

**Status: the frozen full-cohort evaluation is complete.** Analysis plan 1.1.0
was frozen before that run, but it was not externally preregistered. The public
[`results_v1.1.0.json`](results_v1.1.0.json) contains the non-identifying
aggregate result; participant- and trial-level metrics remain local.

The preflight trials were `S1_0.5`, `S1_0.75`, `S1_1`, `S10_0.5`, `S10_0.75`,
`S10_1`, `S35_0.75`, `S59_0.5`, `S59_0.75`, and `S59_1`. No fold-level
parameter selection or full-cohort aggregate was run on them before the plan
was frozen.

## Why this is the right first real-data test

The public dataset contains derived IMU joint kinematics and bilateral force
plates, which can directly test the repository's causal gait estimator. It does
not contain an independent markerless-pose stream, and the release does not
document the raw gravity-containing accelerometer plus sensor-gyro pair needed
to validate the orientation MEKF. Accordingly, this benchmark does not claim to
validate the full teleoperation stack.

The protocol intentionally excludes EEG and EMG from version 1. EEG is
motion-artifact-prone during walking, while the released EMG files contain
low-rate mean-absolute-value features rather than raw EMG.

## Frozen design

- Dataset: PhysioNet, *A multimodal gait dataset of brain activity, muscle
  activity, kinematics and ground forces in young adults*, version 1.0.0.
- Inputs: the exact Xsens `Frame` and `Right Knee Flexion/Extension` columns from
  the `Joint_Angles_ZXY.csv` export. Time is `(Frame - first Frame) / 60`.
- Reference: vertical-GRF foot-contact onsets and stride intervals derived from
  named force-plate channels `1:Fz` and `2:Fz` at 1000 Hz. Vertical force does
  not establish anatomical heel-first contact.
- Cohort: 54 participants with paired IMU and force-plate recordings at all
  three speeds, for 162 trials.
- Evaluation: frozen five-fold subject-held-out cross-validation. All speeds
  from one participant remain in the same fold.
- Calibration: seconds 5-10 establish one force-derived circular phase offset
  per trial. Calibration fails when resultant length is below 0.5, preventing
  dispersed contact phases from defining an arbitrary offset; only seconds
  10-50 are scored. This guard is part of the disclosed version 1.1 amendment.
- Primary metric: participant-macro cadence MAE in steps/minute.
- Secondary metrics: calibrated circular phase MAE, 95th-percentile circular
  error, force-calibrated foot-contact timing MAE, force-calibrated event F1
  within 100 ms, and QC pass rate. Event matching first maximizes the number of
  one-to-one matches and then minimizes total absolute timing error.

Analysis plan 1.1.0 claims no comparison baseline.

Exact settings are machine-readable in [`config.json`](config.json), official
file facts and exclusions in [`manifest_v1.json`](manifest_v1.json), and frozen
participant assignments in [`splits_v1.json`](splits_v1.json). The full
protocol is documented in [`docs/physionet-gait.md`](../../docs/physionet-gait.md).

## Aggregate result and prespecified targets

Targets were assessed on point estimates; participant-bootstrap 95% confidence
intervals are descriptive.

| Outcome | Result [95% CI] | Prespecified target | Assessment |
|---|---:|---:|---|
| Cadence MAE | 1.090 [0.992, 1.187] steps/min | < 5 | Pass |
| Calibrated circular phase MAE | 4.339 [4.051, 4.701]% cycle | < 10% | Pass |
| Trial QC pass rate | 158/162 = 97.53% [95.06%, 99.38%] | >= 90% | Pass |

The optional force-calibrated event results were 24.68 ms contact-timing MAE
and 0.969 F1 at 100 ms. Four trials failed aggregate QC: three for implausible
stride intervals and one for insufficient calibration events. The artifact's
`completed_with_four_qc_failures` status records those explicit QC exclusions,
not a target failure. Performance metrics are available-case and conditional on
QC; QC retains all 162 expected trials in its denominator. Detailed per-speed
results and uncertainty semantics are in the
[full protocol](../../docs/physionet-gait.md).

## Data handling

Raw PhysioNet files are never committed to this repository. Keep them in an
ignored local data directory. The completed compliant run verified the pinned
official `SHA256SUMS.txt`, `IMU.tar.gz`, all 162 extracted cohort joint files
against their archive members, and all 162 cohort force-plate files. In
particular, do not copy `Dataset/subject-info.csv`: the
published file includes exact dates of birth despite the landing page's general
anonymization statement. The benchmark derives participant IDs from filenames
and does not require demographic metadata.

The force-plate export also needs defensive parsing:

- actual files contain 22 named columns--11 per plate--not the 12 columns stated
  in one bundled README;
- select channels by name, never by position;
- require integer, strictly increasing Xsens `Frame` values, preserve frame
  gaps in time, and reject an implied kinematic gap greater than 0.25 seconds;
- use a monotonic timestamp when available, otherwise construct time as
  `sample_index / 1000`;
- the force plate was manually started near the triggered EEG/EMG/IMU systems,
  so phase, contact timing, and event F1 must be described as force-calibrated
  rather than hardware-synchronized.

Only aggregate results, aggregate QC counts, confidence intervals, and
non-identifying figures are public. Participant-level metrics and sensor data
remain local. The frozen `manifest_v1.json` retains its historical pre-run
`results_status` as part of the freeze record; `results_v1.1.0.json` records the
completed evaluation.

See [`THIRD_PARTY_DATA.md`](../../THIRD_PARTY_DATA.md) for licensing, citation,
integrity, and privacy boundaries.

Run from the repository root of a source checkout and pass the pinned plan
explicitly. `--config` is required; the package does not embed a second copy of
the analysis artifacts:

```bash
PYTHONPATH=python python -m biomech_teleop.cli.physionet_cohort \
  /path/to/download \
  --config "$PWD/benchmarks/physionet_gait/config.json" \
  --checksums /path/to/download/SHA256SUMS.txt \
  --output /path/to/private-results/cohort.json
```
