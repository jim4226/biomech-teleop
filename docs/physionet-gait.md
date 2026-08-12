# PhysioNet real-gait evaluation protocol

## Status and question

This document specifies analysis plan version 1.1.0 and reports its completed
real-data evaluation. The plan was frozen before the full-cohort run, but it was
**not externally preregistered**. The public, non-identifying
[aggregate result](../benchmarks/physionet_gait/results_v1.1.0.json) reports the
frozen 54-participant, 162-trial cohort.

The scientific question is intentionally limited: can the existing causal
adaptive-frequency oscillator recover cadence and force-plate-calibrated gait
phase from Xsens right-knee flexion in participants it has not seen?

This is the dataset-method match supported by the released signals. It does not
validate the orientation MEKF, because the release does not document the raw
gravity-containing accelerometer plus sensor-gyro stream expected by that
filter. It does not validate markerless-pose/IMU fusion, because there is no
independent markerless-pose recording.

### Development inspection and version 1.1 amendment

Before the full-cohort plan was frozen, ten trials were inspected for schema,
duration, event, calibration, and single-trial diagnostic behavior:

```text
S1_0.5    S1_0.75    S1_1
S10_0.5   S10_0.75   S10_1
S35_0.75
S59_0.5   S59_0.75   S59_1
```

No fold-level parameter selection or full-cohort aggregate was run before the
plan was frozen. The inspection led to a disclosed version 1.1 amendment: use
the exact Xsens frame and channel schema, call vertical-force events foot
contacts rather than anatomical heel-first events, use deterministic one-to-one
event matching, reject unstable circular calibration, and end scoring at 50
seconds so all 162 paired trials cover the same window. These choices were fixed
before the full-cohort run.

## Dataset and scope

The benchmark uses version 1.0.0 of Katmah et al.'s PhysioNet dataset, published
April 30, 2026. It contains 59 healthy adults (22 male, 37 female; age
24 +/- 5 years) walking for one recorded steady-state minute at 0.5, 0.75, and
1.0 m/s. The release combines 300-Hz EEG, 12-channel EMG features, 60-Hz Xsens
IMU outputs, and 1000-Hz bilateral force plates.

Analysis plan 1.1.0 uses only IMU and force-plate data:

- `IMU_S[subject]_[speed]` folders provide derived full-body outputs. The input
  is the exact `Right Knee Flexion/Extension` channel in
  `Joint_Angles_ZXY.csv`.
- `FP_S[subject]_[speed].csv` provides the reference vertical forces on named
  channels `1:Fz` and `2:Fz`.

EEG is deferred because ambulatory EEG requires a separate motion-artifact and
claims protocol. EMG is deferred because the released CSVs contain
mean-absolute-value features in volts, not raw EMG; a reviewed sample's
timestamps imply approximately 16.05 Hz, and the release does not state a
global EMG rate.

## Cohort and frozen splits

Requiring paired IMU and force-plate recordings at all three speeds excludes:

| Subject | Reason |
|---|---|
| S2 | IMU missing at 0.75 and 1.0 m/s |
| S3 | IMU and force plate missing at 0.75 and 1.0 m/s |
| S8 | Force plate missing at 0.75 m/s |
| S24 | IMU missing at all speeds |
| S45 | Force plate missing at 1.0 m/s |

The balanced cohort therefore contains 54 participants and 162 trials. The five
outer folds in `benchmarks/physionet_gait/splits_v1.json` were frozen before the
full-cohort run. Every speed for a participant remains in the same fold.

For each outer fold:

1. Hold that fold out in full.
2. On the other four folds, select `freq_hz0` from 0.7, 0.9, and 1.1 Hz and
   `dc_tau` from 0.5, 1.0, and 2.0 seconds.
3. Minimize participant-macro cadence MAE; use participant-macro calibrated
   circular phase MAE only as a tie-breaker.
4. Apply the selected configuration once to the untouched outer fold.

No participant, trial, window, or calibration sample from an outer test fold
may influence that fold's hyperparameter choice.

A parameter pair is selectable only on the common set of passing training
trials. A parameter-specific failure disqualifies that pair instead of allowing
it to improve by dropping a difficult trial. No comparison baseline is claimed
in version 1.1.0.

## Loading and schema checks

### IMU

The 3.7-GB `IMU.tar.gz` archive contains 170 trial folders with 18 CSV files
each. The loader discovers the normalized `Joint_Angles_ZXY.csv` filename and
requires the exact normalized headers `Frame` and
`Right Knee Flexion/Extension`. It fails rather than guessing if either is
missing or ambiguous. Angles are converted from degrees to radians before they
enter `GaitPhaseEstimator`.

`Frame` is the authoritative Xsens sample clock. Values must be finite integers
and strictly increasing; time is `(Frame - first Frame) / 60`. Frame gaps are
preserved in that clock rather than compressed away. A repeated or reordered
frame is rejected by the loader, and the evaluator rejects any preserved
kinematic time gap greater than 0.25 seconds.

### Force plate

The actual CSV schema has 22 named columns--11 prefixed `1:` and 11 prefixed
`2:`:

```text
Timestamp, Sync, Aux, Fx, Fy, Fz, Mx, My, Mz, COPx, COPy
```

This conflicts with a bundled README that describes 12 columns. The file header
is authoritative: select `1:Fz` and `2:Fz` by exact name and never rely on
position.

A reviewed sample shows zero-valued `Timestamp`, `Sync`, and `Aux` fields. For
every file, test timestamp monotonicity and consistency with 1000 Hz. If that
test fails, construct time as `sample_index / 1000` and record the fallback. Do
not fabricate timestamps from an invalid field.

Dataset documentation maps the `1:` channel group to the left plate and `2:` to
the right plate. The loader therefore uses exact `1:Fz` and `2:Fz` names; it
does not infer side from the observed waveform.

### Pre-analysis QC

A trial passes schema QC only when:

- the exact required named channels are unique and finite;
- both modalities cover the required interval through second 50;
- Xsens `Frame` values are integers and strictly increasing, with no implied
  kinematic gap greater than 0.25 seconds;
- at least five right foot contacts occur in the scored interval;
- retained stride intervals fall between 0.6 and 2.0 seconds;
- calibration contains at least three contacts and has circular resultant
  length `R >= 0.5`;
- every fallback, missing file, and exclusion is recorded.

Exclusions must be reported, never silently dropped.

## Reference foot-contact events

For each plate independently:

1. Apply a forward-reverse, second-order Butterworth low-pass at 20 Hz.
2. Infer force polarity from the dominant force tail.
3. Let `load` be its 95th percentile.
4. Take the first upward crossing of `0.10 * load` as a candidate foot-contact
   onset, and retain its original timestamp only if contact persists for at
   least 0.20 seconds.
5. Require force to remain below `0.05 * load` for at least 0.20 seconds before
   the next contact can begin.
6. Enforce a 0.50-second refractory interval between retained contacts.

Vertical ground-reaction force establishes foot contact, not anatomical
heel-first contact; public text and metric names therefore use **foot contact**.
Right-stride phase is zero at one right contact and increases linearly to one at
the next. Reference cadence is 120 divided by the median right-contact stride
interval in seconds.

## Manual synchronization and calibration

The release states that EEG, EMG, and IMU received a trigger, while Bertec
recording was initiated manually at approximately the same time. Force data are
therefore near-synchronous, not hardware-synchronized.

The estimator also has an arbitrary phase origin. The plan handles both constant
offsets with a declared calibration interval:

1. Run the estimator causally from trial start.
2. Let seconds 0-5 serve only as estimator warm-up.
3. Use right foot contacts from seconds 5-10 to calculate the circular mean of
   estimated phase.
4. Require circular resultant length `R >= 0.5`; otherwise fail the trial as
   `unstable_phase_calibration`.
5. Subtract that one fixed phase offset for the remainder of the trial.
6. Score only seconds 10-50.

`R` is the length of the mean unit phase vector. It approaches one when contact
phases agree and zero when they cancel; the 0.5 threshold prevents a dispersed
calibration window from producing an arbitrary-looking offset. This threshold
was added transparently during the pre-full-cohort version 1.1 amendment after
calibration diagnostics, not after observing a cohort result.

No offset fitting, temporal warping, drift correction, or scored-window
alignment is allowed on seconds 10-50. Phase, predicted-contact timing, and
predicted-contact F1 all depend on the force-derived calibration and must be
labeled **force-calibrated**. Cadence is reported separately because it is
insensitive to a constant inter-device start offset.

## Metrics and aggregation

The primary metric is cadence MAE in steps/minute. Secondary metrics are:

- calibrated circular phase MAE, expressed as percent gait cycle;
- 95th-percentile calibrated circular phase error;
- force-calibrated foot-contact timing MAE in milliseconds;
- force-calibrated foot-contact event F1 with a 100-ms tolerance;
- trial QC pass rate.

Circular error is:

```text
abs(((estimated_phase - reference_phase + 0.5) mod 1) - 0.5)
```

For performance metrics, average passing trials within each participant first,
then form a participant-macro summary across the held-out participants; the
per-speed summaries use the one trial at that speed for each contributing
participant. The reported phase-P95 estimand is specifically the
**participant-macro mean of trial-level 95th-percentile absolute circular phase
error**. It is not a 95th percentile pooled across samples, trials, or
participants.

Performance metrics are available-case estimates conditional on a trial
passing the declared QC. A participant can therefore contribute performance at
the speeds that pass. In contrast, the QC estimand retains every one of the 162
expected participant-speed trials in its denominator. This distinction is
reported overall and separately for every speed; it does not assume that QC
failures are random.

Confidence intervals use 10,000 percentile-bootstrap resamples with
participant--not window or trial--as the resampling unit, with fixed seed 4226.
The intervals are marginal over the resampled participant mix but conditional
on the frozen folds and the parameters already selected within those folds;
hyperparameter selection is not repeated inside each bootstrap resample.
Intervals are descriptive, and the prespecified decisions use point estimates.
At 1.0 m/s, resampling a fixed sample in which all 54 trials passed QC produces
a degenerate [100%, 100%] percentile interval. That boundary result does not
imply zero population uncertainty.

Contact events use deterministic one-to-one matching within 100 ms. The matcher
first maximizes cardinality and then, among maximum-cardinality matchings,
minimizes total absolute timing error. F1 counts unmatched reference and
predicted events; timing MAE uses the same matched pairs. A trial with no matched
contact is an explicit QC failure.

## Prespecified decision thresholds

The targets were assessed on the frozen-run point estimates; confidence
intervals are descriptive rather than part of the pass rule.

| Outcome | Prespecified target | Observed point estimate | Assessment |
|---|---:|---:|---|
| Cadence MAE | < 5 steps/min | 1.090 steps/min | Pass |
| Calibrated circular phase MAE | < 10% gait cycle | 4.339% gait cycle | Pass |
| Trial QC pass rate | >= 90% | 158/162 = 97.53% | Pass |

The predeclared contingency was to report cadence alone with the
synchronization/phase limitation if cadence passed but calibrated phase did not,
and to stop performance claims for a QC rate below 90%. Neither contingency was
triggered.

## Privacy, licensing, and claims boundary

The dataset is open under CC BY 4.0, but raw data are not vendored here.
`Dataset/subject-info.csv` is specifically excluded because the published file
contains exact dates of birth despite the dataset's general anonymization
statement. Participant IDs needed for grouping are parsed from sensor filenames;
no demographic row is needed or cached.

Only aggregate metrics, aggregate QC counts, confidence intervals, and
non-identifying figures should be published. Participant-level metrics and
waveforms remain local; exact demographic rows and credentials must never enter
the repository. This healthy-young-adult engineering evaluation cannot
establish safety, diagnostic validity, patient performance, rehabilitation
benefit, or clinical readiness.

Before evaluation, a compliant cohort run verifies that:

- the downloaded official checksum manifest matches its pinned hash;
- `IMU.tar.gz` matches the official manifest and pinned archive hash;
- every extracted cohort joint-angle file matches its corresponding member in
  the verified archive;
- every cohort force-plate CSV matches the official manifest.

The analysis config, split assignments, dataset provenance manifest, evaluator,
estimator, and cohort runner are also represented in the run's integrity record.
An input-integrity failure stops metric production.

See `THIRD_PARTY_DATA.md` and `docs/provenance.md` for source and attribution
details.

## Results

The frozen evaluation completed across all 54 healthy adults and 162 expected
trials. The public artifact is
[`results_v1.1.0.json`](../benchmarks/physionet_gait/results_v1.1.0.json).
Values below are point estimate [participant-bootstrap 95% CI].

| Speed | Contributing participants / passing trials | Cadence MAE (steps/min) | Calibrated phase MAE (% cycle) | Participant-macro trial phase P95 (% cycle) | Force-calibrated contact timing MAE (ms) | Force-calibrated contact F1 at 100 ms |
|---|---:|---:|---:|---:|---:|---:|
| Overall | 54 / 158 | 1.090 [0.992, 1.187] | 4.339 [4.051, 4.701] | 9.659 [9.066, 10.367] | 24.68 [22.63, 27.01] | 0.969 [0.940, 0.989] |
| 0.5 m/s | 51 / 51 | 0.981 [0.824, 1.142] | 4.821 [4.461, 5.245] | 11.152 [10.348, 12.082] | 31.26 [28.34, 34.36] | 0.950 [0.911, 0.980] |
| 0.75 m/s | 53 / 53 | 1.146 [1.032, 1.260] | 4.226 [3.874, 4.648] | 9.282 [8.585, 10.094] | 24.62 [21.67, 27.85] | 0.974 [0.945, 0.995] |
| 1.0 m/s | 54 / 54 | 1.110 [1.007, 1.210] | 4.010 [3.687, 4.421] | 8.653 [7.974, 9.471] | 18.61 [16.47, 21.11] | 0.980 [0.953, 0.998] |

The phase-P95 column has the participant-macro definition given above; it is
not a pooled-sample percentile. Performance cells are available-case and
conditional on QC, which is why the per-speed contributing counts differ.

| Speed | QC passed / expected | QC rate [95% CI] | Aggregate failure counts |
|---|---:|---:|---|
| Overall | 158 / 162 | 97.53% [95.06%, 99.38%] | 3 implausible stride intervals; 1 insufficient calibration events |
| 0.5 m/s | 51 / 54 | 94.44% [87.04%, 100%] | 2 implausible stride intervals; 1 insufficient calibration events |
| 0.75 m/s | 53 / 54 | 98.15% [94.44%, 100%] | 1 implausible stride interval |
| 1.0 m/s | 54 / 54 | 100% [100%, 100%] | None; see the fixed-sample boundary warning above |

The artifact's `completed_with_four_qc_failures` run status records these four
explicit QC exclusions; it does **not** denote a target failure. All three
prespecified point-estimate targets passed. Integrity checks covered the
official manifest, one IMU archive, 162 extracted joint-angle files, and 162
force-plate files (325 verified files total).

Held-out fold selection chose `freq_hz0 = 0.7` Hz in all five folds, but the
selected `dc_tau` was not universal: fold 0 selected 0.5 seconds and folds 1-4
selected 2.0 seconds. The frozen `manifest_v1.json` retains its historical
pre-run `results_status` as part of the plan-freeze record; the public result
artifact is the post-run status and metric record. No participant- or
trial-level metric artifact is published.
