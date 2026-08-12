# Provenance & scientific boundaries

This project is deliberately explicit about what is real, what is synthetic, and
what is reproduced from the literature — the same standard the rest of my work
holds to. No measured human-subject recording is stored in this repository, and
nothing here exposes any proprietary or clinical pipeline. The core demo is
synthetic; the optional PhysioNet benchmark is a protocol for data obtained
separately under its source license.

## Where the numbers come from

| Element | Source | Treatment |
|---|---|---|
| Demo IMU, pose, and knee-rate streams | Generated in `demo/synthetic.py` from normative gait curves + additive Gaussian noise, fixed seed | **Synthetic.** Deterministic; not a sensor recording. Every figure is labeled "SYNTHETIC". |
| Normative sagittal gait curves (hip/knee/ankle, mean ± 1 SD) | Perry & Burnfield, *Gait Analysis*, 2nd ed. (SLACK, 2010); Winter, *Biomechanics and Motor Control of Human Movement*, 4th ed. (Wiley, 2009) | **Normative reference**, reproduced as a compact table (`normative_gait.py`). Not subject-specific; any on-screen use credits the sources. |
| Adaptive-frequency oscillator | Righetti, Buchli & Ijspeert, "Dynamic Hebbian learning in adaptive frequency oscillators," *Physica D* 216(2), 2006 | Standard published method, reimplemented from the equations. |
| Multiplicative EKF, DLS IK, complementary Kalman fusion | Standard estimation/robotics techniques (Markley & Crassidis; Nakamura; Kalman) | Clean-room implementations; derivations in `math.md`. |
| Unitree H1 joint limits & arm chain | Joint *limits* follow the travel ranges used in my companion web teleop demo; arm *segment lengths* are approximate round numbers | The segment lengths are **not** the vendor URDF and are labeled approximate in `models/h1.py`. |
| Optional PhysioNet gait benchmark | *A multimodal gait dataset of brain activity, muscle activity, kinematics and ground forces in young adults*, PhysioNet v1.0.0, DOI [10.13026/r0ea-7161](https://doi.org/10.13026/r0ea-7161), CC BY 4.0 | External data are not bundled. Analysis plan 1.1.0 uses the exact Xsens `Frame` and `Right Knee Flexion/Extension` columns plus Bertec `1:Fz` and `2:Fz` from a 54-subject cohort. Ten disclosed trials informed schema/diagnostic preflight before the frozen run; the aggregate evaluation is complete. |

## What this is NOT

- **No bundled measured human data.** The core gait demo is synthesized from
  published population descriptors. Optional benchmark inputs must be downloaded
  separately from PhysioNet and remain subject to its license and data-handling
  requirements.
- **Not a clinical device.** The goniometry math computes joint angles from
  landmarks and reports a repeatability figure; it is a demonstration of the
  measurement primitive, not a validated diagnostic instrument.
- **Not a proprietary pipeline.** This repository contains none of the internals
  of any lab or product pipeline. It is a from-scratch library of standard
  estimators.
- **Not a digital twin.** The retargeting maps one frame of human pose to a
  robot's joint space; it makes no claim to reconstruct a specific person.

## Relationship to my research

The problems this library solves — recovering joint angles from markerless pose,
fusing them with inertial signals, and reading gait from the result — are the
same primitives behind my peer-reviewed and in-progress biomechanics work
(knee proprioception and repetitive-task ergonomics; markerless pose estimation).
This is the openly-shareable, hardware-free slice of that problem space: the
estimators, written cleanly and tested, with no data or IP attached.

## Optional PhysioNet benchmark boundary

The prespecified benchmark evaluates only gait-phase and cadence estimation from
Xsens knee joint-angle input against vertical-GRF foot-contact onsets. The plan
was frozen before the full-cohort run but was not externally preregistered. Ten
trials (`S1_0.5`, `S1_0.75`, `S1_1`, `S10_0.5`, `S10_0.75`, `S10_1`,
`S35_0.75`, `S59_0.5`, `S59_0.75`, and `S59_1`) were inspected for schema,
duration, event, calibration, and single-trial diagnostics before version 1.1.0
was frozen; no fold selection or full-cohort aggregate was run before that
freeze.

The completed run passed QC on 158 of 162 expected trials (97.53%) and met all
three prespecified point-estimate targets: cadence MAE 1.090 steps/min,
force-calibrated circular phase MAE 4.339% gait cycle, and QC rate at least 90%.
Performance metrics are available-case and conditional on trial QC; the QC
rate retains the full denominator. The non-identifying
[`results_v1.1.0.json`](../benchmarks/physionet_gait/results_v1.1.0.json) is the
public aggregate record.

The analysis calibrates phase on seconds 5-10, rejects dispersed calibration
events when circular resultant length is below 0.5, and scores seconds 10-50.
The resultant measures phase concentration; the disclosed threshold prevents a
scattered calibration from defining an arbitrary offset. Phase, contact timing,
and contact F1 are therefore force-calibrated, not hardware-synchronized or
calibration-free. Timing and F1 use the same one-to-one matches, maximizing
matched contacts before minimizing total absolute timing error. The benchmark
does not validate the MEKF, markerless-pose fusion, retargeting, ROS integration,
clinical performance, or performance in a patient population. The source
cohort contains healthy adults only.

`subject-info.csv` is intentionally excluded because the public source file
contains exact dates of birth. Do not copy, cache, log, package, or commit it. See
[`docs/physionet-gait.md`](physionet-gait.md) and
[`THIRD_PARTY_DATA.md`](../THIRD_PARTY_DATA.md) for the frozen analysis plan and
full data-safety rules. The completed compliant run verified the official
checksum manifest, IMU archive, 162 extracted cohort joint files against the
archive, and all 162 cohort force-plate files before evaluation. The public
artifact contains aggregate results only; participant- and trial-level metrics
remain local. The frozen dataset manifest's historical `results_status` records
the pre-run freeze state rather than the current evaluation status.
