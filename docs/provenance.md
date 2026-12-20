# Provenance & scientific boundaries

This project is deliberately explicit about what is real, what is synthetic, and
what is reproduced from the literature — the same standard the rest of my work
holds to. Nothing here is measured from a human subject, and nothing here exposes
any proprietary or clinical pipeline.

## Where the numbers come from

| Element | Source | Treatment |
|---|---|---|
| Demo IMU, pose, and knee-rate streams | [Generator](../demo/synthetic.py) using normative gait curves, Gaussian noise and simulated dropouts | **Synthetic.** The knee, orientation and gait phase plots use seed `20260722`. The separate normative plot shows the reference curves. |
| Normative sagittal gait curves (hip/knee/ankle, mean ± 1 SD) | Perry & Burnfield, *Gait Analysis*, 2nd ed. (SLACK, 2010); Winter, *Biomechanics and Motor Control of Human Movement*, 4th ed. (Wiley, 2009) | **Normative reference**, reproduced as a compact table (`normative_gait.py`). Not subject-specific; any on-screen use credits the sources. |
| Adaptive-frequency oscillator | Righetti, Buchli & Ijspeert, "Dynamic Hebbian learning in adaptive frequency oscillators," *Physica D* 216(2), 2006 | Standard published method, reimplemented from the equations. |
| Multiplicative EKF, DLS IK, complementary Kalman fusion | Standard estimation/robotics techniques (Markley & Crassidis; Nakamura; Kalman) | Clean-room implementations; derivations in `math.md`. |
| Unitree H1 joint limits & arm chain | Joint *limits* follow the travel ranges used in my companion web teleop demo; arm *segment lengths* are approximate round numbers | The segment lengths are **not** the vendor URDF and are labeled approximate in `models/h1.py`. |

## What this is NOT

- **Not measured human data.** There are no recordings of any person. The gait
  signals are synthesized from published population descriptors.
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
