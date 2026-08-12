# Third-party data

The repository contains no third-party human-subject recording. It includes an
optional, prespecified analysis plan and a non-identifying aggregate result for
evaluating the gait estimator against a public PhysioNet dataset that users
download and store outside version control. The plan was frozen before the
full-cohort run, but it was not externally preregistered.

## PhysioNet multimodal gait dataset

- **Title:** *A multimodal gait dataset of brain activity, muscle activity,
  kinematics and ground forces in young adults*
- **Authors:** Rateb Katmah, Aamna AlShehhi, Doua Kosaji, Nour Al-Rahmani,
  Muhammad Abdullah, Abdul Aziz Vaqar Hulleck, and Kinda Khalaf
- **Version:** 1.0.0, published April 30, 2026
- **DOI:** https://doi.org/10.13026/r0ea-7161
- **Landing page:** https://physionet.org/content/multimodal-gait-dataset/1.0.0/
- **Files:** https://physionet.org/files/multimodal-gait-dataset/1.0.0/
- **Access:** open; no PhysioNet credential is required for this release
- **File license:** Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/

Dataset citation:

> Katmah, R., AlShehhi, A., Kosaji, D., Al-Rahmani, N., Abdullah, M., Hulleck,
> A. A. V., & Khalaf, K. (2026). *A multimodal gait dataset of brain activity,
> muscle activity, kinematics and ground forces in young adults* (version
> 1.0.0). PhysioNet. https://doi.org/10.13026/r0ea-7161

The dataset page also asks users to include the current standard PhysioNet
platform citation shown there.

## What analysis plan 1.1.0 uses

**Status: the frozen full-cohort evaluation is complete.** The public
[aggregate result](benchmarks/physionet_gait/results_v1.1.0.json) covers 54
healthy adults and 162 expected trials. It reports 158 QC passes and four
explicit QC failures; all three prespecified point-estimate targets passed.
Performance estimates use the 158 passing trials and are therefore
available-case, conditional on trial QC. The QC rate retains all 162 trials in
its denominator.

Ten named trials were inspected during schema and diagnostic preflight before
the run. They were not used for fold-level parameter selection or a
full-cohort aggregate before analysis plan 1.1.0 was frozen.

The disclosed preflight trials are `S1_0.5`, `S1_0.75`, `S1_1`, `S10_0.5`,
`S10_0.75`, `S10_1`, `S35_0.75`, `S59_0.5`, `S59_0.75`, and `S59_1`. Findings
from those checks motivated the transparent version 1.1 amendment: exact Xsens
frame/header handling, vertical-GRF foot-contact terminology, one-to-one event
matching, a circular calibration-concentration requirement of `R >= 0.5`, and a
scoring end that every paired trial covers. `R` near one means the calibration
contact phases agree; the threshold prevents dispersed phases from defining an
arbitrary offset.

Only the following user-downloaded files are in scope:

- `Dataset/IMU_Data/IMU.tar.gz`, containing the 60-Hz Xsens-derived joint
  kinematics, including the exact `Frame` and `Right Knee Flexion/Extension`
  columns used by the analysis;
- paired `Dataset/FP_Data/FP_S[subject]_[speed].csv` files, containing 1000-Hz
  bilateral force-plate signals;
- PhysioNet's `SHA256SUMS.txt`, used solely for integrity verification.

The official SHA-256 for `Dataset/IMU_Data/IMU.tar.gz` in version 1.0.0 is:

```text
70ebdfee244c78c5726ec99be7864b99629c0b1eb02a66a558a625fd095b06b2
```

The completed protocol-compliant run verified all of the following before
producing any metric; subsequent reproductions enforce the same checks:

- the downloaded `SHA256SUMS.txt` matches the pinned official-manifest hash;
- `IMU.tar.gz` matches both that manifest and the pinned archive hash;
- every extracted cohort `Joint_Angles_ZXY.csv` matches its corresponding bytes
  inside the verified archive;
- every cohort force-plate CSV matches its official checksum.

Extract tar archives with path-traversal protection. A missing or mismatched
integrity input makes the run non-compliant and stops evaluation.

## Data that must not enter this repository

Do not commit or rehost:

- any raw EEG, EMG, IMU, force-plate, EDF, CSV, ZIP, or tar archive;
- `Dataset/subject-info.csv` or a transformed copy of it;
- participant-level waveforms or demographic rows;
- PhysioNet cookies, credentials, tokens, or local data paths.

The published `subject-info.csv` contains exact dates of birth. Although the
release is open and the landing page generally describes it as anonymized, this
benchmark does not need that metadata. Subject IDs are parsed from filenames,
and force thresholds are estimated from each force signal rather than body
weight. No derivative containing DOB or exact anthropometrics should be cached
or published.

Continuous integration must use synthetic fixtures only. Public outputs are
limited to aggregate metrics, aggregate QC counts, confidence intervals, the
already-public fold plan, configuration, and non-identifying summary figures.
Participant-level metric artifacts and waveforms remain local.

## Licensing boundary

Repository code remains under the repository's MIT license. The external data
remain under CC BY 4.0 and are not relicensed by this project. Any redistributed
data or data-derived material must retain the required attribution and identify
changes. The safest default for this project is not to redistribute raw or
participant-level data at all.

## Scientific boundary

The participants were healthy adults, not a clinical cohort. The completed
evaluation provides engineering evidence about cadence and
force-calibrated gait-phase estimation under analysis plan 1.1.0, conditional
on the stated cohort, protocol, and QC. Phase, foot-contact timing, and
foot-contact F1 all use a force-derived phase calibration; none is
hardware-synchronized or calibration-free. Timing and F1 share deterministic
one-to-one matching that first maximizes matched contacts, then minimizes total
absolute timing error. The data cannot support claims about diagnosis,
treatment, patient safety, rehabilitation efficacy, clinical deployment, or
validation of the full teleoperation stack.
