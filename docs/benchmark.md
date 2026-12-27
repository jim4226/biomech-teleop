# Which part of the knee estimate can we trust?

A camera frame arrives every seven IMU samples. How much does an estimator
gain by combining the two measurements? What happens if one disappears,
arrives late, or has an offset?

## First experiment

`python demo/benchmark.py` replays ten synthetic 45-second walks (seeds
20260722 through 20260731) at 0.95 strides per second. A seed changes the
noise and missed frames. All ten use the same underlying motion. The
generator samples IMU rates at 200 Hz and rounds the requested camera period
to seven ticks, or 35 ms. It independently misses about 5% of frames.

Each method starts from the first available noisy camera reading. The
estimator receives only timestamps, rates and observed angles. The scorer
uses the reference separately and excludes times up to and including 4 s.

- **Camera frames** compare the raw pose and each estimate on the same
  timestamps. Every error is measured relative to the true angle.
- **All ticks** score every IMU timestamp, holding the most recent pose
  between frames for the pose-only baseline.
- **Camera gap** withholds poses from 20 s up to 22 s and scores all 400
  ticks. **First second back** scores the next 200 ticks. A missed frame
  can delay the first update after the gap.
- **Late pose** delays the camera signal by one camera period. The methods
  receive it as if it were current. The **gap plus bias** condition adds
  0.02 rad/s to the relative knee rate for the entire walk.

The simple two-sensor baseline integrates adjacent rates with the trapezoid
rule and corrects 10% of the difference to each new pose. The original
`JointKalman` estimates angle and angular rate. Both see exactly the same
observations. For each window we compute RMSE in degrees per walk, then
average those RMSEs with equal weight per seed. Counts compare per-seed
RMSE to six decimal places.

## Follow-up protocol

On normal camera frames the original Kalman estimator beat the simple
baseline on 10 of 10 seeds. During the gap with rate bias it lost on all
10, with mean errors of 4.733° and 2.019° respectively. That result
motivated a separate estimator for angle and a constant rate offset.

We checked the new estimator on the original draws and on **ten fresh
noise draws**, seeds 3001 through 3010, at 1.10 strides per second. The
follow-up used a fixed offset of −0.02 rad/s and an abrupt
switch from +0.02 to −0.02 rad/s at 20 s, both with the same camera gap.
The prior bias is zero with standard deviation 0.05 rad/s. The observation
standard deviations are 3° for pose and 0.05 rad/s for rate. We kept these parameters fixed and compared the methods on every seed.
The [protocol before adding the estimator](https://github.com/jim4226/biomech-teleop/blob/685a2f6bfbc6e84709c34829a58d330164738d68/docs/benchmark.md) states the expected limitation.

## What happened

The bias filter estimated a stable offset well enough to reduce the gap
error to 0.55° for the original runs and 0.39° for the new runs with the
opposite offset. The simple blend won every reversal trial. Its fixed
correction forgets old measurements quickly, whereas the bias filter kept
subtracting the earlier offset even after it changed sign.

The table gives the mean of ten RMSEs in degrees. **Bold** marks the lowest
mean. Wins count the seeds on which the bias filter beat the simple blend.
Pose means raw pose on camera rows, last observation on the other rows.

| Scenario | Interval | Pose | Simple | Kalman | Bias filter | Wins |
|---|---|---:|---:|---:|---:|---:|
| Ordinary | Camera frames | 3.003 | 0.722 | **0.393** | 0.443 | 10/10 |
| Ordinary | All ticks | 4.659 | 0.723 | **0.394** | 0.446 | 10/10 |
| 35 ms late | Camera frames | 6.617 | 1.804 | **0.471** | 0.556 | 10/10 |
| 35 ms late | All ticks | 9.304 | 1.801 | **0.472** | 0.559 | 10/10 |
| Gap | Camera frames | 3.001 | 0.718 | **0.392** | 0.444 | 10/10 |
| Gap | All ticks | 6.715 | 0.716 | **0.397** | 0.455 | 10/10 |
| Gap | During gap | 22.369 | 0.540 | **0.394** | 0.545 | 4/10 |
| Gap | First second back | 4.396 | 0.629 | **0.428** | 0.494 | 8/10 |
| Gap + positive bias | Camera frames | 3.001 | 0.824 | 3.170 | **0.444** | 10/10 |
| Gap + positive bias | All ticks | 6.715 | 0.936 | 3.284 | **0.455** | 10/10 |
| Gap + positive bias | During gap | 22.369 | 2.019 | 4.733 | **0.547** | 10/10 |
| Gap + positive bias | First second back | 4.396 | 1.516 | 4.940 | **0.495** | 10/10 |
| Gap + negative bias | Camera frames | 3.023 | 0.793 | 3.187 | **0.399** | 10/10 |
| Gap + negative bias | All ticks | 6.718 | 0.849 | 3.265 | **0.402** | 10/10 |
| Gap + negative bias | During gap | 20.700 | 1.312 | 4.236 | **0.386** | 9/10 |
| Gap + negative bias | First second back | 4.938 | 1.052 | 4.355 | **0.519** | 7/10 |
| Gap + reversed bias | Camera frames | 3.023 | **0.765** | 2.912 | 2.931 | 0/10 |
| Gap + reversed bias | All ticks | 6.718 | **0.789** | 2.905 | 2.930 | 0/10 |
| Gap + reversed bias | During gap | 20.700 | **0.926** | 2.355 | 2.510 | 0/10 |
| Gap + reversed bias | First second back | 4.938 | **0.815** | 0.840 | 3.896 | 0/10 |

[All per-seed errors and sample counts](knee-scores.csv) · [Estimator equations](math.md#44-optional-angle-and-bias-filter) · [Reproduction tests](../python/tests/test_knee_replay.py)

The [next experiment](recovery.md) tracks recovery for ten seconds after
the camera returns. It compares two restart rules with the original
estimators on fresh seeds. Run it separately with `python demo/recovery.py`.

## Limits

The reference and the synthetic rate come from the same curve. No human
motion recording, camera, actual IMU or robot is involved. This tests the
software under explicit assumptions. It cannot establish accuracy on people.
