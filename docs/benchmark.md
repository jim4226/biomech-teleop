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

- **Camera frames** compare each estimate to the raw pose value at the
  same timestamps. Every error is measured relative to the true angle.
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

We will check the new estimator on the original draws and on **ten fresh
noise draws**, seeds 3001 through 3010, at 1.10 strides per second. The
follow-up checks a constant negative offset of 0.02 rad/s and an abrupt
switch from +0.02 to −0.02 rad/s at 20 s, both with the same camera gap.
The prior bias is zero with standard deviation 0.05 rad/s. The observation
standard deviations are 3° for pose and 0.05 rad/s for rate. Keep these
parameters fixed, publish every seed and retain the original filter as
a comparator. A constant-offset estimator should struggle when the bias
changes abruptly.

The reference and the synthetic rate come from the same curve. No human
motion recording, camera, actual IMU or robot is involved. This tests the
software under explicit assumptions. It cannot establish accuracy on people.
