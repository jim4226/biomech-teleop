# Can the filter recover when the camera returns?

This is the protocol for a separate, opt-in experiment based on commit
`05066d7`. It is fixed before scoring the new seeds. The earlier
[six conditions](benchmark.md) remain a separate benchmark. No human
recordings, devices, robot control or learned models are involved.

## Hypothesis

An offset reversal during a camera outage can look exactly like motion.
The constant-offset filter keeps extrapolating with its old estimate.
After the camera returns, several large angle residuals in the same
direction may justify forgetting that estimate. The test asks how much
this helps **after** the outage and how often it hurts on quiet runs.
There is no prediction of better accuracy during the outage itself.

## Estimator frozen for this test

Start a standard `RateBiasFilter` on the first observed angle. Keep its
existing defaults of 3° pose noise, 0.05 rad/s interval rate noise and
0.05 rad/s initial bias uncertainty. Use the same trapezoidal rate input
as the fixed-offset filter. No estimator receives the reference, scenario,
seed, cadence, timing of a switch or schedule of missing poses.

1. At each subsequent valid camera reading, **before** the usual update,
   compute the signed innovation divided by its predicted standard
   deviation, `z = (pose - angle) / sqrt(P_angle,angle + R_pose)`.
2. Group these values into disjoint blocks of eight observed poses. A
   missing frame contributes nothing. Keep any partial block across gaps.
3. Run a second, temporary filter from the first pose of each block,
   using exactly that pose to initialize it and updating from the next
   seven observations. Predict both filters on every intervening IMU tick.
4. On the eighth pose, replace the original state and covariance with the
   temporary filter's posterior if `abs(sum(z)) / sqrt(8) >= 3.5`. Otherwise
   retain the original posterior. Clear the block in both cases. Never
   revise earlier outputs or process an angle twice in the same filter.

Eight observations span about a quarter second at this camera rate. Under
independent standard Gaussian innovations, the two-sided threshold would
trigger on roughly 0.047% of blocks. Realized rates here may differ because
successive trapezoidal rate averages share samples. The block test is a
heuristic inspired by [Willsky's review of innovation tests](https://willsky.lids.mit.edu/publ_pdfs/15_pub_AUTO.pdf)
and [Willsky and Jones on unexpected state jumps](https://willsky.lids.mit.edu/publ_pdfs/14_pub_IEEE.pdf).
Their work motivates monitoring residuals. The block size, threshold and
restart rule are choices for this experiment.

## Paired conditions and controls

Use the unchanged synthetic generator for 45 seconds per seed with 200 Hz
IMU, a camera opportunity every seven ticks and 5% independent missed
frames. Use **6101–6112 at 0.88 strides/s** and **6113–6124 at 1.17
strides/s**. Pair methods and conditions on the same noise and dropouts
for each seed. Let `b` equal +0.02 rad/s on odd seeds and −0.02 on even
seeds. Each cadence therefore has six walks per initial sign.

| Condition | Added rate offset | Camera |
|---|---|---|
| Ordinary | None | Original frames |
| Steady | b throughout | Suppressed on [20, 22) s |
| At onset | b until 20 s, then −b | Same outage |
| Midway | b until 21 s, then −b | Same outage |
| Pose error | b throughout | Same outage, then +6° on valid poses in [22, 23) s |

The last condition checks whether a short-lived camera error can mimic
an IMU change. The comparison includes the existing 10% blend, original
`JointKalman` and fixed-offset `RateBiasFilter`. A fourth control simply
reinitializes the fixed-offset filter from the first pose after **any**
interval longer than 0.25 s between valid poses. This tests the value
of waiting for evidence over discarding history after a long gap.

## Frozen decision rule

For each seed, compute angle RMSE in degrees on the same IMU ticks for
every method, round to six decimal places, then average with equal weight
per seed. Compare the unrounded means of those per-seed scores. The
experiment passes only if **all** conditions below hold.

- For **each** of the onset and midway reversals, over [22, 25) s the
  monitored filter reduces mean RMSE by at least **25%** relative to the
  fixed-offset filter and wins strictly on at least **18 of 24** seeds.
- On ordinary walks and separately on steady-offset walks, mean RMSE over
  all ticks after 4 s increases by at most **0.05°** relative to fixed.
- During the steady-offset outage [20, 22) s the corresponding increase
  is at most **0.10°**.

Report the result even if it fails. These are engineering tolerances on
synthetic data. Passing them would demonstrate a specific improvement
over the fixed-offset model. A claim that the monitor also beats simpler
alternatives requires their measured scores on the same windows.

## Secondary readouts

Publish all per-seed values and sample counts. Score all ticks strictly
after 4 s for every condition. For each outage also score [20, 22),
[22, 25), [32, 45) and each one-second interval starting at 22 through
31 s. Anchor the windows at 22 s even when a camera sample is missed.

Count resets and record time to the first reset during [22, 32) s.
For every method, measure elapsed time until the **end** of the first
two consecutive one-second bins below 1° RMSE in that ten-second window.
Report the number reaching this threshold and median time among those
that did. Keep misses explicit. Two good bins do not imply permanent
recovery. Report ordinary and steady resets, the pose-error stress case,
and paired outcomes against the simple controls even when unfavorable.
No threshold, window or seed will be chosen using these scores.
