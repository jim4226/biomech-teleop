# Can a knee tracker recover after an offset reversal?

**Yes, with a delay.** On 24 synthetic walks the monitor reduced angle
error in the first three seconds after an outage by **53.8%** when the
rate offset flipped at the start of the outage and **31.5%** when it
flipped halfway through. Both comparisons use the previous fixed-offset
filter. Over that same interval, the simple blend beat the monitor on
24/24 walks in both reversal conditions. A short camera error also
fooled the monitor.

[Frozen protocol](recovery-protocol.md) · [All 1,368 score rows](recovery-scores.csv) · [Estimator](../python/biomech_teleop/pose_imu_fusion.py) · [Reproduction tests](../python/tests/test_recovery.py)

![After two kinds of reversal, the monitor eventually overtakes the simple blend. With steady bias it follows the fixed filter. A camera error triggers a large transient.](../demo/figures/recovery.png)

## What the monitor observes

The [earlier test](benchmark.md) found that a filter which learns a steady
rate offset keeps subtracting it even after the offset changes sign.
Without camera observations, measured rate alone cannot distinguish an
unknown change in offset from a change in motion. **None of the monitor's
outage scores improved over the fixed filter.**

Once poses return, `InnovationResetFilter` checks whether the angle residuals
consistently point in one direction. It adds the signed residuals, each
divided by its predicted standard deviation, over eight observed poses.
If the absolute sum divided by √8 reaches 3.5, it switches to a parallel
filter that has seen only that block. The switch carries over the angle,
rate offset and covariance. Earlier outputs stay unchanged.
The temporary filter adds one two-state prediction per tick
while a block is active. Storage stays constant.

This is a simple application of [innovation monitoring](https://willsky.lids.mit.edu/publ_pdfs/15_pub_AUTO.pdf).
Willsky and Jones studied [detecting jumps of unknown size and time](https://willsky.lids.mit.edu/publ_pdfs/14_pub_IEEE.pdf).
Here the monitor tests a signed sum and replaces the state without
estimating the time or cause of a jump. No sensor model in this experiment
can determine which sensor caused the disagreement from the residual alone.

## Paired results

Each entry is the mean of 24 per-walk RMSEs in degrees. Lower is better.
The camera outage lasts from 20 to 22 s. The first three seconds back
cover [22, 25) s, including any wait for the first valid pose. The last
window covers [32, 45) s. Each one-second point in the chart has 200
samples. The three-second RMSE uses all 600 samples together.

| First three seconds back | 10% blend | Kalman | Fixed offset | Restart on return | Monitor |
|---|---:|---:|---:|---:|---:|
| Steady offset | 1.1108 | 4.2039 | **0.3601** | 1.1193 | **0.3601** |
| Reversal at onset | **0.9729** | 1.0167 | 4.0158 | 1.1740 | 1.8569 |
| Reversal midway | **0.8235** | 1.4222 | 3.0627 | 1.1349 | 2.0989 |
| Camera 6° high for one second | 3.0028 | 4.2466 | **2.0103** | 4.0060 | 3.5069 |

The restart control resets on the first valid pose after any gap longer
than 250 ms. It beat the monitor on 23/24 onset and 22/24 midway trials,
but lost on all 24 steady trials. Waiting for evidence preserves a useful
offset estimate when nothing has changed.

| Other windows | 10% blend | Kalman | Fixed offset | Restart on return | Monitor |
|---|---:|---:|---:|---:|---:|
| Ordinary, all ticks after 4 s | 0.6958 | **0.3818** | 0.4255 | 0.4255 | 0.4284 |
| Steady, all ticks after 4 s | 0.8978 | 3.3550 | **0.4322** | 0.5496 | **0.4322** |
| Steady, during gap | 1.6955 | 4.4961 | **0.3607** | **0.3607** | **0.3607** |
| Onset, during gap | **1.1131** | 2.2571 | 2.5527 | 2.5527 | 2.5527 |
| Midway, during gap | 1.0756 | 3.8871 | **0.9217** | **0.9217** | **0.9217** |
| Onset, last 13 s | 0.7751 | 3.2169 | 3.4298 | 0.3824 | **0.3787** |
| Midway, last 13 s | 0.7751 | 3.2063 | 3.6181 | **0.3824** | 0.3866 |
| Camera error, last 13 s | 0.7697 | 3.3017 | **0.3587** | 0.6385 | 0.5048 |

## How long did recovery take?

Each cell gives **walks recovered out of 24** and median seconds among
those walks. The clock starts at 22 s. Recovery means reaching the end of
two consecutive one-second bins with RMSE strictly below 1°. The earliest
possible time is 2 s. Runs that miss this target by 10 s count as misses.
An early hit can be temporary, as the Kalman results show.

| Condition | 10% blend | Kalman | Fixed offset | Restart on return | Monitor |
|---|---:|---:|---:|---:|---:|
| Steady offset | 24/24 · 3 s | 0/24 | 24/24 · 2 s | 24/24 · 3 s | 24/24 · 2 s |
| Reversal at onset | 24/24 · 3 s | 19/24 · 2 s | 0/24 | 24/24 · 3 s | 24/24 · 4 s |
| Reversal midway | 24/24 · 2 s | 18/24 · 3 s | 0/24 | 24/24 · 3 s | 24/24 · 5 s |
| Camera error | 24/24 · 4 s | 0/24 | 24/24 · 6 s | 16/24 · 9 s | 20/24 · 5 s |

The monitor first reset a median **0.40 s** after the camera returned for
onset reversals and **1.52 s** for midway reversals. Both conditions
triggered on all 24 walks within ten seconds, with 24 and 25 total resets
respectively. There was one reset across the ordinary walks and none
across steady-offset walks.

**Failure case.** A +6° error for the first second of returned poses
triggered resets on 23/24 walks. There were 37 resets overall and a median
first delay of 0.295 s among the 23. The monitor lost to the fixed filter
on 23 walks and tied once over the first three seconds. The monitor
treated a temporary camera shift as a reason to forget good history.

## What cleared the frozen thresholds?

All five checks passed. Each reversal beat fixed on 24/24 paired walks,
above the required 18, and cleared the 25% reduction target. Ordinary
mean error rose by 0.0029°, within the 0.05° allowance. Steady error
was unchanged over the full scoring interval and during the outage,
within the respective 0.05° and 0.10° allowances.

An **exploratory** split by stride frequency shows why the pooled result
deserves caution. On midway reversals the reduction was 24.0% at 0.88 Hz
and 38.7% at 1.17 Hz. Different seeds were used at each frequency, so
the difference cannot be attributed to cadence alone. The primary
decision used the pooled 24 walks as planned.

## Reproduce on a CPU

From the repository root, run the following with Python 3.8 or newer.
The experiment and its tests use only the standard library. Choose a new
name for the CSV.

```bash
python demo/recovery.py --csv my-recovery.csv
python -m unittest discover -s python/tests -p "test_recovery.py"
```

The CSV stores absolute reset timestamps, including warmup, separated by
`|` on each walk's `all` row. `back_00` covers [22, 23) s and `back_09`
covers [31, 32) s. The [optional figure script](../demo/make_figures.py)
reads the published CSV. To use the filter directly, construct it from the
first valid pose in radians. Call `predict(mean_rate, dt)` each interval
and `update_angle(pose)` only for subsequent valid poses. The latter returns
`True` when the monitor switches histories.

Protocol commit `92716aca2493f358c477d131f87c027ef671363f` predates the
implementation and scores. Its [protocol file](recovery-protocol.md) has
SHA-256 `7f07228fdf07dcc6f86271a9285d0b3a8cca60bf3279bae555b4cff2d6443f3d`
with LF endings. The generator derives motion and rates from the same
curve. These scores say nothing about performance on human motion,
physical sensors or robots. The original demo still uses `JointKalman`.
