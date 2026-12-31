# Which sensor changed when the camera went dark?

A knee tracker loses sight of the leg for two seconds. When the video comes
back, it disagrees with the gyroscope. Do you throw away everything the
tracker learned about the gyroscope?

**A one-second camera shift fooled the [earlier monitor](recovery.md) on
47 of 48 paired synthetic runs. A new guard restarted on 4.** Waiting for
evidence also has a cost. When the rate offset really flipped at the start
of the gap, the simple blend beat the guard in the first three seconds on
all 48 runs. The guard is opt-in. The original trackers are unchanged.

[Estimator](../python/biomech_teleop/camera_return.py) · [Replay](../demo/return_test.py) · [384 score rows](camera-return-scores.csv) · [Tests](../python/tests/test_camera_return.py)

## Replay the same comparison

```sh
python3 demo/return_test.py --csv new-scores.csv
python3 -m unittest discover -s python/tests -p "test_camera_return.py"
```

The command writes a new CSV without overwriting existing files. The tests
regenerate every row. Only Python's standard library is required.

Each entry is mean per-run knee angle RMSE in degrees on the same 200 Hz
ticks. Lower is better. **Blend** integrates the gyroscope and corrects
10% toward each pose. **Fixed** estimates one constant rate offset.
**Monitor** resets after sustained disagreement. **Guard** considers
camera errors as well as changes in the gyroscope offset.

### First three seconds after the outage

| Synthetic condition | Blend | Fixed | Monitor | Guard | Runs with a restart, monitor / guard¹ |
|---|---:|---:|---:|---:|---:|
| Stable | 1.060 | **0.375** | **0.375** | 0.425 | 0 / 0 |
| Camera shifted for 0.65 s | 2.818 | **1.456** | 2.730 | 2.205 | 47 / 5 |
| Camera shifted for 1 s | 3.528 | 2.026 | 3.461 | **1.345** | 47 / 4 |
| Rate reversal at onset | **0.943** | 4.128 | 1.823 | 2.643 | 48 / 48 |
| Rate reversal midway | **0.776** | 3.172 | 1.981 | 1.665 | 48 / 48 |
| Both faults | 2.555 | **2.361** | 3.794 | 2.526 | 48 / 44 |
| Opposing faults | **1.870** | 4.168 | 2.436 | 2.323 | 48 / 48 |
| Persistent camera shift | 6.056 | 3.675 | 5.860 | **1.960** | 47 / 2 |

¹ The restart counts cover **all eight seconds** after the outage so both
methods have time to decide. Each column counts runs with at least one
restart, out of 48. A restart is a false alarm when only the camera shifts.

### Three to eight seconds after the outage

| Synthetic condition | Blend | Fixed | Monitor | Guard |
|---|---:|---:|---:|---:|
| Stable | 0.778 | **0.395** | **0.395** | 0.451 |
| Camera shifted for 0.65 s | 0.778 | 0.544 | 0.833 | **0.496** |
| Camera shifted for 1 s | 0.779 | 0.733 | 0.959 | **0.474** |
| Rate reversal at onset | 0.778 | 4.374 | **0.515** | 0.750 |
| Rate reversal midway | 0.778 | 4.362 | **0.617** | 0.750 |
| Both faults | **0.777** | 3.805 | 0.813 | 1.158 |
| Opposing faults | 0.778 | 4.634 | **0.559** | 0.759 |
| Persistent camera shift | 6.434 | 5.979 | 6.065 | **4.985** |

The guard beat the monitor on every one-second shift in the early window.
The shorter shift tells a different story. The guard beat the monitor on
34/48 runs, yet its mean error was worse than the fixed filter's. A
persistent shift defeated all four methods. A tracker can hold its estimate
briefly, then drift toward a bad camera once it resumes normal updates.

## What the guard sees

A shifted camera can leave a roughly constant error. A changed rate offset
tends to leave an error that grows over time. Those patterns can overlap.

1. Run the ordinary fixed-offset filter until consecutive valid poses are
   more than 0.25 s apart. Propagate using the measured interval rates.
2. When a pose returns, keep extrapolating the pre-gap state without camera
   updates. Compare each observed pose with that prediction. Score 24 small
   models of the difference. Prior weights are 60% unchanged, 20% camera,
   15% rate and 5% both, divided equally within each group.
3. A rate change can begin at the start, middle or end of the elapsed gap.
   A camera shift can last 0.25, 0.5, 1 or 2 s, or the whole observation
   window. Use zero-mean normal priors with SD equal to the initial rate
   uncertainty and twice the camera noise, respectively.
4. Average the inferred rate corrections using the model weights. Only a
   rate correction changes the estimated motion. Earlier outputs never change.
5. At the first pose at least 3 s after the return, restart with corrected
   angle and offset if the combined weight for rate changes exceeds 0.75.
   Otherwise retain the extrapolated state. Resume normal updates on the
   next pose. A second outage ends the first test before using its return
   pose and starts a fresh test.

For readers checking the math, divide residuals and design columns by pose
noise. Scale each active column by its prior SD. The columns describe elapsed
time since a candidate rate change and a unit step during a camera shift.
With design matrix X and residual vector y, maintain only
`P = I + XᵀX` and `b = Xᵀy` for each model. The fitted coefficients are
`P⁻¹b`. Add `(bᵀP⁻¹b − log det P) / 2` to the log prior and normalize the
resulting weights. The shared extrapolation introduces correlated errors,
so these weights are approximate. They do not establish which sensor failed.

## How the test was run

This is an exploratory follow-up. A preliminary version on seeds 8201–8224
could consider the faults separately and missed simultaneous changes. The
tables use the revised joint model on 24 fresh [synthetic](../demo/synthetic.py)
walks. Seeds 9201–9212 use 0.91 strides/s and 9213–9224 use 1.11. Each walk
runs with both signs of the initial 0.02 rad/s rate offset. All conditions
share the same underlying noise and missing frames for that seed. The 48
runs per row are paired repeats of 24 traces.

The camera skips [20, 22) s. The two scoring windows are [22, 25) and
[25, 30) s, including missed camera frames. The camera shift is 6° with
the initial offset's sign. The combined case pairs an onset reversal with a
one-second shift. The opposing case pairs a midpoint reversal with 0.65 s
at 4.5° in the opposite direction. No estimator receives the fault schedule,
sign, seed or reference angle. The reference enters only when scoring.

No people, hardware or patient data were involved. These numbers describe
this synthetic generator and these fault patterns. Real sensor errors,
safety and clinical performance remain untested.

OpenAI Codex assisted with this follow-up's filter, benchmark, tests and
report. The [original protocol](recovery-protocol.md) and its scores remain
unchanged.
