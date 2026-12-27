# Estimator derivations

This document derives the four core estimators in `biomech-teleop` at the level
of detail needed to audit the implementation. Every equation here corresponds to
lines in the standard-library-only Python core (`python/biomech_teleop/`) and, for
the first three, the header-only C++17 port (`cpp/include/biomech/`). Notation
follows the code comments: quaternions are Hamilton, scalar-first `(w, x, y, z)`,
and a unit quaternion `q` is an **active** rotation taking a body-frame vector to
the world frame (`v_world = q ⊗ v ⊗ q*`). `R(q)` is the corresponding 3×3
rotation matrix (body → world), so `R(q)ᵀ` maps world → body. `[v]_×` is the
skew-symmetric cross-product matrix, `[v]_× w = v × w`.

Contents:

1. [Multiplicative EKF for IMU orientation](#1-multiplicative-ekf-for-imu-orientation)
2. [Damped-least-squares inverse kinematics](#2-damped-least-squares-inverse-kinematics)
3. [Adaptive-frequency oscillator for gait phase](#3-adaptive-frequency-oscillator-for-gait-phase)
4. [Pose + IMU joint fusion](#4-pose--imu-joint-fusion)

---

## 1. Multiplicative EKF for IMU orientation

Source: `python/biomech_teleop/imu_ekf.py`, `cpp/include/biomech/imu_ekf.hpp`.

The filter fuses a high-rate gyroscope (smooth, but drifts) with a low-rate
gravity reference from the accelerometer (noisy, but absolute) and estimates the
slowly-varying gyro bias online. It is a textbook quaternion **multiplicative**
EKF (MEKF).

### 1.1 Why multiplicative

A unit quaternion carries three rotational degrees of freedom in four numbers.
A naive additive EKF on `(w, x, y, z)` fights the `|q| = 1` constraint, and the
4×4 attitude covariance is singular (the constraint removes one direction). The
MEKF instead keeps a **nominal** quaternion `q` and runs the Kalman recursion on
a minimal **3-parameter error rotation** about it, so the covariance is a
well-conditioned 6×6 over the error state

```
δx = [ δθ (3) , δbias (3) ]ᵀ
```

The attitude error is folded back into the nominal quaternion multiplicatively
after each update, then reset to zero — the error state never grows, so the
linearization is always taken about `δθ = 0`.

### 1.2 State and error convention

* `q`    — nominal orientation, body → world (unit quaternion)
* `bias` — gyroscope bias, rad/s, expressed in the body frame
* `P`    — 6×6 error covariance over `[δθ, δbias]`

The error is defined on the **right** (body side):

```
q_true = q_nominal ⊗ exp(½ δθ)
```

where `exp(½ δθ)` is the unit quaternion of the rotation vector `δθ`
(`q_from_rotvec` in `linalg`, with the small-angle expansion
`exp(½ δθ) ≈ (1, ½ δθ)`). This right-side convention is what gives the clean
measurement Jacobian `H_θ = [h]_×` derived in §1.5; a left-side convention would
put `R(q)` factors into the Jacobian.

Initial covariance is diagonal: `init_att_sigma² I₃` on the attitude block
(default `0.3 rad`) and `init_bias_sigma² I₃` on the bias block (default
`0.05 rad/s`).

### 1.3 Initialization from a single gravity reading

`init_from_accel` seeds roll and pitch (yaw is left at 0 — see §1.6). At rest the
normalized accelerometer **is** the world up-axis `ẑ` expressed in the body
frame. The code rotates body-up onto that measured direction with the
shortest-arc quaternion and inverts it to obtain an initial body → world
orientation:

```
q ← conj( q_from_two_vectors( ẑ, â ) ),   â = accel / |accel|
```

### 1.4 Prediction (gyro propagation)

With bias-corrected body rate `ω = gyro − bias`, the nominal quaternion is
integrated by the exponential map over `dt`:

```
q_{k+1} = q_k ⊗ exp(ω dt)          (then renormalized)
```

The continuous error-state dynamics, linearized about `δθ = 0`, are

```
δθ̇   = −[ω]_× δθ − δbias
δbiaṡ = 0                          (bias is a random walk, driven only by Q)
```

giving the first-order discrete transition

```
        ┌                          ┐
        │  I − [ω]_× dt    −I dt   │
F  =    │                          │      (6×6)
        │      0             I     │
        └                          ┘
```

and process noise (continuous white-noise spectra sampled over `dt`)

```
Q_d = diag( gyro_noise² dt · I₃ ,  gyro_bias_noise² dt · I₃ )
```

The covariance is propagated and re-symmetrized:

```
P ← F P Fᵀ + Q_d ,   P ← ½(P + Pᵀ)
```

Defaults: `gyro_noise = 0.01 rad/s/√Hz`, `gyro_bias_noise = 1e-4 rad/s/√Hz`
(the ROS `imu_estimator` node overrides `gyro_noise = 0.02`).

### 1.5 Accelerometer measurement model and Jacobian

The measurement is the **direction** of the specific force. Normalize the
accelerometer to `z = accel / |accel|` (measured up-direction in the body
frame). The predicted up-direction in the body frame is the world up-axis
rotated into the body frame:

```
h(q) = R(q)ᵀ ẑ                     ẑ = (0, 0, 1)
```

To get `H_θ = ∂h/∂δθ`, substitute the error convention. With
`R_true = R_nom · R(δθ) ≈ R_nom (I + [δθ]_×)`, so
`R_trueᵀ ≈ (I − [δθ]_×) R_nomᵀ`, and therefore

```
h_true = R_trueᵀ ẑ ≈ h − [δθ]_× h = h + [h]_× δθ
```

using `−[δθ]_× h = −δθ × h = h × δθ = [h]_× δθ`. Hence the measurement Jacobian
over the full 6-state is

```
H = [ [h]_× | 0 ]        (3×6;  ∂h/∂δθ = [h]_×,  ∂h/∂δbias = 0 )
```

The innovation is `y = z − h`.

### 1.6 Why yaw is unobservable from gravity alone

`H = [h]_×` (attitude block) has a one-dimensional null space spanned by `h`
itself, because `[h]_× h = h × h = 0`. `h` is the gravity direction expressed in
the body frame, so the unobservable error direction `δθ ∥ h` is exactly a
rotation **about the gravity/vertical axis** — i.e. yaw (heading). Gravity fixes
the two tilt DOF and says nothing about heading. In the running ROS pipeline no
heading reference is supplied, so the reported yaw is only as good as the
integrated gyro. `update_heading` (Python only) closes that gap when any known
world-frame reference direction is available (e.g. a magnetometer): it reuses the
identical `H = [ref_body]_×` structure to correct the remaining yaw DOF.

### 1.7 Motion-adaptive measurement noise

The accelerometer measures specific force, which equals `g` only when the segment
is quasi-static; during dynamic motion the extra linear acceleration would be
mistaken for a tilt. The filter inflates the measurement variance by how far the
specific-force magnitude departs from `g`:

```
r = accel_noise² · ( 1 + 25 · (|accel|/g − 1)² )
R = r · I₃
```

At rest (`|accel| = g`) the factor is 1; a 20 % magnitude excursion multiplies
the variance by `1 + 25·(0.2)² = 2`. Default `accel_noise = 0.5` (normalized
direction, 1σ); the demo and ROS node use `0.4`. `g = 9.81 m/s²`.

### 1.8 Joseph-form update and error injection

Standard EKF gain, with the 3×3 innovation covariance inverted directly:

```
S = H P Hᵀ + R          (3×3)
K = P Hᵀ S⁻¹            (6×3)
δx = K y                (6)
```

The attitude part of `δx` is injected multiplicatively and the bias part
additively, after which the error state is implicitly zero again:

```
q ← q ⊗ exp(½ δθ⁺) ,   δθ⁺ = δx[0:3]        (then renormalized)
bias ← bias + δx[3:6]
```

The covariance uses the **Joseph form**, which stays symmetric
positive-definite under finite-precision arithmetic (unlike the shorter
`P ← (I − KH)P`):

```
P ← (I − KH) P (I − KH)ᵀ + K R Kᵀ ,   P ← ½(P + Pᵀ)
```

`attitude_sigma()` reports `√(trace of the 3×3 attitude block)` as a 1σ attitude
uncertainty (Python only).

---

## 2. Damped-least-squares inverse kinematics

Source: `python/biomech_teleop/kinematics.py`, `cpp/include/biomech/dls_ik.hpp`.

The solver drives a serial revolute chain's end-effector to a Cartesian target
by iterating a damped (Levenberg–Marquardt) Newton step on the forward
kinematics.

### 2.1 Forward kinematics and the geometric Jacobian

`fk_frames` walks the chain, accumulating each joint's world position `p_i`, its
world axis `axis_i`, and the end-effector position `p_ee`. The **geometric
position Jacobian** relates joint-rate to end-effector linear velocity,
`ṗ_ee = J q̇`, with columns

```
J[:, i] = axis_i × (p_ee − p_i)
```

This is the 3×N *position-only* Jacobian (orientation rows are not formed), so
everything downstream, including the manipulability measure, is a
position-reach quantity.

### 2.2 The damped update

Given the task error `e = target − p_ee`, the Gauss–Newton step `J dq = e` is
regularized by minimizing `‖J dq − e‖² + λ² ‖dq‖²`. The normal equations give
two equivalent forms; the code uses the **right** (dual) form because it only
ever needs a 3×3 inverse regardless of the joint count `N`:

```
dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e
```

`J Jᵀ` is 3×3; `λ²` is added to its diagonal before inversion. Concretely the
step is computed as `y = (J Jᵀ + λ² I)⁻¹ e`, then `dq_i = Jᵀ_i · y =
(axis_i × (p_ee − p_i)) · y`. (The C++ port accumulates `J Jᵀ` directly as
`Σ_i c_i c_iᵀ` from the columns `c_i`, never materializing the dynamic
`3×N` matrix.) Default damping `λ = 0.06`.

### 2.3 Damping near singularities

Without damping (`λ = 0`) the pseudoinverse `Jᵀ(J Jᵀ)⁻¹` blows up as the chain
approaches a singularity, where `J Jᵀ` loses rank and joint velocities diverge.
The `λ²` term lower-bounds the eigenvalues of `(J Jᵀ + λ² I)`, trading a small
steady-state position error for bounded, stable joint steps through and near
singular configurations. This is the classic Nakamura/Wampler damped
least-squares behavior.

### 2.4 Manipulability

The Yoshikawa manipulability index

```
w = √det(J Jᵀ)
```

is reported each iteration (`manipulability()` and in `IKStats`). It is
proportional to the volume of the velocity ellipsoid and goes to 0 exactly at a
singularity, so callers can watch the chain approach one. Because `J` here is
position-only (3×N), `w` measures positional dexterity, not full 6-DOF
manipulability.

### 2.5 Step clamping and joint-limit projection

Two safeguards make each iteration robust:

* **Step clamp.** If the largest `|dq_i|` exceeds `step_clamp` (default
  `0.20 rad`), the whole step is scaled by `step_clamp / max|dq_i|` so no joint
  moves more than the clamp per iteration. This keeps the linearization valid and
  prevents overshoot when `e` is large.
* **Joint-limit projection.** After every step each joint is projected back onto
  its `[lower, upper]` box via `clamp_to_limits`, so the returned `q` is always
  joint-limit feasible.

Iteration stops when `err = |e| < tol` (default `1e-4 m`) or after `max_iters`
(default `60`). `IKStats` returns `err`, `iters`, `manip`, and
`reachable = (err < reach_tol)` with `reach_tol = 0.02 m` — an honest flag that
the target was actually reached rather than merely approached from outside the
workspace.

---

## 3. Adaptive-frequency oscillator for gait phase

Source: `python/biomech_teleop/gait.py`, `cpp/include/biomech/gait_oscillator.hpp`.

Estimating *where in the gait cycle* a person is — continuously, causally, from a
single periodic signal such as a thigh or knee angle — is done with an
**adaptive-frequency oscillator (AFO)**: a Hopf limit-cycle oscillator whose
intrinsic frequency is itself a state that learns the dominant frequency of its
input.

> Reference: L. Righetti, J. Buchli, A. J. Ijspeert, "Dynamic Hebbian learning in
> adaptive frequency oscillators," *Physica D: Nonlinear Phenomena* **216**(2),
> 2006.

### 3.1 The Hopf oscillator with frequency adaptation

With scalar drive `F` (the preprocessed gait signal) and radius
`r = √(x² + y²)`:

```
ẋ = γ (μ − r²) x − ω y + ε F
ẏ = γ (μ − r²) y + ω x
ω̇ = −ε F (y / r)
```

* The amplitude term `γ(μ − r²)` pulls the state onto a **limit cycle of radius
  `√μ`**: `r > √μ` makes the term negative (contract), `r < √μ` positive
  (expand). `γ` (default `8.0`) is the amplitude convergence rate.
* `−ω y, +ω x` is rotation at angular rate `ω`, so on the limit cycle the
  free oscillator traces a circle at frequency `ω`.
* `ε F` (default coupling `ε = 3.0`) injects the drive along `x`.
* `ω̇ = −ε F (y / r)` is the **frequency-adaptation (Hebbian learning) term** —
  the piece that makes this more than a fixed-frequency Hopf oscillator.

### 3.2 Why ω converges to the drive frequency

`y/r = sin φ` with phase `φ = atan2(y, x)`. The adaptation term correlates the
drive with the oscillator's quadrature component: `ω̇ = −ε F sin φ`. When the
oscillator lags or leads a periodic `F`, the phase error produces a **non-zero
cycle-average** of `−ε F sin φ` that pushes `ω` toward the drive's angular
frequency; once phase-locked, that average vanishes and `ω` sits at the drive
frequency with zero mean drift. Righetti et al. (2006) prove this is a stable
learning rule: the frequency state converges to (one of) the input's frequency
components and *stays* there after the drive is removed, because `ω` is a genuine
state, not a running spectral estimate. No windowing, FFT, or peak-picking is
involved, and there is no latency beyond the lock-in transient.

The phase is read directly as `φ = atan2(y, x) ∈ [0, 2π)`.

### 3.3 Integration

`update` advances the ODEs with forward Euler using `substeps = 4` sub-steps of
`h = dt / substeps` per call (sub-stepping keeps Euler stable at the fast
oscillator rate relative to the sample interval). `ω` is floored at 0 each
sub-step so the learned frequency can never go negative.

### 3.4 Preprocessing in `GaitPhaseEstimator`

The oscillator wants an approximately zero-mean, unit-amplitude drive. Real gait
signals have a drifting DC offset and arbitrary units, so `GaitPhaseEstimator`
conditions the raw sample before feeding the AFO:

```
a         = min(1, dt / dc_tau)                 # leaky-integrator gain (dc_tau = 1.0 s)
mean     += a (signal − mean)                   # running DC estimate
centered  = signal − mean                       # DC-removed
mean_abs += a (|centered| − mean_abs)           # running amplitude estimate
drive     = centered / mean_abs                 # amplitude-normalized, unit-independent
```

The leaky running mean removes the (slowly drifting) DC component; dividing by
the running mean-absolute value makes lock behavior independent of the input's
physical units and scale.

### 3.5 Cadence relation

The AFO locks to the **stride** frequency — one full gait cycle (heel strike to
the next ipsilateral heel strike) per period. Therefore:

```
phase        = osc.phase / 2π       ∈ [0, 1)     # cycle phase
frequency_hz = ω / 2π                            # strides per second
stride_time  = 1 / frequency_hz      s
cadence_spm  = frequency_hz · 60 · 2             # steps per minute
```

The factor **2** is the two steps (left + right) per stride cycle. This matches
the synthetic generator, where `cadence_true_spm = stride_hz · 120`.

---

## 4. Pose + IMU joint fusion

Source: `python/biomech_teleop/pose_imu_fusion.py`.

A camera supplies a low-rate angle estimate. Its measurements can arrive
late or go missing. An IMU supplies higher-rate angular velocities but an
offset accumulates during integration. The two filters below make different
assumptions about that offset.

### 4.1 State and prediction

Per joint, the state is angle and angular rate:

```
x = [ θ , θ̇ ]ᵀ
```

with the constant-velocity transition

```
        ┌       ┐
F   =   │ 1  dt │        x ← F x
        │ 0   1 │
        └       ┘
```

The filter models one independent acceleration disturbance over each
interval. Its variance is `q_accel = accel_noise²`. Multiplying this variance
by the outer product of `[dt²/2, dt]` gives the process covariance.

```
        ┌                        ┐
Q   =   │ ¼ dt⁴ q    ½ dt³ q     │        q ≡ q_accel
        │ ½ dt³ q       dt² q    │
        └                        ┘
```

so a single `accel_noise` parameter (default `40.0`; demo `80.0`, ROS
`joint_fusion` node `60.0`) sets how hard the filter is allowed to turn.
`P ← F P Fᵀ + Q`.

### 4.2 Two measurement models

The same scalar Kalman update serves both streams; only `H` and the noise differ:

| Stream | Measurement `z` | `H` | Default 1σ noise |
|---|---|---|---|
| Pose angle | `θ` (absolute, low rate, noisy) | `[1, 0]` | `0.05 rad` |
| IMU rate   | `θ̇` (joint rate, high rate, smooth) | `[0, 1]` | `0.02 rad/s` |

Each update is scalar (`S = H P Hᵀ + r` is `1×1`) and uses the **Joseph form**
`P ← (I − K H) P (I − K H)ᵀ + K r Kᵀ` for numerical stability. The two streams are
asynchronous: `predict(dt)` is driven off the high-rate stream, `update_angle`
and `update_rate` are applied whenever a pose frame or IMU sample arrives
(`MultiJointFusion` dispatches named joints across both).

### 4.3 How a rate offset changes the comparison

Integrating a constant rate error `b` over `t` seconds adds `b × t` radians.
A pose measurement can correct an angle without correcting the rate that
drives the next prediction. See the [paired runs](benchmark.md) for how
that affects error before, during and after missing camera frames.

### 4.4 Optional angle and bias filter

`RateBiasFilter` estimates the unwrapped angle and a constant rate offset.
Initialize the angle from the first available pose, the offset at zero and
the covariance at `diag(angle_noise², bias_std²)`. For each IMU interval use
the observed mean rate `u` and the new interval length `dt` in seconds.

```
x = [θ, b]ᵀ
F = [[1, −dt], [0, 1]]
x ← F x + [u dt, 0]ᵀ
P ← F P Fᵀ + diag((rate_noise dt)², 0)
```

An absolute pose observes `H = [1, 0]`. The angle innovation also estimates
bias through the off-diagonal covariance. No pose means no new information
about the offset. The demo averages the two rate samples that bound an
interval. Consecutive averages share a sample, so the independent-noise
model is approximate. The synthetic benchmark tests angle errors only.
It does not calibrate prediction intervals.

### 4.5 Optional innovation monitor

`InnovationResetFilter` runs the same angle and offset equations on two
histories. For each valid pose after initialization, form the active
filter's normalized innovation before updating it.

```
zᵢ = (poseᵢ − θᵢ⁻) / √(Pᵢ⁻[0, 0] + angle_noise²)
T  = |z₁ + … + z₈| / √8
```

The temporary history starts at the first observation of a block and
assimilates the next seven. If `T ≥ 3.5`, it supplies the active state
and covariance for the current output and subsequent predictions.
Otherwise the original history continues. Either way a new block begins
at the next observed pose. The signed sum targets persistent errors in
one direction. Alternating large errors can cancel. The
[protocol](recovery-protocol.md) describes the assumptions, and the
[results](recovery.md) include false resets caused by temporary camera error.

---

## Parameter defaults quick reference

Values are the library defaults as coded; nodes/demos that override them are
noted above.

| Estimator | Parameter | Default | Meaning |
|---|---|---|---|
| MEKF | `gyro_noise` | `0.01` | rad/s/√Hz, gyro white noise |
| MEKF | `gyro_bias_noise` | `1e-4` | rad/s/√Hz, bias random walk |
| MEKF | `accel_noise` | `0.5` | normalized accel direction 1σ |
| MEKF | noise inflation | `1 + 25·(|a|/g − 1)²` | motion-adaptive R factor |
| MEKF | `gravity` | `9.81` | m/s² |
| MEKF | `init_att_sigma` / `init_bias_sigma` | `0.3` / `0.05` | rad / rad·s⁻¹ |
| DLS IK | `damping` (λ) | `0.06` | LM damping |
| DLS IK | `step_clamp` | `0.20` | rad, max joint step/iter |
| DLS IK | `max_iters` / `tol` | `60` / `1e-4` | iterations / m |
| DLS IK | `reach_tol` | `0.02` | m, reachable threshold |
| AFO | `gamma` (γ) | `8.0` | amplitude convergence rate |
| AFO | `mu` (μ) | `1.0` | squared target amplitude |
| AFO | `coupling` (ε) | `3.0` | drive coupling / learning rate |
| AFO | `substeps` | `4` | Euler sub-steps per update |
| AFO | `dc_tau` | `1.0` | s, DC-removal time constant |
| Fusion | `accel_noise` | `40.0` | per-interval angular acceleration standard deviation |
| Fusion | pose / rate noise | `0.05` / `0.02` | rad / rad·s⁻¹, 1σ |
