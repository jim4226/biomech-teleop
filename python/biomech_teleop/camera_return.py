"""Opt-in sensor disagreement test for an unwrapped knee angle."""

import math

from .pose_imu_fusion import RateBiasFilter


class _ResidualModel:
    """Bayesian regression for a rate step and/or a camera shift.

    A zero design column removes that fault. Independent unit normal
    coefficients make the initial 2x2 precision matrix the identity.
    """

    def __init__(self, prior, fraction=None, duration=0.0):
        self.log_prior = math.log(prior)
        self.fraction = fraction
        self.duration = duration
        self.xx = self.zz = 1.0
        self.xz = self.xy = self.zy = 0.0

    def observe(self, elapsed, gap, noise, residual):
        age = elapsed + gap * self.fraction if self.fraction is not None else 0.0
        x = age * noise["bias_std"] / noise["angle_noise"]
        z = 2.0 if elapsed < self.duration else 0.0
        y = residual / noise["angle_noise"]
        self.xx += x * x
        self.zz += z * z
        self.xz += x * z
        self.xy += x * y
        self.zy += z * y
        det = self.xx * self.zz - self.xz ** 2
        rate = (self.zz * self.xy - self.xz * self.zy) / det
        shift = (self.xx * self.zy - self.xz * self.xy) / det
        score = self.log_prior + 0.5 * (rate * self.xy + shift * self.zy - math.log(det))
        # The camera shift is a nuisance term. Only the estimated rate error
        # changes the predicted knee angle.
        return score, age, rate * noise["bias_std"]


def _alternatives():
    yield _ResidualModel(0.60)  # unchanged sensors
    fractions = (0.0, 0.5, 1.0)
    lengths = (0.25, 0.5, 1.0, 2.0, math.inf)
    for d in lengths:
        yield _ResidualModel(0.20 / len(lengths), duration=d)
    for f in fractions:
        yield _ResidualModel(0.15 / len(fractions), f)
        for d in lengths:
            yield _ResidualModel(0.05 / (len(fractions) * len(lengths)), f, d)


class CameraReturnFilter:
    """Compare rate changes and temporary camera shifts after a pose outage.

    Use the same predict/update calls as RateBiasFilter, in radians and seconds.
    Only the first three seconds after a long gap use the residual models.
    The weights are heuristic. See docs/camera-return.md for limitations.
    """

    GAP_SECONDS = 0.25
    WATCH_SECONDS = 3.0

    def __init__(self, init_angle: float, *, angle_noise: float = math.radians(3),
                 rate_noise: float = 0.05, bias_std: float = 0.05):
        self._noise = dict(angle_noise=angle_noise, rate_noise=rate_noise, bias_std=bias_std)
        self._base = RateBiasFilter(init_angle, **self._noise)
        self._since_pose = 0.0
        self._clear()

    def _clear(self):
        self._models = []
        self._angle_delta = self._rate_delta = self._weight = 0.0

    @property
    def angle(self) -> float:
        return self._base.angle + self._angle_delta

    @property
    def bias(self) -> float:
        return self._base.bias - self._rate_delta

    @property
    def watching(self) -> bool:
        return bool(self._models)

    @property
    def restart_weight(self) -> float:
        """Weight on rate-change hypotheses, zero outside a return test."""
        return self._weight

    def predict(self, rate: float, dt: float) -> None:
        self._base.predict(rate, dt)
        self._since_pose += dt
        if self.watching:
            self._elapsed += dt
            self._angle_delta += self._rate_delta * dt

    def _weigh(self, angle):
        residual = angle - self._base.angle
        rows = [m.observe(self._elapsed, self._gap, self._noise, residual)
                for m in self._models]
        # Normalize relative log evidence without exponentiating large scores.
        peak = max(score for score, _, _ in rows)
        weights = [math.exp(score - peak) for score, _, _ in rows]
        total = sum(weights)
        self._weight = sum(w for w, m in zip(weights, self._models)
                           if m.fraction is not None) / total
        self._angle_delta = sum(w * age * r for w, (_, age, r) in zip(weights, rows)) / total
        self._rate_delta = sum(w * r for w, (_, _, r) in zip(weights, rows)) / total

    def _finish(self):
        restart = self._weight > 0.75
        if restart:
            # Seed with the corrected means. Start with the same conservative
            # covariance as a fresh filter, without counting this pose twice.
            angle, bias = self.angle, self.bias
            self._base = RateBiasFilter(angle, **self._noise)
            self._base.bias = bias
        self._clear()
        return restart

    def update_angle(self, angle: float) -> bool:
        """Return True when a rate-change decision restarts the history."""
        if not math.isfinite(angle):
            raise ValueError("A finite pose is required")
        restart = False
        if self._since_pose > self.GAP_SECONDS:
            if self.watching:
                # Resolve the previous test before seeing the new return pose.
                restart = self._finish()
            self._models = list(_alternatives())
            self._elapsed = 0.0
            self._gap = self._since_pose
        self._since_pose = 0.0
        if self.watching:
            self._weigh(angle)
            if self._elapsed >= self.WATCH_SECONDS:
                restart = self._finish()
        else:
            self._base.update_angle(angle)
        return restart
