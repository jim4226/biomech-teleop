"""Online gait-phase estimation with an adaptive-frequency Hopf oscillator.

Estimating *where in the gait cycle* a person is - continuously, causally, from
a single periodic signal such as a thigh angle - is a core primitive for gait
analysis and for lower-limb exoskeleton / prosthesis control. This module uses
an adaptive-frequency oscillator (AFO): a Hopf limit-cycle oscillator whose
intrinsic frequency is itself a state that *learns* the dominant frequency of
its input.

    ẋ = γ(μ - r²) x - ω y + ε F
    ẏ = γ(μ - r²) y + ω x
    ω̇ = -ε F (y / r)                      r = √(x² + y²)

The (x, y) state settles onto a limit cycle of radius √μ, its phase φ = atan2(y, x)
locks to the input's phase, and ω converges to the input's angular frequency -
so cadence and cycle phase fall out with no windowing, FFT, or peak-picking and
no latency beyond the lock-in transient.

Reference: Righetti, Buchli & Ijspeert, "Dynamic Hebbian learning in adaptive
frequency oscillators," Physica D 216(2), 2006.
"""

from __future__ import annotations

import math
from typing import Optional

TWO_PI = 2.0 * math.pi


class AdaptiveOscillator:
    """A single adaptive-frequency Hopf oscillator."""

    def __init__(
        self,
        freq_hz0: float = 1.0,   # initial frequency guess (Hz)
        gamma: float = 8.0,      # amplitude convergence rate
        mu: float = 1.0,         # squared target amplitude (r -> sqrt(mu))
        coupling: float = 3.0,   # ε, input coupling / learning strength
    ) -> None:
        self.x = math.sqrt(mu)
        self.y = 0.0
        self.omega = TWO_PI * freq_hz0
        self.gamma = gamma
        self.mu = mu
        self.eps = coupling

    def update(self, f_input: float, dt: float, substeps: int = 4) -> None:
        """Advance the oscillator by ``dt`` seconds under scalar drive ``f_input``.

        ``f_input`` should be (approximately) zero-mean; feed it through a DC
        remover such as :class:`GaitPhaseEstimator` for real signals.
        """
        h = dt / substeps
        for _ in range(substeps):
            r2 = self.x * self.x + self.y * self.y
            r = math.sqrt(r2) if r2 > 1e-12 else 1e-6
            amp = self.gamma * (self.mu - r2)
            dx = amp * self.x - self.omega * self.y + self.eps * f_input
            dy = amp * self.y + self.omega * self.x
            dw = -self.eps * f_input * (self.y / r)
            self.x += h * dx
            self.y += h * dy
            self.omega += h * dw
            if self.omega < 0.0:
                self.omega = 0.0

    @property
    def phase(self) -> float:
        """Oscillator phase in [0, 2π)."""
        return math.atan2(self.y, self.x) % TWO_PI

    @property
    def frequency_hz(self) -> float:
        return self.omega / TWO_PI

    @property
    def amplitude(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y)


class GaitPhaseEstimator:
    """Turns a raw periodic gait signal into cycle phase, cadence, and stride time.

    A leaky running mean removes the (drifting) DC component so the oscillator
    sees a zero-mean drive; the signal is scaled by its recent amplitude so the
    lock behaviour is independent of the input's units.
    """

    def __init__(self, freq_hz0: float = 0.9, dc_tau: float = 1.0):
        self.osc = AdaptiveOscillator(freq_hz0=freq_hz0)
        self._mean: Optional[float] = None
        self._mean_abs = 1.0
        self._dc_tau = dc_tau

    def update(self, signal: float, dt: float) -> float:
        """Feed one sample; return the current gait-cycle phase in [0, 1)."""
        if self._mean is None:
            self._mean = signal
        a = min(1.0, dt / self._dc_tau)
        self._mean += a * (signal - self._mean)
        centered = signal - self._mean
        self._mean_abs += a * (abs(centered) - self._mean_abs)
        drive = centered / self._mean_abs if self._mean_abs > 1e-6 else 0.0
        self.osc.update(drive, dt)
        return self.phase

    @property
    def phase(self) -> float:
        """Gait-cycle phase in [0, 1), 0 = an arbitrary but fixed cycle event."""
        return self.osc.phase / TWO_PI

    @property
    def cadence_spm(self) -> float:
        """Cadence in steps per minute (2 steps per stride cycle)."""
        return self.osc.frequency_hz * 60.0 * 2.0

    @property
    def stride_time_s(self) -> float:
        f = self.osc.frequency_hz
        return 1.0 / f if f > 1e-6 else float("inf")

    @property
    def frequency_hz(self) -> float:
        return self.osc.frequency_hz
