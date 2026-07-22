// Adaptive-frequency Hopf oscillator for online gait-phase estimation (C++17).
//
// Header-only port of biomech_teleop.gait.AdaptiveOscillator:
//   ẋ = γ(μ - r²) x - ω y + ε F
//   ẏ = γ(μ - r²) y + ω x
//   ω̇ = -ε F (y / r)
// The (x, y) state settles on a limit cycle whose phase locks to a periodic
// drive F and whose frequency ω converges to the drive's frequency.
// Reference: Righetti, Buchli & Ijspeert, Physica D 216(2), 2006.
#pragma once
#include <cmath>

namespace biomech {

class AdaptiveOscillator {
 public:
  explicit AdaptiveOscillator(double freq_hz0 = 1.0, double gamma = 8.0, double mu = 1.0,
                              double coupling = 3.0)
      : x_(std::sqrt(mu)), y_(0.0), omega_(2.0 * M_PI * freq_hz0), gamma_(gamma), mu_(mu),
        eps_(coupling) {}

  void update(double f_input, double dt, int substeps = 4) {
    double h = dt / substeps;
    for (int s = 0; s < substeps; ++s) {
      double r2 = x_ * x_ + y_ * y_;
      double r = (r2 > 1e-12) ? std::sqrt(r2) : 1e-6;
      double amp = gamma_ * (mu_ - r2);
      double dx = amp * x_ - omega_ * y_ + eps_ * f_input;
      double dy = amp * y_ + omega_ * x_;
      double dw = -eps_ * f_input * (y_ / r);
      x_ += h * dx;
      y_ += h * dy;
      omega_ += h * dw;
      if (omega_ < 0.0) omega_ = 0.0;
    }
  }

  double phase() const {
    double p = std::atan2(y_, x_);
    return p < 0.0 ? p + 2.0 * M_PI : p;
  }
  double frequency_hz() const { return omega_ / (2.0 * M_PI); }
  double amplitude() const { return std::sqrt(x_ * x_ + y_ * y_); }

 private:
  double x_, y_, omega_, gamma_, mu_, eps_;
};

}  // namespace biomech
