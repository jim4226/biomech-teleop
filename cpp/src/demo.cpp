// biomech_demo: a tiny end-to-end run of the C++ core, no dependencies.
//
//   * MEKF settles a synthetic static-tilt IMU and reports the recovered angles;
//   * an adaptive oscillator locks onto a 1.1 Hz "gait" signal;
//   * a 3-link arm IK reaches a target and reports the residual.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "biomech/dls_ik.hpp"
#include "biomech/gait_oscillator.hpp"
#include "biomech/imu_ekf.hpp"

using namespace biomech;

int main() {
  std::printf("biomech-teleop  C++ core demo\n");
  std::printf("--------------------------------------------------\n");

  // 1) IMU MEKF on a synthetic static tilt (roll 0.25, pitch -0.15 rad)
  std::mt19937 rng(7);
  std::normal_distribution<double> gn(0.0, 0.005), an(0.0, 0.12);
  Quat q_true = qmul(q_from_axis_angle({0, 1, 0}, -0.15), q_from_axis_angle({1, 0, 0}, 0.25));
  Vec3 bias_true{0.02, -0.01, 0.015};
  ImuEkf ekf(0.005, 1e-4, 0.3);
  for (int i = 0; i < 4000; ++i) {
    Vec3 g_body = q_rotate(qconj(q_true), Vec3{0, 0, 9.81});
    ekf.predict({bias_true.x + gn(rng), bias_true.y + gn(rng), bias_true.z + gn(rng)}, 0.01);
    ekf.update_accel({g_body.x + an(rng), g_body.y + an(rng), g_body.z + an(rng)});
  }
  auto rpy = ekf.euler_rpy();
  std::printf("MEKF  roll/pitch  true (%.3f, %.3f)  est (%.3f, %.3f) rad\n",
              0.25, -0.15, rpy[0], rpy[1]);

  // 2) Adaptive-frequency oscillator locking to a 1.1 Hz gait signal
  AdaptiveOscillator osc(0.8);
  double t = 0.0, dt = 0.005;
  for (int i = 0; i < int(40 / dt); ++i) {
    osc.update(std::sin(2 * M_PI * 1.1 * t), dt);
    t += dt;
  }
  std::printf("AFO   stride freq true %.2f  est %.2f Hz  (cadence %.0f spm)\n",
              1.1, osc.frequency_hz(), osc.frequency_hz() * 120.0);

  // 3) DLS IK: a 3-link planar arm reaching a target
  std::vector<RevoluteJoint> js = {
      {{0, 0, 0}, {0, 0, 1}, -M_PI, M_PI},
      {{0.5, 0, 0}, {0, 0, 1}, -M_PI, M_PI},
      {{0.4, 0, 0}, {0, 0, 1}, -M_PI, M_PI}};
  SerialChain arm(js, {0.3, 0, 0});
  IKStats st;
  Vec3 target{0.6, 0.5, 0.0};
  auto q = arm.solve_ik(target, {0.1, 0.1, 0.1}, st);
  Vec3 reached = arm.fk(q);
  std::printf("IK    target (%.2f, %.2f)  reached (%.3f, %.3f)  residual %.2e m  reachable=%d\n",
              target.x, target.y, reached.x, reached.y, st.err, st.reachable);
  std::printf("--------------------------------------------------\n");
  return 0;
}
