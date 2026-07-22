// Minimal dependency-free test harness (no gtest) for the C++ core.
// Exits non-zero on any failure so CTest reports it.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "biomech/dls_ik.hpp"
#include "biomech/gait_oscillator.hpp"
#include "biomech/imu_ekf.hpp"
#include "biomech/linalg.hpp"

using namespace biomech;

static int g_failures = 0;
#define CHECK(cond, msg)                                          \
  do {                                                            \
    if (!(cond)) {                                                \
      std::printf("  FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__); \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

static Vec3 accel_at_rest(const Quat& q_true, std::mt19937& rng, double sigma) {
  std::normal_distribution<double> nd(0.0, sigma);
  Vec3 a = q_rotate(qconj(q_true), Vec3{0, 0, 9.81});
  return {a.x + nd(rng), a.y + nd(rng), a.z + nd(rng)};
}

static void test_linalg() {
  std::printf("linalg\n");
  Quat qz = q_from_axis_angle({0, 0, 1}, M_PI / 2);
  Vec3 r = q_rotate(qz, {1, 0, 0});
  CHECK(std::fabs(r.x) < 1e-9 && std::fabs(r.y - 1) < 1e-9, "90deg about z maps x->y");

  Quat qa = q_from_axis_angle({0.3, -0.5, 0.8}, 1.1);
  Vec3 v{2, -1, 0.5};
  CHECK(std::fabs(norm(q_rotate(qa, v)) - norm(v)) < 1e-9, "rotation preserves length");

  Mat<3, 3> m{};
  m.m = {{{4, 3, 0}, {3, 4, -1}, {0, -1, 4}}};
  Mat<3, 3> prod = matmul(m, inverse(m));
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      CHECK(std::fabs(prod.m[i][j] - (i == j ? 1.0 : 0.0)) < 1e-9, "inverse roundtrip");

  // shortest-arc quaternion, including the antiparallel 180-degree case
  Vec3 r2 = q_rotate(q_from_two_vectors({0, 1, 0}, {0, -1, 0}), {0, 1, 0});
  CHECK(std::fabs(r2.x) < 1e-6 && std::fabs(r2.y + 1) < 1e-6 && std::fabs(r2.z) < 1e-6,
        "q_from_two_vectors antiparallel");
}

static void test_ekf_init_inverted() {
  std::printf("imu_ekf init (inverted)\n");
  // sensor upside down: gravity reads -z. init must NOT collapse to identity;
  // the predicted body-frame up-direction must equal the measured accel dir.
  ImuEkf ekf;
  ekf.init_from_accel({0, 0, -9.81});
  Vec3 h = q_rotate(qconj(ekf.orientation()), {0, 0, 1});
  CHECK(std::fabs(h.x) < 1e-6 && std::fabs(h.y) < 1e-6 && std::fabs(h.z + 1) < 1e-6,
        "init_from_accel handles inverted gravity");
}

static void test_ekf() {
  std::printf("imu_ekf\n");
  std::mt19937 rng(1);
  std::normal_distribution<double> gn(0.0, 0.005);
  double roll_t = 0.30, pitch_t = -0.20;
  Quat q_true = qmul(q_from_axis_angle({0, 1, 0}, pitch_t), q_from_axis_angle({1, 0, 0}, roll_t));
  Vec3 bias_true{0.02, -0.015, 0.01};

  ImuEkf ekf(0.005, 1e-4, 0.3);
  std::mt19937 seed_rng(99);
  ekf.init_from_accel(accel_at_rest(q_true, seed_rng, 0.0));

  double dt = 0.01;
  for (int i = 0; i < 4000; ++i) {
    Vec3 gyro{bias_true.x + gn(rng), bias_true.y + gn(rng), bias_true.z + gn(rng)};
    ekf.predict(gyro, dt);
    ekf.update_accel(accel_at_rest(q_true, rng, 0.15));
  }
  auto rpy = ekf.euler_rpy();
  CHECK(std::fabs(rpy[0] - roll_t) < 0.03, "EKF recovers roll");
  CHECK(std::fabs(rpy[1] - pitch_t) < 0.03, "EKF recovers pitch");

  // observable (orthogonal-to-gravity) gyro-bias error is small
  Vec3 h = normalize(q_rotate(qconj(q_true), Vec3{0, 0, 9.81}));
  Vec3 berr = ekf.bias() - bias_true;
  Vec3 berr_obs = berr - h * dot(berr, h);
  CHECK(norm(berr_obs) < 0.012, "EKF recovers observable gyro bias");
}

static SerialChain planar_arm(std::vector<double> lens) {
  std::vector<RevoluteJoint> js;
  for (std::size_t i = 0; i < lens.size(); ++i) {
    Vec3 origin = (i == 0) ? Vec3{0, 0, 0} : Vec3{lens[i - 1], 0, 0};
    js.push_back({origin, {0, 0, 1}, -M_PI, M_PI});
  }
  return SerialChain(js, {lens.back(), 0, 0});
}

static void test_ik() {
  std::printf("dls_ik\n");
  // FK closed form for a planar 2R arm
  SerialChain c2 = planar_arm({0.5, 0.4});
  Vec3 ee = c2.fk({0.3, -0.7});
  double want_x = 0.5 * std::cos(0.3) + 0.4 * std::cos(0.3 - 0.7);
  double want_y = 0.5 * std::sin(0.3) + 0.4 * std::sin(0.3 - 0.7);
  CHECK(std::fabs(ee.x - want_x) < 1e-9 && std::fabs(ee.y - want_y) < 1e-9, "2R FK closed form");

  // IK reaches random reachable targets
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(-1.2, 1.2);
  SerialChain c3 = planar_arm({0.5, 0.4, 0.3});
  int misses = 0;
  for (int k = 0; k < 40; ++k) {
    std::vector<double> qt{u(rng), u(rng), u(rng)};
    Vec3 tgt = c3.fk(qt);
    IKStats st;
    c3.solve_ik(tgt, {0.1, -0.1, 0.05}, st);
    if (st.err > 1e-3) ++misses;
  }
  CHECK(misses <= 2, "IK reaches most random targets");

  IKStats un;
  c3.solve_ik({3.0, 0.0, 0.0}, {0, 0, 0}, un);
  CHECK(!un.reachable, "IK flags unreachable target");
}

static void test_gait() {
  std::printf("gait_oscillator\n");
  AdaptiveOscillator osc(0.8, 8.0, 1.0, 4.0);
  double dt = 0.005, t = 0.0, f0 = 1.3;
  for (int i = 0; i < int(40 / dt); ++i) {
    osc.update(std::sin(2 * M_PI * f0 * t), dt);
    t += dt;
  }
  CHECK(std::fabs(osc.frequency_hz() - f0) < 0.05, "AFO locks to input frequency");
}

int main() {
  test_linalg();
  test_ekf();
  test_ekf_init_inverted();
  test_ik();
  test_gait();
  if (g_failures == 0) {
    std::printf("ALL C++ CORE TESTS PASSED\n");
    return 0;
  }
  std::printf("%d C++ test(s) FAILED\n", g_failures);
  return 1;
}
