// Quaternion Multiplicative EKF (MEKF) for IMU orientation + gyro-bias.
//
// A header-only C++17 port of biomech_teleop.imu_ekf. State is a nominal
// orientation quaternion plus gyro bias; the 6-state error [δθ, δbias] is what
// the Kalman math runs on, and it is folded back into the quaternion
// multiplicatively after each update. See the Python module and docs/math.md
// for the derivation. Frames: world z-up; a static accelerometer reads +g up.
#pragma once
#include <array>
#include <cmath>

#include "linalg.hpp"

namespace biomech {

inline Mat<3, 3> skew(const Vec3& v) {
  Mat<3, 3> s{};
  s.m = {{{0, -v.z, v.y}, {v.z, 0, -v.x}, {-v.y, v.x, 0}}};
  return s;
}

class ImuEkf {
 public:
  ImuEkf(double gyro_noise = 0.01, double gyro_bias_noise = 1e-4,
         double accel_noise = 0.5, double gravity = 9.81,
         double init_att_sigma = 0.3, double init_bias_sigma = 0.05)
      : gravity_(gravity),
        gn2_(gyro_noise * gyro_noise),
        bn2_(gyro_bias_noise * gyro_bias_noise),
        an2_(accel_noise * accel_noise) {
    for (std::size_t i = 0; i < 3; ++i) {
      P_.m[i][i] = init_att_sigma * init_att_sigma;
      P_.m[i + 3][i + 3] = init_bias_sigma * init_bias_sigma;
    }
  }

  void init_from_accel(const Vec3& accel) {
    Vec3 a = normalize(accel);
    if (norm(a) == 0.0) return;
    // rotate body-up onto the measured gravity direction, then invert to get an
    // initial body->world orientation. q_from_two_vectors handles the inverted
    // (antiparallel) case, matching the Python init exactly.
    q_ = qconj(q_from_two_vectors(Vec3{0, 0, 1}, a));
  }

  void predict(const Vec3& gyro, double dt) {
    if (dt <= 0.0) return;
    Vec3 omega = gyro - Vec3{bias_[0], bias_[1], bias_[2]};
    q_ = qnormalize(qmul(q_, q_from_rotvec(omega * dt)));

    Mat<6, 6> F = identity<6>();
    Mat<3, 3> wx = skew(omega);
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j) {
        F.m[i][j] -= wx.m[i][j] * dt;
        F.m[i][j + 3] = (i == j) ? -dt : 0.0;
      }
    Mat<6, 6> Q{};
    for (std::size_t i = 0; i < 3; ++i) {
      Q.m[i][i] = gn2_ * dt;
      Q.m[i + 3][i + 3] = bn2_ * dt;
    }
    P_ = symmetrize(matmul(matmul(F, P_), transpose(F)) + Q);
  }

  void update_accel(const Vec3& accel) {
    double mag = norm(accel);
    if (mag < 1e-6) return;
    Vec3 z = accel * (1.0 / mag);
    Vec3 h = q_rotate(qconj(q_), Vec3{0, 0, 1});  // predicted up-direction, body

    double disturbance = (mag / gravity_ - 1.0);
    double r = an2_ * (1.0 + 25.0 * disturbance * disturbance);
    Mat<3, 3> R{};
    for (std::size_t i = 0; i < 3; ++i) R.m[i][i] = r;

    Mat<3, 6> H{};
    Mat<3, 3> hx = skew(h);
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j) H.m[i][j] = hx.m[i][j];

    apply_update(Vec3{z.x - h.x, z.y - h.y, z.z - h.z}, H, R);
  }

  Quat orientation() const { return q_; }
  Vec3 bias() const { return {bias_[0], bias_[1], bias_[2]}; }

  std::array<double, 3> euler_rpy() const {
    double w = q_.w, x = q_.x, y = q_.y, z = q_.z;
    double roll = std::atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
    double sp = clampd(2 * (w * y - z * x), -1.0, 1.0);
    double pitch = std::asin(sp);
    double yaw = std::atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
    return {roll, pitch, yaw};
  }

  const Mat<6, 6>& covariance() const { return P_; }

 private:
  void apply_update(const Vec3& y, const Mat<3, 6>& H, const Mat<3, 3>& R) {
    Mat<6, 3> Ht = transpose(H);
    Mat<3, 3> S = matmul(matmul(H, P_), Ht) + R;
    Mat<6, 3> K = matmul(matmul(P_, Ht), inverse(S));

    std::array<double, 3> yv{y.x, y.y, y.z};
    std::array<double, 6> dx{};
    for (std::size_t i = 0; i < 6; ++i)
      for (std::size_t j = 0; j < 3; ++j) dx[i] += K.m[i][j] * yv[j];

    q_ = qnormalize(qmul(q_, q_from_rotvec(Vec3{dx[0], dx[1], dx[2]})));
    for (std::size_t i = 0; i < 3; ++i) bias_[i] += dx[3 + i];

    // Joseph form: P = (I-KH) P (I-KH)ᵀ + K R Kᵀ
    Mat<6, 6> KH = matmul(K, H);
    Mat<6, 6> ImKH = identity<6>() - KH;
    P_ = symmetrize(matmul(matmul(ImKH, P_), transpose(ImKH)) +
                    matmul(matmul(K, R), transpose(K)));
  }

  Quat q_{1, 0, 0, 0};
  std::array<double, 3> bias_{0, 0, 0};
  double gravity_, gn2_, bn2_, an2_;
  Mat<6, 6> P_{};
};

}  // namespace biomech
