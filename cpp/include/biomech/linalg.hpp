// Dependency-free linear algebra: Vec3, Hamilton quaternion, fixed-size MatN.
//
// Header-only, C++17, no Eigen and no external dependencies - the same design
// choice as the Python core, so an embedded target can drop these headers in.
// Conventions match biomech_teleop.linalg exactly:
//   * quaternions are Hamilton, scalar-first (w, x, y, z), body -> world;
//   * matrices are row-major and small (<= 12x12), inverted by Gauss-Jordan.
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace biomech {

struct Vec3 {
  double x{0}, y{0}, z{0};
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(const Vec3& a, double eps = 1e-12) {
  double n = norm(a);
  return n < eps ? Vec3{0, 0, 0} : Vec3{a.x / n, a.y / n, a.z / n};
}
inline double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

// ---------------------------------------------------------------------------
// Quaternion (Hamilton, scalar-first, unit = rotation body -> world)
// ---------------------------------------------------------------------------
struct Quat {
  double w{1}, x{0}, y{0}, z{0};
};

inline Quat qmul(const Quat& a, const Quat& b) {
  return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
          a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
          a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
          a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
inline Quat qconj(const Quat& q) { return {q.w, -q.x, -q.y, -q.z}; }
inline double qnorm(const Quat& q) {
  return std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
}
inline Quat qnormalize(const Quat& q, double eps = 1e-12) {
  double n = qnorm(q);
  return n < eps ? Quat{1, 0, 0, 0} : Quat{q.w / n, q.x / n, q.y / n, q.z / n};
}
inline Quat q_from_axis_angle(const Vec3& axis, double angle) {
  Vec3 a = normalize(axis);
  double h = 0.5 * angle, s = std::sin(h);
  return {std::cos(h), a.x * s, a.y * s, a.z * s};
}
// Exponential map: rotation vector (axis*angle) -> unit quaternion, smooth at 0.
inline Quat q_from_rotvec(const Vec3& r) {
  double theta = norm(r);
  if (theta < 1e-8) {
    double s = 0.5 - theta * theta / 48.0;
    return qnormalize({1.0 - theta * theta / 8.0, r.x * s, r.y * s, r.z * s});
  }
  double h = 0.5 * theta, s = std::sin(h) / theta;
  return {std::cos(h), r.x * s, r.y * s, r.z * s};
}
inline Vec3 q_rotate(const Quat& q, const Vec3& v) {  // q v q*  (body -> world)
  Quat qv{0, v.x, v.y, v.z};
  Quat r = qmul(qmul(q, qv), qconj(q));
  return {r.x, r.y, r.z};
}
// Shortest-arc quaternion rotating unit-ish vector a onto b (handles the
// antiparallel 180-degree case by choosing an orthogonal axis).
inline Quat q_from_two_vectors(const Vec3& a, const Vec3& b) {
  Vec3 an = normalize(a), bn = normalize(b);
  double d = clampd(dot(an, bn), -1.0, 1.0);
  if (d >= 1.0 - 1e-9) return {1, 0, 0, 0};
  if (d <= -1.0 + 1e-9) {
    Vec3 axis = cross({1, 0, 0}, an);
    if (norm(axis) < 1e-6) axis = cross({0, 1, 0}, an);
    return q_from_axis_angle(axis, M_PI);
  }
  Vec3 axis = cross(an, bn);
  return qnormalize({1.0 + d, axis.x, axis.y, axis.z});
}

inline double q_angle_between(const Quat& a, const Quat& b) {
  Quat d = qnormalize(qmul(qconj(a), b));
  double vn = norm({d.x, d.y, d.z});
  return 2.0 * std::atan2(vn, std::fabs(d.w));
}

// ---------------------------------------------------------------------------
// Fixed-size row-major matrix with just enough algebra for the estimators.
// ---------------------------------------------------------------------------
template <std::size_t R, std::size_t C>
struct Mat {
  std::array<std::array<double, C>, R> m{};
  double& at(std::size_t i, std::size_t j) { return m[i][j]; }
  double at(std::size_t i, std::size_t j) const { return m[i][j]; }

  static Mat zeros() { return Mat{}; }
};

template <std::size_t N>
inline Mat<N, N> identity(double s = 1.0) {
  Mat<N, N> out{};
  for (std::size_t i = 0; i < N; ++i) out.m[i][i] = s;
  return out;
}

template <std::size_t R, std::size_t K, std::size_t C>
inline Mat<R, C> matmul(const Mat<R, K>& a, const Mat<K, C>& b) {
  Mat<R, C> out{};
  for (std::size_t i = 0; i < R; ++i)
    for (std::size_t k = 0; k < K; ++k) {
      double aik = a.m[i][k];
      if (aik == 0.0) continue;
      for (std::size_t j = 0; j < C; ++j) out.m[i][j] += aik * b.m[k][j];
    }
  return out;
}

template <std::size_t R, std::size_t C>
inline Mat<C, R> transpose(const Mat<R, C>& a) {
  Mat<C, R> out{};
  for (std::size_t i = 0; i < R; ++i)
    for (std::size_t j = 0; j < C; ++j) out.m[j][i] = a.m[i][j];
  return out;
}

template <std::size_t R, std::size_t C>
inline Mat<R, C> operator+(const Mat<R, C>& a, const Mat<R, C>& b) {
  Mat<R, C> out{};
  for (std::size_t i = 0; i < R; ++i)
    for (std::size_t j = 0; j < C; ++j) out.m[i][j] = a.m[i][j] + b.m[i][j];
  return out;
}
template <std::size_t R, std::size_t C>
inline Mat<R, C> operator-(const Mat<R, C>& a, const Mat<R, C>& b) {
  Mat<R, C> out{};
  for (std::size_t i = 0; i < R; ++i)
    for (std::size_t j = 0; j < C; ++j) out.m[i][j] = a.m[i][j] - b.m[i][j];
  return out;
}

// Gauss-Jordan inverse with partial pivoting; throws on a singular matrix.
template <std::size_t N>
inline Mat<N, N> inverse(const Mat<N, N>& a) {
  std::array<std::array<double, 2 * N>, N> aug{};
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) aug[i][j] = a.m[i][j];
    aug[i][N + i] = 1.0;
  }
  for (std::size_t col = 0; col < N; ++col) {
    std::size_t piv = col;
    for (std::size_t r = col + 1; r < N; ++r)
      if (std::fabs(aug[r][col]) > std::fabs(aug[piv][col])) piv = r;
    if (std::fabs(aug[piv][col]) < 1e-15) throw std::runtime_error("singular matrix");
    std::swap(aug[col], aug[piv]);
    double inv = 1.0 / aug[col][col];
    for (std::size_t j = 0; j < 2 * N; ++j) aug[col][j] *= inv;
    for (std::size_t r = 0; r < N; ++r) {
      if (r == col) continue;
      double f = aug[r][col];
      if (f == 0.0) continue;
      for (std::size_t j = 0; j < 2 * N; ++j) aug[r][j] -= f * aug[col][j];
    }
  }
  Mat<N, N> out{};
  for (std::size_t i = 0; i < N; ++i)
    for (std::size_t j = 0; j < N; ++j) out.m[i][j] = aug[i][N + j];
  return out;
}

template <std::size_t N>
inline Mat<N, N> symmetrize(const Mat<N, N>& a) {
  Mat<N, N> out{};
  for (std::size_t i = 0; i < N; ++i)
    for (std::size_t j = 0; j < N; ++j) out.m[i][j] = 0.5 * (a.m[i][j] + a.m[j][i]);
  return out;
}

}  // namespace biomech
