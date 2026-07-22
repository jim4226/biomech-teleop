// Serial-chain FK, geometric Jacobian, and damped-least-squares IK (C++17).
//
// Header-only port of biomech_teleop.kinematics. The DLS step only ever needs a
// 3x3 inverse - (J Jᵀ + λ² I)⁻¹ - so the Jacobian is kept as N position columns
// (axis_i × (p_ee - p_i)) and never materialised as a dynamic matrix.
#pragma once
#include <cmath>
#include <cstddef>
#include <vector>

#include "linalg.hpp"

namespace biomech {

struct RevoluteJoint {
  Vec3 origin;   // translation from the previous frame (that frame's coords)
  Vec3 axis;     // rotation axis (unit), fixed in the previous frame
  double lower{-M_PI};
  double upper{M_PI};
};

struct IKStats {
  double err{0};
  int iters{0};
  double manip{0};
  bool reachable{false};
};

class SerialChain {
 public:
  SerialChain(std::vector<RevoluteJoint> joints, Vec3 ee_offset = {0, 0, 0})
      : joints_(std::move(joints)), ee_offset_(ee_offset) {}

  std::size_t n() const { return joints_.size(); }

  std::vector<double> clamp_to_limits(std::vector<double> q) const {
    for (std::size_t i = 0; i < q.size(); ++i)
      q[i] = clampd(q[i], joints_[i].lower, joints_[i].upper);
    return q;
  }

  void fk_frames(const std::vector<double>& q, std::vector<Vec3>& joint_pos,
                 std::vector<Vec3>& joint_axis, Vec3& ee) const {
    Vec3 cur_pos{0, 0, 0};
    Quat cur_rot{1, 0, 0, 0};
    joint_pos.clear();
    joint_axis.clear();
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      Vec3 p_i = cur_pos + q_rotate(cur_rot, joints_[i].origin);
      Vec3 axis_w = q_rotate(cur_rot, joints_[i].axis);
      joint_pos.push_back(p_i);
      joint_axis.push_back(axis_w);
      cur_rot = qnormalize(qmul(cur_rot, q_from_axis_angle(joints_[i].axis, q[i])));
      cur_pos = p_i;
    }
    ee = cur_pos + q_rotate(cur_rot, ee_offset_);
  }

  Vec3 fk(const std::vector<double>& q) const {
    std::vector<Vec3> jp, ja;
    Vec3 ee;
    fk_frames(q, jp, ja, ee);
    return ee;
  }

  double manipulability(const std::vector<double>& q) const {
    std::vector<Vec3> jp, ja;
    Vec3 ee;
    fk_frames(q, jp, ja, ee);
    Mat<3, 3> JJt = jjt(ja, jp, ee);
    return std::sqrt(std::fmax(0.0, det3(JJt)));
  }

  std::vector<double> solve_ik(const Vec3& target, std::vector<double> q0, IKStats& stats,
                               double damping = 0.06, int max_iters = 60, double tol = 1e-4,
                               double step_clamp = 0.20, double reach_tol = 0.02) const {
    std::vector<double> q = clamp_to_limits(std::move(q0));
    double lam2 = damping * damping;
    double err = 1e300, manip = 0.0;
    int it = 0;
    std::vector<Vec3> jp, ja;
    Vec3 ee;
    for (it = 1; it <= max_iters; ++it) {
      fk_frames(q, jp, ja, ee);
      Vec3 e = target - ee;
      err = norm(e);
      if (err < tol) break;

      std::vector<Vec3> cols(joints_.size());
      for (std::size_t i = 0; i < joints_.size(); ++i) cols[i] = cross(ja[i], ee - jp[i]);

      Mat<3, 3> A{};
      for (const Vec3& c : cols) {
        A.m[0][0] += c.x * c.x; A.m[0][1] += c.x * c.y; A.m[0][2] += c.x * c.z;
        A.m[1][1] += c.y * c.y; A.m[1][2] += c.y * c.z; A.m[2][2] += c.z * c.z;
      }
      A.m[1][0] = A.m[0][1]; A.m[2][0] = A.m[0][2]; A.m[2][1] = A.m[1][2];
      manip = std::sqrt(std::fmax(0.0, det3(A)));
      for (std::size_t d = 0; d < 3; ++d) A.m[d][d] += lam2;

      Mat<3, 3> Ainv = inverse(A);
      Vec3 y{Ainv.m[0][0] * e.x + Ainv.m[0][1] * e.y + Ainv.m[0][2] * e.z,
             Ainv.m[1][0] * e.x + Ainv.m[1][1] * e.y + Ainv.m[1][2] * e.z,
             Ainv.m[2][0] * e.x + Ainv.m[2][1] * e.y + Ainv.m[2][2] * e.z};

      std::vector<double> dq(joints_.size());
      double biggest = 0.0;
      for (std::size_t i = 0; i < joints_.size(); ++i) {
        dq[i] = dot(cols[i], y);
        biggest = std::fmax(biggest, std::fabs(dq[i]));
      }
      double sc = (biggest > step_clamp) ? step_clamp / biggest : 1.0;
      for (std::size_t i = 0; i < joints_.size(); ++i) q[i] += dq[i] * sc;
      q = clamp_to_limits(std::move(q));
    }
    stats = {err, it, manip, err < reach_tol};
    return q;
  }

 private:
  static double det3(const Mat<3, 3>& m) {
    return m.m[0][0] * (m.m[1][1] * m.m[2][2] - m.m[1][2] * m.m[2][1]) -
           m.m[0][1] * (m.m[1][0] * m.m[2][2] - m.m[1][2] * m.m[2][0]) +
           m.m[0][2] * (m.m[1][0] * m.m[2][1] - m.m[1][1] * m.m[2][0]);
  }
  static Mat<3, 3> jjt(const std::vector<Vec3>& ja, const std::vector<Vec3>& jp, const Vec3& ee) {
    Mat<3, 3> A{};
    for (std::size_t i = 0; i < ja.size(); ++i) {
      Vec3 c = cross(ja[i], ee - jp[i]);
      A.m[0][0] += c.x * c.x; A.m[0][1] += c.x * c.y; A.m[0][2] += c.x * c.z;
      A.m[1][1] += c.y * c.y; A.m[1][2] += c.y * c.z; A.m[2][2] += c.z * c.z;
    }
    A.m[1][0] = A.m[0][1]; A.m[2][0] = A.m[0][2]; A.m[2][1] = A.m[1][2];
    return A;
  }

  std::vector<RevoluteJoint> joints_;
  Vec3 ee_offset_;
};

}  // namespace biomech
