// ZYX Euler angles, BODY (FRD) and NED.
//
// phi, theta, psi are roll, pitch and yaw of the BODY frame relative to NED, in radians. R_bn rotates a BODY vector
// to NED.
//
// Equations:
// - R_bn = Rz(psi) Ry(theta) Rx(phi) (Fossen 2011, eqs. 2.16, 2.18, p. 22); R_nb = R_bn^T (eq. 2.17, p. 22);
//   v_ned = R_bn v_body, v_body = R_bn^T v_ned (eqs. 2.20, 2.24, p. 24).
// - Euler angles from R_bn: c = sqrt(R32^2 + R33^2) = cos(theta), theta = atan2(-R31, c) (the tan form of eq. 2.79,
//   which needs no clamp of an asin argument), phi = atan2(R32, R33), psi = atan2(R21, R11) (Fossen 2011,
//   Algorithm 2.3, eqs. 2.77-2.80, p. 33). For c <= sqrt(eps) the branch phi = 0, psi = atan2(-R12, R22) is used
//   (eq. 2.18 with phi = 0): the error u / c of the regular branch balances the O(c) error of this branch at
//   c ~ sqrt(u), with eps the machine epsilon of the scalar.
// - T(phi, theta) = [[1, s_phi t_theta, c_phi t_theta], [0, c_phi, -s_phi], [0, s_phi / c_theta, c_phi / c_theta]]
//   and its inverse (Fossen 2011, eqs. 2.27-2.28, p. 25). |cos(theta)| is bounded below at 1e-12 (sign kept, + at
//   0), so T is finite at theta = +-pi/2; T^-1 has no singularity.
// - R_dot = R S(omega) (Fossen 2011, Theorem 2.2, eq. 2.33, p. 25); one step R(t + dt) = R(t) R(omega dt)
//   (eqs. 2.36-2.39, p. 26).
// - Derivatives of R_bn v, R_bn^T v and T omega with respect to the angles, from d(R(beta)) = R S(e) d(beta) for a
//   rotation about the fixed axis e (Fossen 2011, eq. 2.33, p. 25) and the entries of eq. 2.28.
// - J(eta) = diag(R_bn, T), eta_dot = J(eta) nu (Fossen 2011, eq. 2.40, p. 26); nu = J^-1(eta) eta_dot.
//
// References:
// - Fossen, T. I. (2011). Handbook of Marine Craft Hydrodynamics and Motion Control. Wiley. Section 2.2.1,
//   eqs. 2.11-2.40, pp. 21-26; section 2.2.4, eqs. 2.77-2.80, p. 33.
#pragma once

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>

#include <Eigen/Core>

#include "more_transformations/angles.hpp"
#include "more_transformations/detail/checks.hpp"
#include "more_transformations/rotations.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::euler {

/// ZYX Euler angles: roll phi, pitch theta, yaw psi [rad].
template <class S>
struct EulerAngles {
  S phi;
  S theta;
  S psi;
};

namespace detail {

template <class S>
Mat3<S> R_from_trig(S cphi, S sphi, S cth, S sth, S cpsi, S spsi) noexcept {
  Mat3<S> R;  // (Fossen 2011, eq. 2.18, p. 22)
  R << cpsi * cth, -spsi * cphi + cpsi * sth * sphi, spsi * sphi + cpsi * cphi * sth,  //
      spsi * cth, cpsi * cphi + sphi * sth * spsi, -cpsi * sphi + sth * spsi * cphi,   //
      -sth, cth * sphi, cth * cphi;
  return R;
}

/// cos(theta) bounded below at 1e-12 in magnitude, sign kept (+ at 0).
template <class S>
S cos_guarded(S c) noexcept {
  if (std::abs(c) > S(1e-12)) return c;
  if (c == S(0)) return S(1e-12);
  return std::copysign(S(1e-12), c);
}

/// The gimbal switch of from_entries: sqrt(eps), 1.49e-8 for double.
template <class S>
S gimbal_tol() noexcept {
  return std::sqrt(std::numeric_limits<S>::epsilon());
}

/// ZYX Euler angles from the entries of R_bn (Fossen 2011, Algorithm 2.3, eqs. 2.77-2.80, p. 33).
template <class S>
EulerAngles<S> from_entries(S r11, S r12, S r21, S r22, S r31, S r32, S r33) noexcept {
  const S c = std::sqrt(r32 * r32 + r33 * r33);
  const S theta = std::atan2(-r31, c);  // eq. 2.79, tan form; c = cos(theta) from eq. 2.77
  if (c > gimbal_tol<S>()) {
    return {angles::ssa(std::atan2(r32, r33)), theta, angles::ssa(std::atan2(r21, r11))};  // eqs. 2.78, 2.80
  }
  return {S(0), theta, angles::ssa(std::atan2(-r12, r22))};  // eq. 2.18 with phi = 0
}

/// omega of a 3-vector (the angular rate) or a 6-vector (a twist [v; omega]).
template <class D>
Vec3<typename D::Scalar> angular_rate(const Eigen::MatrixBase<D>& nu) {
  constexpr int N = D::SizeAtCompileTime;
  static_assert(N == Eigen::Dynamic || N == 3 || N == 6, "nu must have 3 or 6 elements");
  if constexpr (N == 3) {
    return more_transformations::detail::vec<3>(nu, "nu");
  } else if constexpr (N == 6) {
    return more_transformations::detail::vec<6>(nu, "nu").template tail<3>();
  } else {
    if (nu.size() == 3) return more_transformations::detail::vec<3>(nu, "nu");
    if (nu.size() == 6) return more_transformations::detail::vec<6>(nu, "nu").template tail<3>();
    throw std::invalid_argument("nu must have 3 or 6 elements");
  }
}

}  // namespace detail

/// Rotation matrix BODY to NED, Rz(psi) Ry(theta) Rx(phi) (Fossen 2011, eqs. 2.16, 2.18, p. 22).
template <class S>
Mat3<S> R_bn(S phi, S theta, S psi) noexcept {
  more_transformations::detail::check_scalar<S>();
  return detail::R_from_trig(std::cos(phi), std::sin(phi), std::cos(theta), std::sin(theta), std::cos(psi),
                             std::sin(psi));
}

/// Rotation matrix NED to BODY, R_bn^T (Fossen 2011, eq. 2.17, p. 22).
template <class S>
Mat3<S> R_nb(S phi, S theta, S psi) noexcept {
  return R_bn(phi, theta, psi).transpose();
}

/// Third row of R_bn, [-sin(theta), cos(theta) sin(phi), cos(theta) cos(phi)]: the direction of gravity in BODY
/// (Fossen 2011, eq. 2.18, p. 22).
template <class S>
Vec3<S> R_bn_row3(S phi, S theta) noexcept {
  more_transformations::detail::check_scalar<S>();
  const S cth = std::cos(theta);
  return Vec3<S>(-std::sin(theta), cth * std::sin(phi), cth * std::cos(phi));
}

/// ZYX Euler angles of a BODY-to-NED rotation matrix; phi and psi in (-pi, pi], theta in [-pi/2, pi/2]
/// (Fossen 2011, Algorithm 2.3, eqs. 2.77-2.80, p. 33). theta = atan2(-R31, c) is finite for an entry R31 that
/// passes +-1 by round-off. Near theta = +-pi/2 (c <= sqrt(eps)) phi = 0 and psi takes the whole rotation.
template <class D>
EulerAngles<typename D::Scalar> from_R_bn(const Eigen::MatrixBase<D>& R) {
  const auto M = more_transformations::detail::mat<3, 3>(R, "R");
  return detail::from_entries(M(0, 0), M(0, 1), M(1, 0), M(1, 1), M(2, 0), M(2, 1), M(2, 2));
}

/// Rotate a vector from BODY to NED, R_bn v (Fossen 2011, eq. 2.20, p. 24).
template <class D>
Vec3<typename D::Scalar> body_to_ned(const Eigen::MatrixBase<D>& v, typename D::Scalar phi, typename D::Scalar theta,
                                     typename D::Scalar psi) {
  return R_bn(phi, theta, psi) * more_transformations::detail::vec<3>(v, "v");
}

/// Rotate a vector from NED to BODY, R_bn^T v (Fossen 2011, eq. 2.24, p. 24).
template <class D>
Vec3<typename D::Scalar> ned_to_body(const Eigen::MatrixBase<D>& v, typename D::Scalar phi, typename D::Scalar theta,
                                     typename D::Scalar psi) {
  return R_nb(phi, theta, psi) * more_transformations::detail::vec<3>(v, "v");
}

/// Matrix T from the BODY angular velocity to the Euler rates (Fossen 2011, eq. 2.28, p. 25); |cos(theta)| is
/// bounded below at 1e-12, so the entries stay finite (of order 1e12) at theta = +-pi/2.
template <class S>
Mat3<S> T_euler(S phi, S theta) noexcept {
  more_transformations::detail::check_scalar<S>();
  const S sphi = std::sin(phi), cphi = std::cos(phi), sth = std::sin(theta);
  const S c = detail::cos_guarded(std::cos(theta));
  const S t = sth / c;
  Mat3<S> T;
  T << S(1), sphi * t, cphi * t, S(0), cphi, -sphi, S(0), sphi / c, cphi / c;
  return T;
}

/// Matrix T^-1 from the Euler rates to the BODY angular velocity (Fossen 2011, eqs. 2.27-2.28, p. 25).
template <class S>
Mat3<S> T_euler_inv(S phi, S theta) noexcept {
  more_transformations::detail::check_scalar<S>();
  const S sphi = std::sin(phi), cphi = std::cos(phi), sth = std::sin(theta), cth = std::cos(theta);
  Mat3<S> T;
  T << S(1), S(0), -sth, S(0), cphi, cth * sphi, S(0), -sphi, cth * cphi;
  return T;
}

/// 6 x 6 kinematic matrix J(eta) = diag(R_bn, T) (Fossen 2011, eq. 2.40, p. 26).
template <class S>
Mat6<S> J_body_to_eta(S phi, S theta, S psi) noexcept {
  Mat6<S> J = Mat6<S>::Zero();
  J.template block<3, 3>(0, 0) = R_bn(phi, theta, psi);
  J.template block<3, 3>(3, 3) = T_euler(phi, theta);
  return J;
}

/// 6 x 6 matrix J^-1(eta) = diag(R_bn^T, T^-1) (Fossen 2011, eq. 2.40, p. 26).
template <class S>
Mat6<S> J_eta_to_body(S phi, S theta, S psi) noexcept {
  Mat6<S> J = Mat6<S>::Zero();
  J.template block<3, 3>(0, 0) = R_nb(phi, theta, psi);
  J.template block<3, 3>(3, 3) = T_euler_inv(phi, theta);
  return J;
}

/// Rates of the generalised position eta = (n, e, d, phi, theta, psi) from the BODY twist nu, J(eta) nu
/// (Fossen 2011, eq. 2.40, p. 26).
template <class DE, class DN>
Vec6<typename DE::Scalar> eta_dot(const Eigen::MatrixBase<DE>& eta, const Eigen::MatrixBase<DN>& nu) {
  const auto e = more_transformations::detail::vec<6>(eta, "eta");
  return J_body_to_eta(e(3), e(4), e(5)) * more_transformations::detail::vec<6>(nu, "nu");
}

/// BODY twist from the rates of the generalised position, J^-1(eta) eta_dot (Fossen 2011, eqs. 2.24, 2.27,
/// pp. 24-25).
template <class DE, class DD>
Vec6<typename DE::Scalar> nu_from_eta_dot(const Eigen::MatrixBase<DE>& eta, const Eigen::MatrixBase<DD>& eta_dot_) {
  const auto e = more_transformations::detail::vec<6>(eta, "eta");
  return J_eta_to_body(e(3), e(4), e(5)) * more_transformations::detail::vec<6>(eta_dot_, "eta_dot");
}

/// Time derivative of R_bn, R_bn(eta) S(omega), with omega the angular part of nu (Fossen 2011, eq. 2.33, p. 25).
template <class DE, class DN>
Mat3<typename DE::Scalar> R_bn_dot(const Eigen::MatrixBase<DE>& eta, const Eigen::MatrixBase<DN>& nu) {
  const auto e = more_transformations::detail::vec<6>(eta, "eta");
  const auto n = more_transformations::detail::vec<6>(nu, "nu");
  return R_bn(e(3), e(4), e(5)) * rotations::skew(n.template tail<3>());
}

/// One step of the rotation kinematics R(t + dt) = R(t) exp(S(omega dt)), followed by rotations::normalize with
/// `step` (Fossen 2011, eqs. 2.36-2.39, p. 26). nu is the angular rate (3 elements) or the twist [v; omega] (6).
/// Throws std::domain_error as rotations::normalize does.
template <class DR, class DN>
Mat3<typename DR::Scalar> integrate_R_bn(const Eigen::MatrixBase<DR>& R, const Eigen::MatrixBase<DN>& nu,
                                         typename DR::Scalar dt, std::optional<long> step = std::nullopt) {
  const Vec3<typename DR::Scalar> omega = detail::angular_rate(nu);
  const auto M = more_transformations::detail::mat<3, 3>(R, "R");
  return rotations::normalize(M * rotations::from_rotation_vector(omega * dt), step);
}

/// Jacobian d(R_bn v)/d(phi, theta, psi), 3 x 3 with one column per angle: Rz Ry (e1 x Rx v), Rz (e2 x Ry Rx v),
/// e3 x R_bn v (Fossen 2011, eq. 2.33, p. 25, applied to each elementary rotation).
template <class D>
Mat3<typename D::Scalar> R_bn_jacobian(const Eigen::MatrixBase<D>& v, typename D::Scalar phi, typename D::Scalar theta,
                                       typename D::Scalar psi) {
  using S = typename D::Scalar;
  const Vec3<S> w = more_transformations::detail::vec<3>(v, "v");
  const Vec3<S> e1 = Vec3<S>::UnitX(), e2 = Vec3<S>::UnitY(), e3 = Vec3<S>::UnitZ();
  const Mat3<S> Rx = rotations::Rx(phi), Ry = rotations::Ry(theta), Rz = rotations::Rz(psi);
  const Vec3<S> x = Rx * w;
  const Vec3<S> y = Ry * x;
  Mat3<S> J;
  J.col(0) = Rz * (Ry * e1.cross(x));
  J.col(1) = Rz * e2.cross(y);
  J.col(2) = e3.cross(Rz * y);
  return J;
}

/// Jacobian d(R_bn^T v)/d(phi, theta, psi), 3 x 3 with one column per angle (Fossen 2011, eq. 2.33, p. 25).
template <class D>
Mat3<typename D::Scalar> R_nb_jacobian(const Eigen::MatrixBase<D>& v, typename D::Scalar phi, typename D::Scalar theta,
                                       typename D::Scalar psi) {
  using S = typename D::Scalar;
  const Vec3<S> w = more_transformations::detail::vec<3>(v, "v");
  const Vec3<S> e1 = Vec3<S>::UnitX(), e2 = Vec3<S>::UnitY(), e3 = Vec3<S>::UnitZ();
  const Mat3<S> Rxt = rotations::Rx(phi).transpose(), Ryt = rotations::Ry(theta).transpose(),
                Rzt = rotations::Rz(psi).transpose();
  const Vec3<S> z = Rzt * w;
  const Vec3<S> y = Ryt * z;
  Mat3<S> J;
  J.col(0) = -e1.cross(Vec3<S>(Rxt * y));
  J.col(1) = Rxt * Vec3<S>(-e2.cross(y));
  J.col(2) = Rxt * (Ryt * Vec3<S>(-e3.cross(z)));
  return J;
}

/// Jacobian d(T(phi, theta) omega)/d(phi, theta, psi), 3 x 3 (the psi column is zero), from the entries of
/// Fossen (2011), eq. 2.28, p. 25. In the guard band |cos(theta)| <= 1e-12 the bounded cosine is a constant, so the
/// theta derivatives are those of the guarded T.
template <class D>
Mat3<typename D::Scalar> T_euler_jacobian(const Eigen::MatrixBase<D>& omega, typename D::Scalar phi,
                                          typename D::Scalar theta) {
  using S = typename D::Scalar;
  const Vec3<S> w = more_transformations::detail::vec<3>(omega, "omega");
  const S sp = std::sin(phi), cp = std::cos(phi), st = std::sin(theta), c0 = std::cos(theta);
  const bool inside = std::abs(c0) > S(1e-12);
  const S c = inside ? c0 : std::copysign(S(1e-12), c0 == S(0) ? S(1) : c0);
  const S t = st / c;
  Mat3<S> dT_phi, dT_theta;
  dT_phi << S(0), cp * t, -sp * t, S(0), -sp, -cp, S(0), cp / c, -sp / c;
  dT_theta << S(0), inside ? sp / (c * c) : sp * c0 / c, inside ? cp / (c * c) : cp * c0 / c,  //
      S(0), S(0), S(0),                                                                       //
      S(0), inside ? sp * t / c : S(0), inside ? cp * t / c : S(0);
  Mat3<S> J;
  J.col(0) = dT_phi * w;
  J.col(1) = dT_theta * w;
  J.col(2).setZero();
  return J;
}

/// Velocity relative to the water, nu - [R_bn^T v_c; 0]: the BODY twist minus the current v_c (NED) in BODY.
template <class DN, class DC>
Vec6<typename DN::Scalar> relative_velocity(const Eigen::MatrixBase<DN>& nu, const Eigen::MatrixBase<DC>& v_c,
                                            typename DN::Scalar phi, typename DN::Scalar theta, typename DN::Scalar psi) {
  using S = typename DN::Scalar;
  Vec6<S> out = more_transformations::detail::vec<6>(nu, "nu");
  out.template head<3>() -= ned_to_body(v_c, phi, theta, psi);
  return out;
}

}  // namespace more_transformations::euler
