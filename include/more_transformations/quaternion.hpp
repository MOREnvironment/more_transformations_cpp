// Unit quaternions q = (w, x, y, z), scalar first, BODY and NED.
//
// The quaternion q = [eta, eps] of the rotation BODY to NED has the scalar part eta and the vector part eps.
// Rotation matrices are BODY to NED. ROS messages store (x, y, z, w): to_xyzw and from_xyzw reorder.
//
// Equations:
// - eta = cos(beta/2), eps = lambda sin(beta/2), q^T q = 1 (Fossen 2011, eqs. 2.51-2.55, p. 28); normalisation
//   q / |q| (Fossen 2011, Algorithm 2.1, step 3, p. 31).
// - R(q) = I + 2 eta S(eps) + 2 S(eps)^2 (Fossen 2011, eq. 2.56, p. 28); v_ned = R(q) v_body (eq. 2.57, p. 28).
// - q from R: Shepperd's extraction (Fossen 2011, Algorithm 2.2, p. 32), canonical form eta >= 0.
// - q_dot = T(q) omega, T(q) = 1/2 [-eps^T; eta I + S(eps)] (Fossen 2011, eqs. 2.62-2.63, p. 29, and 2.68, p. 30);
//   J(q) = diag(R(q), T(q)) (eq. 2.69, p. 30). For a unit q, T^T T = I/4 (from eq. 2.63 and q^T q = 1), so the
//   pseudo-inverse of J(q) is diag(R(q)^T, 4 T(q)^T).
// - Euler step q + h T(q) omega and normalisation (Fossen 2011, Algorithm 2.1, eq. 2.71, p. 31); feedback
//   q_dot = T(q) omega + gamma/2 (1 - q^T q) q (eq. 2.73, p. 31).
// - Product q1 x q2 = [eta1 eta2 - eps1^T eps2; eta1 eps2 + eta2 eps1 + S(eps1) eps2] (Fossen 2011, eq. 11.278,
//   p. 338); conjugate [eta, -eps].
// - Rotation vector and Gibbs vector: Sola (2017), eqs. 101, 105-106, pp. 22-23. Error q_ref* x q and its angle
//   2 atan2(|v|, |w|): Sola (2017), eqs. 104-105, 124-125; q_dot = 1/2 Omega(omega) q with Omega of eq. 199.
// - slerp(q1, q2, t) = q1 (q1* x q2)^t (Shoemake 1985, sec. 3.3, p. 248), the power evaluated through
//   sin(t phi) / sin(phi) = t sinc(t phi) / sinc(phi), finite and exact as phi -> 0.
// - mean: the principal eigenvector of sum_i w_i q_i q_i^T (Markley et al. 2007).
//
// References:
// - Fossen, T. I. (2011). Handbook of Marine Craft Hydrodynamics and Motion Control. Wiley. Eqs. 2.51-2.73 and
//   Algorithms 2.1-2.2, pp. 28-32; eq. 11.278, p. 338.
// - Sola, J. (2017). Quaternion kinematics for the error-state Kalman filter. arXiv:1711.02508.
// - Shoemake, K. (1985). Animating rotation with quaternion curves. SIGGRAPH Computer Graphics, 19(3), 245-254.
// - Markley, F. L., Cheng, Y., Crassidis, J. L. and Oshman, Y. (2007). Averaging quaternions. Journal of Guidance,
//   Control, and Dynamics, 30(4), 1193-1197.
#pragma once

#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include "more_transformations/detail/checks.hpp"
#include "more_transformations/detail/shepperd.hpp"
#include "more_transformations/euler.hpp"
#include "more_transformations/rotations.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::quaternion {

namespace detail {

template <class D>
Vec4<typename D::Scalar> q4(const Eigen::MatrixBase<D>& q, const char* name) {
  return more_transformations::detail::vec<4>(q, name);
}

template <class S>
S sinc(S x) noexcept {
  return x == S(0) ? S(1) : std::sin(x) / x;
}

/// Hamilton product of two (w, x, y, z) quaternions (Fossen 2011, eq. 11.278, p. 338).
template <class S>
Vec4<S> product(const Vec4<S>& a, const Vec4<S>& b) noexcept {
  const Vec3<S> e1 = a.template tail<3>(), e2 = b.template tail<3>();
  Vec4<S> out;
  out(0) = a(0) * b(0) - (e1(0) * e2(0) + e1(1) * e2(1) + e1(2) * e2(2));
  out.template tail<3>() = a(0) * e2 + b(0) * e1 + rotations::skew(e1) * e2;
  return out;
}

template <class S>
Vec4<S> conj(const Vec4<S>& q) noexcept {
  return Vec4<S>(q(0), -q(1), -q(2), -q(3));
}

template <class S>
Vec4<S> unit(const Vec4<S>& q) {
  const S n = q.norm();
  if (n < S(1e-15)) throw std::invalid_argument("Zero-norm quaternion.");
  return q / n;
}

template <class S>
Mat43<S> T_of(const Vec4<S>& q) noexcept {
  Mat43<S> T;
  T.row(0) = -q.template tail<3>().transpose();
  T.template bottomRows<3>() = q(0) * Mat3<S>::Identity() + rotations::skew(q.template tail<3>());
  return S(0.5) * T;
}

template <class S>
Mat3<S> R_of_unit(const Vec4<S>& q) noexcept {
  const Mat3<S> Sx = rotations::skew(q.template tail<3>());
  return Mat3<S>::Identity() + (S(2) * q(0)) * Sx + S(2) * (Sx * Sx);  // (Fossen 2011, eq. 2.56, p. 28)
}

/// The quaternion part of a pose eta = (n, e, d, w, x, y, z) or of a quaternion (4 elements).
template <class D>
Vec4<typename D::Scalar> of_pose(const Eigen::MatrixBase<D>& eta) {
  constexpr int N = D::SizeAtCompileTime;
  static_assert(N == Eigen::Dynamic || N == 4 || N == 7, "eta must have 7 or 4 elements");
  if constexpr (N == 4) {
    return q4(eta, "eta");
  } else if constexpr (N == 7) {
    return more_transformations::detail::vec<7>(eta, "eta").template tail<4>();
  } else {
    if (eta.size() == 4) return q4(eta, "eta");
    if (eta.size() == 7) return more_transformations::detail::vec<7>(eta, "eta").template tail<4>();
    throw std::invalid_argument("eta must have 7 or 4 elements");
  }
}

template <class T, class = void>
struct has_xyzw : std::false_type {};
template <class T>
struct has_xyzw<T, std::void_t<decltype(std::declval<T&>().x), decltype(std::declval<T&>().y),
                               decltype(std::declval<T&>().z), decltype(std::declval<T&>().w)>> : std::true_type {};

}  // namespace detail

/// Normalise a quaternion to unit length (Fossen 2011, Algorithm 2.1, step 3, p. 31).
/// Throws std::invalid_argument if |q| < 1e-15.
template <class D>
Quat<typename D::Scalar> normalize(const Eigen::MatrixBase<D>& q) {
  return detail::unit(detail::q4(q, "q"));
}

/// Conjugate q* = [eta, -eps].
template <class D>
Quat<typename D::Scalar> conjugate(const Eigen::MatrixBase<D>& q) {
  return detail::conj(detail::q4(q, "q"));
}

/// Hamilton product q1 x q2 (Fossen 2011, eq. 11.278, p. 338).
template <class D1, class D2>
Quat<typename D1::Scalar> multiply(const Eigen::MatrixBase<D1>& q1, const Eigen::MatrixBase<D2>& q2) {
  return detail::product(detail::q4(q1, "q1"), detail::q4(q2, "q2"));
}

/// Shortest-arc unit quaternion that rotates the direction of a onto the direction of b, [1 + a.b, a x b]
/// normalised for unit a and b; for antiparallel vectors a half turn about an axis orthogonal to a
/// (a x e1, or a x e2 when a is along e1). Throws std::invalid_argument for a zero vector.
template <class DA, class DB>
Quat<typename DA::Scalar> between_vectors(const Eigen::MatrixBase<DA>& a_, const Eigen::MatrixBase<DB>& b_) {
  using S = typename DA::Scalar;
  Vec3<S> a = more_transformations::detail::vec<3>(a_, "a");
  Vec3<S> b = more_transformations::detail::vec<3>(b_, "b");
  const S na = a.norm(), nb = b.norm();
  if (na < S(1e-15) || nb < S(1e-15)) throw std::invalid_argument("between_vectors requires non-zero vectors");
  a /= na;
  b /= nb;
  const S d = a(0) * b(0) + a(1) * b(1) + a(2) * b(2);
  if (S(1) + d < more_transformations::detail::rounding_tol<S>(1e-14)) {
    Vec3<S> axis = a.cross(Vec3<S>::UnitX());
    if (axis.norm() < S(1e-6)) axis = a.cross(Vec3<S>::UnitY());
    axis /= axis.norm();
    return Quat<S>(S(0), axis(0), axis(1), axis(2));
  }
  Quat<S> q;
  q(0) = S(1) + d;
  q.template tail<3>() = a.cross(b);
  return q / q.norm();  // unit length (Fossen 2011, eq. 2.55, p. 28)
}

/// BODY-to-NED rotation matrix of a quaternion, normalised first (Fossen 2011, eq. 2.56, p. 28).
/// Throws std::invalid_argument if |q| < 1e-15.
template <class D>
Mat3<typename D::Scalar> R_bn(const Eigen::MatrixBase<D>& q) {
  return detail::R_of_unit(detail::unit(detail::q4(q, "q")));
}

/// NED-to-BODY rotation matrix, R_bn(q)^T. Throws std::invalid_argument if |q| < 1e-15.
template <class D>
Mat3<typename D::Scalar> R_nb(const Eigen::MatrixBase<D>& q) {
  return R_bn(q).transpose();
}

/// Unit quaternion of a BODY-to-NED rotation matrix, Shepperd's method, canonical form w >= 0 (Fossen 2011,
/// Algorithm 2.2, p. 32).
template <class D>
Quat<typename D::Scalar> from_R_bn(const Eigen::MatrixBase<D>& R) {
  return more_transformations::detail::shepperd(more_transformations::detail::mat<3, 3>(R, "R"));
}

/// Unit quaternion of ZYX Euler angles, by the half-angle products; the quaternion Shepperd's extraction gives from
/// the rotation of Fossen (2011), eq. 2.18, p. 22 (Algorithm 2.2, p. 32). Normalised against round-off.
template <class S>
Quat<S> from_euler(S phi, S theta, S psi) noexcept {
  more_transformations::detail::check_scalar<S>();
  const S cphi = std::cos(phi / S(2)), sphi = std::sin(phi / S(2));
  const S cth = std::cos(theta / S(2)), sth = std::sin(theta / S(2));
  const S cpsi = std::cos(psi / S(2)), spsi = std::sin(psi / S(2));
  Quat<S> q(cphi * cth * cpsi + sphi * sth * spsi, sphi * cth * cpsi - cphi * sth * spsi,
            cphi * sth * cpsi + sphi * cth * spsi, cphi * cth * spsi - sphi * sth * cpsi);
  return q / q.norm();
}

/// ZYX Euler angles of a quaternion, normalised first: the entries of R(q) (Fossen 2011, eq. 2.58, p. 29) go to the
/// extraction of euler::from_R_bn (Algorithm 2.3, eqs. 2.77-2.80, p. 33). A zero quaternion gives nan, as in Python.
template <class D>
euler::EulerAngles<typename D::Scalar> to_euler(const Eigen::MatrixBase<D>& q_) {
  using S = typename D::Scalar;
  const Vec4<S> q0 = detail::q4(q_, "q");
  const Vec4<S> q = q0 / q0.norm();
  const S eta = q(0), e1 = q(1), e2 = q(2), e3 = q(3);
  return euler::detail::from_entries(S(1) - S(2) * (e2 * e2 + e3 * e3), S(2) * (e1 * e2 - eta * e3),
                                     S(2) * (e1 * e2 + eta * e3), S(1) - S(2) * (e1 * e1 + e3 * e3),
                                     S(2) * (e1 * e3 - eta * e2), S(2) * (e2 * e3 + eta * e1),
                                     S(1) - S(2) * (e1 * e1 + e2 * e2));
}

/// Rotate a BODY vector to NED, R(q) v (Fossen 2011, eq. 2.57, p. 28). Throws std::invalid_argument if |q| < 1e-15.
template <class DV, class DQ>
Vec3<typename DV::Scalar> body_to_ned(const Eigen::MatrixBase<DV>& v, const Eigen::MatrixBase<DQ>& q) {
  return R_bn(q) * more_transformations::detail::vec<3>(v, "v");
}

/// Rotate a NED vector to BODY, R(q)^T v. Throws std::invalid_argument if |q| < 1e-15.
template <class DV, class DQ>
Vec3<typename DV::Scalar> ned_to_body(const Eigen::MatrixBase<DV>& v, const Eigen::MatrixBase<DQ>& q) {
  return R_nb(q) * more_transformations::detail::vec<3>(v, "v");
}

/// The 4 x 3 matrix T(q) = 1/2 [-eps^T; eta I + S(eps)], q_dot = T(q) omega with omega the BODY angular velocity
/// (Fossen 2011, eq. 2.63, p. 29, and eq. 2.68, p. 30). q is used as given.
template <class D>
Mat43<typename D::Scalar> T_quat(const Eigen::MatrixBase<D>& q) {
  return detail::T_of(detail::q4(q, "q"));
}

/// Quaternion derivative T(q) omega (Fossen 2011, eq. 2.62, p. 29).
template <class DQ, class DW>
Quat<typename DQ::Scalar> q_dot(const Eigen::MatrixBase<DQ>& q, const Eigen::MatrixBase<DW>& omega) {
  return T_quat(q) * more_transformations::detail::vec<3>(omega, "omega");
}

/// One Euler step q + dt T(q) omega, then normalisation (Fossen 2011, eq. 2.71 and Algorithm 2.1, step 3, p. 31).
/// Throws std::invalid_argument if the updated quaternion has a norm below 1e-15.
template <class DQ, class DW>
Quat<typename DQ::Scalar> integrate(const Eigen::MatrixBase<DQ>& q, const Eigen::MatrixBase<DW>& omega,
                                    typename DQ::Scalar dt) {
  return detail::unit(Vec4<typename DQ::Scalar>(detail::q4(q, "q") + dt * q_dot(q, omega)));
}

/// Unit quaternion [cos(|phi|/2), sin(|phi|/2) phi/|phi|] of a rotation vector, the limit [1, phi/2] at 0
/// (Sola 2017, eq. 101, p. 22).
template <class D>
Quat<typename D::Scalar> from_rotation_vector(const Eigen::MatrixBase<D>& phi_) {
  using S = typename D::Scalar;
  const Vec3<S> phi = more_transformations::detail::vec<3>(phi_, "phi");
  const S half = S(0.5) * phi.norm();
  Quat<S> q;
  q(0) = std::cos(half);
  q.template tail<3>() = (S(0.5) * detail::sinc(half)) * phi;
  return q;
}

/// Rotation vector of a quaternion, normalised first, with |phi| <= pi (q and -q give the same vector):
/// 2 atan2(|eps|, eta) eps/|eps| for eta >= 0, and 2 eps/eta (1 - |eps|^2/(3 eta^2)) for |eps| < 1e-8
/// (Sola 2017, eqs. 105a-b and 106, p. 23). Throws std::invalid_argument if |q| < 1e-15.
template <class D>
Vec3<typename D::Scalar> to_rotation_vector(const Eigen::MatrixBase<D>& q_) {
  using S = typename D::Scalar;
  Vec4<S> q = detail::unit(detail::q4(q_, "q"));
  if (q(0) < S(0)) q = -q;
  const S q0 = q(0);
  const Vec3<S> v = q.template tail<3>();
  const S n = v.norm();
  if (n < S(1e-8)) return (S(2) * v / q0) * (S(1) - n * n / (S(3) * q0 * q0));
  return (S(2) * std::atan2(n, q0)) * v / n;
}

/// Unit quaternion [2, a] / sqrt(4 + a^T a) of a double Gibbs vector a = 2 tan(phi/2) u (Sola 2017, eq. 101, p. 22).
template <class D>
Quat<typename D::Scalar> from_double_gibbs(const Eigen::MatrixBase<D>& a_) {
  using S = typename D::Scalar;
  const Vec3<S> a = more_transformations::detail::vec<3>(a_, "a");
  return Quat<S>(S(2), a(0), a(1), a(2)) / std::sqrt(S(4) + (a(0) * a(0) + a(1) * a(1) + a(2) * a(2)));
}

/// Double Gibbs vector 2 eps / eta of a quaternion, the inverse of from_double_gibbs; infinite for eta = 0.
template <class D>
Vec3<typename D::Scalar> to_double_gibbs(const Eigen::MatrixBase<D>& q_) {
  const auto q = detail::q4(q_, "q");
  return typename D::Scalar(2) * q.template tail<3>() / q(0);
}

/// Spherical linear interpolation q1 (q1* x q2)^t (Shoemake 1985, sec. 3.3, p. 248), the shorter arc (q2 is flipped
/// when q1 . q2 < 0). t = 0 gives q1, t = 1 gives q2; any real t extrapolates along the same geodesic. The inputs
/// are normalised first. Throws std::invalid_argument if a quaternion has a norm below 1e-15.
template <class D1, class D2>
Quat<typename D1::Scalar> slerp(const Eigen::MatrixBase<D1>& q1_, const Eigen::MatrixBase<D2>& q2_,
                                typename D1::Scalar t) {
  using S = typename D1::Scalar;
  const Vec4<S> q1 = detail::unit(detail::q4(q1_, "q1"));
  const Vec4<S> q2 = detail::unit(detail::q4(q2_, "q2"));
  Vec4<S> r = detail::product(detail::conj(q1), q2);
  if (r(0) < S(0)) r = -r;
  const Vec3<S> v = r.template tail<3>();
  const S phi = std::atan2(v.norm(), r(0));
  const S scale = t * detail::sinc(t * phi) / detail::sinc(phi);
  const Vec4<S> r_t(std::cos(t * phi), scale * v(0), scale * v(1), scale * v(2));
  Mat4<S> left;  // q1 x r_t as a matrix product
  left << q1(0), -q1(1), -q1(2), -q1(3),  //
      q1(1), q1(0), -q1(3), q1(2),        //
      q1(2), q1(3), q1(0), -q1(1),        //
      q1(3), -q1(2), q1(1), q1(0);
  return left * r_t;
}

/// Weighted mean of N quaternions, the rows of qs (N x 4, N >= 1): the principal eigenvector of
/// M = sum_i w_i q_i q_i^T of the normalised q_i, insensitive to the sign of each q_i (Markley et al. 2007); canonical
/// form w >= 0. One mean per call. Throws std::invalid_argument for N < 1, weights of another size than N or a
/// negative weight, and std::domain_error if M is not finite (a zero quaternion) or the eigen solver fails.
template <class DQ, class DW>
Quat<typename DQ::Scalar> mean(const Eigen::MatrixBase<DQ>& qs, const Eigen::MatrixBase<DW>& weights) {
  using S = typename DQ::Scalar;
  static_assert(DQ::ColsAtCompileTime == Eigen::Dynamic || DQ::ColsAtCompileTime == 4, "qs must be N x 4");
  static_assert(std::is_same<S, typename DW::Scalar>::value, "qs and weights must have one scalar type");
  if (qs.cols() != 4 || qs.rows() < 1) throw std::invalid_argument("qs must be an (N, 4) array with N >= 1");
  if (weights.size() != qs.rows()) throw std::invalid_argument("weights must have N elements");
  Mat4<S> M = Mat4<S>::Zero();
  for (Eigen::Index i = 0; i < qs.rows(); ++i) {
    if (weights(i) < S(0)) throw std::invalid_argument("weights must be non-negative");
    const Vec4<S> q = qs.row(i).transpose() / qs.row(i).norm();
    M += weights(i) * (q * q.transpose());
  }
  if (!M.allFinite()) throw std::domain_error("Eigenvalues did not converge");
  Eigen::SelfAdjointEigenSolver<Mat4<S>> solver(M);
  if (solver.info() != Eigen::Success) throw std::domain_error("Eigenvalues did not converge");
  Vec4<S> q = solver.eigenvectors().col(3);  // eigenvalues in increasing order
  q /= q.norm();
  return q(0) < S(0) ? Vec4<S>(-q) : q;
}

/// Mean of N quaternions with equal weights; see the weighted form.
template <class DQ>
Quat<typename DQ::Scalar> mean(const Eigen::MatrixBase<DQ>& qs) {
  using S = typename DQ::Scalar;
  return mean(qs, Eigen::Matrix<S, Eigen::Dynamic, 1>::Ones(qs.rows()));
}

/// The 7 x 6 kinematic matrix J(q) = diag(R(q), T(q)) of the pose (p, q), q normalised first (Fossen 2011,
/// eq. 2.69, p. 30). Throws std::invalid_argument if |q| < 1e-15.
template <class D>
Mat76<typename D::Scalar> J_body_to_eta(const Eigen::MatrixBase<D>& q_) {
  using S = typename D::Scalar;
  const Vec4<S> q = detail::unit(detail::q4(q_, "q"));
  Mat76<S> J = Mat76<S>::Zero();
  J.template block<3, 3>(0, 0) = detail::R_of_unit(q);
  J.template block<4, 3>(3, 3) = detail::T_of(q);
  return J;
}

/// Pseudo-inverse of J(q), the 6 x 7 matrix diag(R(q)^T, 4 T(q)^T) (T^T T = I/4 for a unit q, Fossen 2011,
/// eq. 2.63, p. 29). Throws std::invalid_argument if |q| < 1e-15.
template <class D>
Mat67<typename D::Scalar> J_eta_to_body(const Eigen::MatrixBase<D>& q_) {
  using S = typename D::Scalar;
  const Vec4<S> q = detail::unit(detail::q4(q_, "q"));
  Mat67<S> J = Mat67<S>::Zero();
  J.template block<3, 3>(0, 0) = detail::R_of_unit(q).transpose();
  J.template block<3, 4>(3, 3) = S(4) * detail::T_of(q).transpose();
  return J;
}

/// Rates (p_dot, q_dot), 7 elements, of the pose eta = (n, e, d, w, x, y, z) (or of a quaternion, 4 elements) from
/// the BODY twist nu (Fossen 2011, eq. 2.69, p. 30).
template <class DE, class DN>
Vec7<typename DE::Scalar> eta_dot(const Eigen::MatrixBase<DE>& eta, const Eigen::MatrixBase<DN>& nu) {
  return J_body_to_eta(detail::of_pose(eta)) * more_transformations::detail::vec<6>(nu, "nu");
}

/// BODY twist from the 7 rates of the pose, through the pseudo-inverse of J(q) (Fossen 2011, eq. 2.69, p. 30).
template <class DE, class DD>
Vec6<typename DE::Scalar> nu_from_eta_dot(const Eigen::MatrixBase<DE>& eta, const Eigen::MatrixBase<DD>& eta_dot_) {
  return J_eta_to_body(detail::of_pose(eta)) * more_transformations::detail::vec<7>(eta_dot_, "eta_dot");
}

/// Quaternion derivative with the norm-correcting feedback T(q) omega + gamma/2 (1 - q^T q) q (Fossen 2011,
/// eq. 2.73, p. 31). Throws std::invalid_argument if gamma is not finite.
template <class DQ, class DW>
Quat<typename DQ::Scalar> normalization_feedback(const Eigen::MatrixBase<DQ>& q_, const Eigen::MatrixBase<DW>& omega,
                                                 typename DQ::Scalar gamma = typename DQ::Scalar(100)) {
  using S = typename DQ::Scalar;
  const Vec4<S> q = detail::q4(q_, "q");
  more_transformations::detail::finite(gamma, "gamma");
  const S qq = q(0) * q(0) + q(1) * q(1) + q(2) * q(2) + q(3) * q(3);
  return q_dot(q, omega) + ((gamma / S(2)) * (S(1) - qq)) * q;
}

/// Scalar-first (w, x, y, z) to the ROS order (x, y, z, w).
template <class D>
Vec4<typename D::Scalar> to_xyzw(const Eigen::MatrixBase<D>& q_) {
  const auto q = detail::q4(q_, "q");
  return Vec4<typename D::Scalar>(q(1), q(2), q(3), q(0));
}

/// ROS order (x, y, z, w) to scalar-first (w, x, y, z).
template <class D>
Quat<typename D::Scalar> from_xyzw(const Eigen::MatrixBase<D>& v_) {
  const auto v = detail::q4(v_, "q");
  return Quat<typename D::Scalar>(v(3), v(0), v(1), v(2));
}

/// Scalar-first quaternion of a message type with the members x, y, z, w (geometry_msgs Quaternion and the like);
/// the scalar type is the type of the members.
template <class Msg, std::enable_if_t<detail::has_xyzw<Msg>::value, int> = 0>
auto from_xyzw(const Msg& m) {
  using S = std::decay_t<decltype(m.x)>;
  return Quat<S>(static_cast<S>(m.w), static_cast<S>(m.x), static_cast<S>(m.y), static_cast<S>(m.z));
}

/// Write a scalar-first quaternion into a message type with the members x, y, z, w.
template <class D, class Msg, std::enable_if_t<detail::has_xyzw<Msg>::value, int> = 0>
void to_xyzw(const Eigen::MatrixBase<D>& q_, Msg& m) {
  const auto q = detail::q4(q_, "q");
  using T = std::decay_t<decltype(m.x)>;
  m.x = static_cast<T>(q(1));
  m.y = static_cast<T>(q(2));
  m.z = static_cast<T>(q(3));
  m.w = static_cast<T>(q(0));
}

/// Angle in [0, pi] of the rotation that takes q1 to q2, 2 atan2(|v|, |w|) of q1* x q2 (Sola 2017, eqs. 104-105).
template <class D1, class D2>
typename D1::Scalar angle_between(const Eigen::MatrixBase<D1>& q1, const Eigen::MatrixBase<D2>& q2) {
  using S = typename D1::Scalar;
  const Vec4<S> r = detail::product(detail::conj(detail::q4(q1, "q1")), detail::q4(q2, "q2"));
  return S(2) * std::atan2(r.template tail<3>().norm(), std::abs(r(0)));
}

/// Error quaternion q_ref* x q of an attitude relative to a reference (Sola 2017, eqs. 124-125).
template <class D1, class D2>
Quat<typename D1::Scalar> error(const Eigen::MatrixBase<D1>& q, const Eigen::MatrixBase<D2>& q_ref) {
  return detail::product(detail::conj(detail::q4(q_ref, "q_ref")), detail::q4(q, "q"));
}

/// The 4 x 4 matrix Omega(omega) = [[0, -omega^T], [omega, -S(omega)]] with q_dot = 1/2 Omega(omega) q
/// (Sola 2017, eq. 199).
template <class D>
Mat4<typename D::Scalar> omega_matrix(const Eigen::MatrixBase<D>& omega) {
  using S = typename D::Scalar;
  const Vec3<S> w = more_transformations::detail::vec<3>(omega, "omega");
  Mat4<S> O = Mat4<S>::Zero();
  O.template block<1, 3>(0, 1) = -w.transpose();
  O.template block<3, 1>(1, 0) = w;
  O.template block<3, 3>(1, 1) = -rotations::skew(w);
  return O;
}

/// Eigen::Quaternion of a scalar-first quaternion (C++ only). Eigen::Quaternion stores (x, y, z, w) and its
/// constructor takes (w, x, y, z); this adapter keeps the two apart.
template <class D>
Eigen::Quaternion<typename D::Scalar> to_eigen(const Eigen::MatrixBase<D>& q_) {
  const auto q = detail::q4(q_, "q");
  return Eigen::Quaternion<typename D::Scalar>(q(0), q(1), q(2), q(3));
}

/// Scalar-first quaternion of an Eigen::Quaternion (C++ only).
template <class S>
Quat<S> from_eigen(const Eigen::Quaternion<S>& q) noexcept {
  return Quat<S>(q.w(), q.x(), q.y(), q.z());
}

}  // namespace more_transformations::quaternion
