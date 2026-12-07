// Static attitude and pose determination from vector observations. Angles are in radians; single values only.
//
// - quest: optimal rotation between paired vector sets (QUEST, Davenport's q-method, Wahba's problem);
// - pose_from_markers: 6-DOF pose from three marker measurements;
// - roll_pitch_from_acc: static roll and pitch from the specific force;
// - roll_pitch_yaw_static: adds the tilt-compensated magnetometer yaw;
// - tilt_compensated_heading: the same heading from a magnetometer and a known roll and pitch;
// - pitch_heading_from_baseline: pitch and heading of a two-antenna baseline.
//
// Equations:
// - Roll and pitch at rest from the specific force f = f_imu - b_acc: phi = atan2(-f_y, -f_z) wrapped into (-pi, pi],
//   theta = atan2(f_x, sqrt(f_y^2 + f_z^2)) (Fossen 2011, eqs. 11.266-11.269, p. 337, where the measured acceleration
//   is a = -f).
// - Yaw from the tilt-compensated magnetometer [m_x, m_y, m_z] = R_y(theta) R_x(phi) m_imu (the principal rotations of
//   Fossen 2011, eq. 2.15, p. 22), psi = ssa(atan2(-m_y, m_x) + declination) (magnetic to true heading). A level
//   vehicle with its nose east reads +90 degrees, the NED yaw of Fossen (2011), p. 17 and eqs. 2.15-2.16, p. 22.
// - QUEST / Davenport q-method (Shuster and Oh 1981): B = 1/N sum w_i v_i^T, S = B + B^T, rho = tr B,
//   Z = 1/N sum w_i x v_i, K = [[S - rho I, Z], [Z^T, rho]], q the eigenvector of the largest eigenvalue of K, made
//   scalar-first with a conjugation, canonical form w >= 0; R = R(q) (Fossen 2011, eq. 2.58, p. 29). The symmetric
//   4 x 4 eigenproblem is solved by the Householder tridiagonalisation and QR iteration of Eigen's
//   SelfAdjointEigenSolver (Golub and Van Loan 2013, sections 8.3 and 8.4), not by the characteristic polynomial.
// - 6-DOF pose from three markers: difference vectors, QUEST, and the mean position
//   r_camera + (y1 + y2 + y3 - R (m1 + m2 + m3)) / 3.
// - Pitch and heading of a baseline with the roll taken as 0: b_ned = R_z(psi) R_y(theta) b_body (Fossen 2011,
//   eq. 2.18, p. 22). Its down component b_d = -bx sin(theta) + bz cos(theta) = r sin(a - theta), r = hypot(bx, bz),
//   a = atan2(bz, bx), gives theta = a - asin(b_d / r) or a - pi + asin(b_d / r); the one of smaller |theta| is
//   returned, the ratio b_d / r limited to [-1, 1] and the lengths of the two baselines not compared. The horizontal
//   part of R_y(theta) b_body is (bx cos(theta) + bz sin(theta), by), so
//   psi = atan2(b_e, b_n) - atan2(by, bx cos(theta) + bz sin(theta)).
//
// Differences from Python: a single measurement per call (no batch; quest takes the N pairs of one problem as the
// columns of 3 x N matrices); the optional b_acc and the optional magnetometer are overloads; a non-finite
// declination is std::invalid_argument as in Python (roll_pitch_yaw_static without m has no declination).
//
// References:
// - Fossen, T. I. (2011). Handbook of Marine Craft Hydrodynamics and Motion Control. Wiley, Chichester. Eqs. 2.15-2.16,
//   p. 22, and eq. 2.58, p. 29; section 11.5.2, eqs. 11.266-11.269, p. 337.
// - Shuster, M. D. and Oh, S. D. (1981). Three-axis attitude determination from vector observations. Journal of
//   Guidance and Control, 4(1), 70-77.
// - Groves, P. D. (2013). Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems, 2nd ed. Artech
//   House, Boston. Attitude from two GNSS antennas.
// - Golub, G. H., Van Loan, C. F. (2013). Matrix Computations, 4th ed. Johns Hopkins University Press.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>

#include "more_transformations/angles.hpp"
#include "more_transformations/detail/checks.hpp"
#include "more_transformations/euler.hpp"
#include "more_transformations/quaternion.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::attitude_determination {

/// Roll phi and pitch theta [rad].
template <class S>
struct RollPitch {
  S phi;
  S theta;
};

/// Pitch theta and heading psi [rad].
template <class S>
struct PitchHeading {
  S theta;
  S psi;
};

/// Result of quest: the rotation R with W = R V and its unit quaternion (w, x, y, z), w >= 0.
template <class S>
struct Quest {
  Mat3<S> R;
  Quat<S> q;
};

/// Result of pose_from_markers: eta = [x, y, z, phi, theta, psi] (NED position [m] and ZYX Euler angles [rad]), the
/// unit quaternion (w, x, y, z), w >= 0, and the rotation matrix BODY to NED.
template <class S>
struct MarkerPose {
  Vec6<S> eta;
  Quat<S> q;
  Mat3<S> R;
};

namespace detail {

template <class S>
RollPitch<S> roll_pitch(const Vec3<S>& f) {
  // The roll is wrapped into (-pi, pi]: atan2(-0.0, -fz) with fz > 0 is -pi (Python 1.1.1 fixed the same edge)
  return {angles::ssa(std::atan2(-f(1), -f(2))),                   // Fossen 2011, eq. 11.268, p. 337
          std::atan2(f(0), std::sqrt(f(1) * f(1) + f(2) * f(2)))};  // eq. 11.269
}

/// psi = ssa(atan2(-h_y, h_x) + declination), h = R_y(theta) R_x(phi) m (Fossen 2011, eqs. 2.15-2.16, p. 22).
template <class S>
S heading(const Vec3<S>& m, S phi, S theta, S declination) {
  const S sp = std::sin(phi), cp = std::cos(phi), st = std::sin(theta), ct = std::cos(theta);
  const S hx = m(0) * ct + m(1) * sp * st + m(2) * cp * st;  // first row of R_y(theta) R_x(phi) m
  const S hy = m(1) * cp - m(2) * sp;                        // second row
  return angles::ssa(std::atan2(-hy, hx) + declination);
}

/// The K-matrix of Davenport's q-method, built from 3 x N matrices of vectors with equal weights 1 / N.
template <class T>
Mat4<T> quest_k_matrix(const Eigen::Matrix<T, 3, Eigen::Dynamic>& w, const Eigen::Matrix<T, 3, Eigen::Dynamic>& v) {
  const Eigen::Index N = w.cols();
  const T a = T(1) / T(N);
  const Mat3<T> B = a * (w * v.transpose());
  const T rho = B.trace();
  Vec3<T> Z = Vec3<T>::Zero();
  for (Eigen::Index i = 0; i < N; ++i) Z += w.col(i).cross(v.col(i));
  Z *= a;
  Mat4<T> K;
  K.template topLeftCorner<3, 3>() = B + B.transpose() - rho * Mat3<T>::Identity();
  K.template topRightCorner<3, 1>() = Z;
  K.template bottomLeftCorner<1, 3>() = Z.transpose();
  K(3, 3) = rho;
  return K;
}

// Throws if b_body lies along the body y axis (to rounding); see pitch_heading_from_baseline.
template <class S>
void check_baseline_body(const Vec3<S>& bb) {
  // Conditioning of a = atan2(bz, bx): a component error of eps |b| (the rounding a baseline carries from the product
  // that made it) moves a by up to eps |b| / r, r = hypot(bx, bz). Once r <= 16 eps |b| (16 = a few ulp of that
  // product, eps of binary64) the error of a is of the order of a radian, so a, and with it theta and psi, are
  // rounding noise. The test also covers r = 0 and b_body = 0. It is a decision, not a value: it is taken in double
  // from the exact input, whatever the scalar type.
  const double bx_w = static_cast<double>(bb(0)), by_w = static_cast<double>(bb(1)), bz_w = static_cast<double>(bb(2));
  if (std::hypot(bx_w, bz_w) <=
      16.0 * std::numeric_limits<double>::epsilon() * std::sqrt(bx_w * bx_w + by_w * by_w + bz_w * bz_w))
    throw std::invalid_argument("b_body lies along the body y axis (to rounding): the pitch is not determined");
}

// Pitch and heading from the baseline b_ned, with b_d its down component (measured, or at the true length), and the
// same baseline b_body, checked by check_baseline_body.
template <class S>
PitchHeading<S> pitch_heading(const Vec3<S>& bn, const Vec3<S>& bb, S b_d) {
  namespace d = more_transformations::detail;
  const S bx = bb(0), by = bb(1), bz = bb(2);
  const S r = std::hypot(bx, bz);
  const S a = std::atan2(bz, bx);
  const S s = std::asin(std::min(std::max(b_d / r, S(-1)), S(1)));
  const S th1 = angles::ssa(a - s), th2 = angles::ssa(a - d::pi<S>() + s);
  const S theta = std::abs(th1) <= std::abs(th2) ? th1 : th2;
  const S psi = angles::ssa(std::atan2(bn(1), bn(0)) - std::atan2(by, bx * std::cos(theta) + bz * std::sin(theta)));
  return {theta, psi};
}

}  // namespace detail

/// Optimal rotation between two sets of paired vectors (Wahba's problem), W ~ R V with equal weights, by Davenport's
/// q-method: the optimal quaternion is the eigenvector of the 4 x 4 K-matrix of the largest eigenvalue. W and V are
/// 3 x N, the N >= 2 (non-collinear) vector pairs stacked as columns, W observed and V in the reference frame.
/// Throws std::invalid_argument if W is not 3 x N, V does not match it, N < 2, or the vectors of W or of V are
/// collinear or zero (the gap between the two largest eigenvalues of K is at most 16 eps lambda_max, eps of binary64,
/// Shuster and Oh 1981), and std::domain_error (numpy's LinAlgError) if the eigen solver fails or the K-matrix is
/// not finite.
template <class DW, class DV>
Quest<typename DW::Scalar> quest(const Eigen::MatrixBase<DW>& W, const Eigen::MatrixBase<DV>& V) {
  using S = typename DW::Scalar;
  more_transformations::detail::check_scalar<S>();
  static_assert(DW::RowsAtCompileTime == Eigen::Dynamic || DW::RowsAtCompileTime == 3, "W must be 3 x N");
  static_assert(DV::RowsAtCompileTime == Eigen::Dynamic || DV::RowsAtCompileTime == 3, "V must be 3 x N");
  if (W.rows() != 3) throw std::invalid_argument("W must be 3xN, got " + std::to_string(W.rows()) + "x" + std::to_string(W.cols()));
  if (V.rows() != W.rows() || V.cols() != W.cols())
    throw std::invalid_argument("V must match the shape of W, got " + std::to_string(V.rows()) + "x" + std::to_string(V.cols()));
  const Eigen::Index N = W.cols();
  if (N < 2) throw std::invalid_argument("At least two vector pairs are required");
  const Eigen::Matrix<S, 3, Eigen::Dynamic> w = W, v = V;
  const Mat4<S> K = detail::quest_k_matrix<S>(w, v);
  // numpy.linalg.eigh raises LinAlgError when K holds a nan or an infinity; so does this
  if (!K.allFinite()) throw std::domain_error("Eigenvalues did not converge");
  const Eigen::SelfAdjointEigenSolver<Mat4<S>> es(K);  // eigenvalues ascending
  if (es.info() != Eigen::Success || !es.eigenvalues().allFinite() || !es.eigenvectors().allFinite())
    throw std::domain_error("Eigenvalues did not converge");
  // Collinear sets (Shuster and Oh 1981). With the weights summing to 1, the singular values s1 >= s2 >= s3 of B and
  // s3' = sign(det B) s3, the eigenvalues of K are s1+s2+s3', s1-s2-s3', -s1+s2-s3', -s1-s2+s3'; the gap between the
  // largest two is 2 (s2 + s3'), 0 exactly when B has rank 1, i.e. when the W or the V vectors are collinear (or
  // zero), and the rotation is then not determined. K carries a rounding error of eps |K| and the eigen solve a few
  // more, so a gap of at most 16 eps lambda_max (eps of binary64) is indistinguishable from 0. This is a decision,
  // not a value: it is taken in double from the exact input, whatever the scalar type.
  double gap, lambda_max;
  if constexpr (std::is_same<S, double>::value) {
    gap = es.eigenvalues()(3) - es.eigenvalues()(2);
    lambda_max = es.eigenvalues().cwiseAbs().maxCoeff();
  } else {
    const Eigen::Matrix<double, 3, Eigen::Dynamic> wd = w.template cast<double>(), vd = v.template cast<double>();
    const Eigen::SelfAdjointEigenSolver<Mat4<double>> esd(detail::quest_k_matrix<double>(wd, vd), Eigen::EigenvaluesOnly);
    gap = esd.eigenvalues()(3) - esd.eigenvalues()(2);
    lambda_max = esd.eigenvalues().cwiseAbs().maxCoeff();
  }
  if (gap <= 16.0 * std::numeric_limits<double>::epsilon() * lambda_max)
    throw std::invalid_argument("The vectors are collinear (in W or in V): the rotation is not determined");
  const Vec4<S> e = es.eigenvectors().col(3).normalized();
  // K is built vector-first; the conjugation to scalar-first makes W = R(q) V
  Quat<S> q(e(3), -e(0), -e(1), -e(2));
  if (q(0) < S(0)) q = -q;  // q and -q give the same R (Fossen 2011, eq. 2.58, p. 29)
  return {quaternion::R_bn(q), q};
}

/// 6-DOF pose from three marker position measurements, using quest. y = [y1; y2; y3] (9 numbers) are the camera
/// measurements in NED, y_i = r_cg - r_camera + R mb_i [m]; mb = [m1; m2; m3] the marker positions in BODY [m];
/// r_camera the camera position in NED [m]. Throws std::invalid_argument for a dynamic argument of the wrong size, and
/// std::domain_error as quest does.
template <class D1, class D2, class D3>
MarkerPose<typename D1::Scalar> pose_from_markers(const Eigen::MatrixBase<D1>& y_, const Eigen::MatrixBase<D2>& mb_,
                                                  const Eigen::MatrixBase<D3>& r_camera_) {
  namespace d = more_transformations::detail;
  using S = typename D1::Scalar;
  const Eigen::Matrix<S, 9, 1> y = d::vec<9>(y_, "y"), mb = d::vec<9>(mb_, "mb");
  const Vec3<S> r_camera = d::vec<3>(r_camera_, "r_camera");
  const Vec3<S> y1 = y.template segment<3>(0), y2 = y.template segment<3>(3), y3 = y.template segment<3>(6);
  const Vec3<S> m1 = mb.template segment<3>(0), m2 = mb.template segment<3>(3), m3 = mb.template segment<3>(6);
  const Vec3<S> w1 = y1 - y3, w2 = y2 - y3, w3 = y1 - y2;  // the position differences cancel the unknown translation
  const Vec3<S> v1 = m1 - m3, v2 = m2 - m3, v3 = m1 - m2;
  Mat3<S> W, V;
  W.col(0) = w1;
  W.col(1) = w2;
  W.col(2) = w3;
  V.col(0) = v1;
  V.col(1) = v2;
  V.col(2) = v3;
  const auto sol = quest(W, V);
  const Vec3<S> sum_m = m1 + m2 + m3;
  const Vec3<S> rotated = sol.R * sum_m;
  const Vec3<S> pos = r_camera + (y1 + y2 + y3 - rotated) / S(3);
  const auto e = quaternion::to_euler(sol.q);
  MarkerPose<S> out;
  out.eta.template head<3>() = pos;
  out.eta(3) = e.phi;
  out.eta(4) = e.theta;
  out.eta(5) = e.psi;
  out.q = sol.q;
  out.R = sol.R;
  return out;
}

/// Static roll and pitch from the 3-axis specific force f in BODY: phi = atan2(-f_y, -f_z) wrapped into (-pi, pi],
/// theta = atan2(f_x, sqrt(f_y^2 + f_z^2)) (Fossen 2011, eqs. 11.266-11.269, p. 337, with a = -f).
template <class D>
RollPitch<typename D::Scalar> roll_pitch_from_acc(const Eigen::MatrixBase<D>& f) {
  return detail::roll_pitch<typename D::Scalar>(more_transformations::detail::vec<3>(f, "f"));
}

/// The same with the accelerometer bias b_acc removed, the force used is f - b_acc.
template <class D1, class D2>
RollPitch<typename D1::Scalar> roll_pitch_from_acc(const Eigen::MatrixBase<D1>& f, const Eigen::MatrixBase<D2>& b_acc) {
  namespace d = more_transformations::detail;
  using S = typename D1::Scalar;
  const Vec3<S> fc = d::vec<3>(f, "f") - d::vec<3>(b_acc, "b_acc");
  return detail::roll_pitch<S>(fc);
}

/// Static roll and pitch of a rigid body at rest (without a magnetometer): roll_pitch_from_acc.
template <class D>
RollPitch<typename D::Scalar> roll_pitch_yaw_static(const Eigen::MatrixBase<D>& f) {
  return roll_pitch_from_acc(f);
}

/// Static roll, pitch and yaw from the specific force f and the magnetometer reading m in BODY. Roll and pitch follow
/// roll_pitch_from_acc; the yaw is psi = ssa(atan2(-my, mx) + declination) of the tilt-compensated reading
/// [mx, my, mz] = R_y(theta) R_x(phi) m, in (-pi, pi]. declination: the local magnetic declination, east positive
/// [rad]; finite, else std::invalid_argument.
template <class D1, class D2>
euler::EulerAngles<typename D1::Scalar> roll_pitch_yaw_static(const Eigen::MatrixBase<D1>& f, const Eigen::MatrixBase<D2>& m,
                                                              typename D1::Scalar declination = typename D1::Scalar(0)) {
  namespace d = more_transformations::detail;
  using S = typename D1::Scalar;
  d::finite(declination, "declination");
  const auto rp = detail::roll_pitch<S>(d::vec<3>(f, "f"));
  return {rp.phi, rp.theta, detail::heading<S>(d::vec<3>(m, "m"), rp.phi, rp.theta, declination)};
}

/// True heading from the magnetometer reading m in BODY and the roll phi and pitch theta [rad]: the reading is
/// rotated into the level plane, h = R_y(theta) R_x(phi) m, and psi = ssa(atan2(-h_y, h_x) + declination) in
/// (-pi, pi], clockwise from true north (Fossen 2011, eqs. 2.15-2.16, p. 22). The same yaw as roll_pitch_yaw_static.
template <class D>
typename D::Scalar tilt_compensated_heading(const Eigen::MatrixBase<D>& m, typename D::Scalar phi, typename D::Scalar theta,
                                            typename D::Scalar declination = typename D::Scalar(0)) {
  using S = typename D::Scalar;
  more_transformations::detail::finite(declination, "declination");
  return detail::heading<S>(more_transformations::detail::vec<3>(m, "m"), phi, theta, declination);
}

/// Pitch theta and heading psi (in (-pi, pi]) from a two-antenna baseline, with the roll taken as 0. b_ned: the
/// baseline from the first to the second antenna in NED [m]; b_body: the same baseline in BODY [m]. Of the two pitch
/// angles that satisfy the vertical component the one with the smaller |theta| is returned. Throws
/// std::invalid_argument if b_body lies along the body y axis, or within 16 eps |b_body| of it in hypot(bx, bz), eps
/// of binary64 (the pitch is then not determined, or only rounding noise).
template <class D1, class D2>
PitchHeading<typename D1::Scalar> pitch_heading_from_baseline(const Eigen::MatrixBase<D1>& b_ned,
                                                              const Eigen::MatrixBase<D2>& b_body) {
  using S = typename D1::Scalar;
  namespace d = more_transformations::detail;
  const Vec3<S> bn = d::vec<3>(b_ned, "b_ned"), bb = d::vec<3>(b_body, "b_body");
  detail::check_baseline_body(bb);
  return detail::pitch_heading<S>(bn, bb, bn(2));
}

/// Pitch and heading from a two-antenna baseline whose true length is known [m]: the measurement b_ned is used for
/// its direction only. The down component of the unit vector b_ned / |b_ned| times the true length,
/// b_d length / |b_ned|, enters the pitch equation in place of the measured b_d, whose length carries the receiver
/// noise (Teunissen 2010, eq. 2, p. 435; the a priori known baseline length of the GNSS compass, sec. 1, p. 434).
/// The result then does not depend on the measured length. Otherwise as the form without length. Throws
/// std::invalid_argument also if length is not finite and positive, or b_ned is zero (no direction to scale).
template <class D1, class D2>
PitchHeading<typename D1::Scalar> pitch_heading_from_baseline(const Eigen::MatrixBase<D1>& b_ned,
                                                              const Eigen::MatrixBase<D2>& b_body,
                                                              typename D1::Scalar length) {
  namespace d = more_transformations::detail;
  using S = typename D1::Scalar;
  const Vec3<S> bn = d::vec<3>(b_ned, "b_ned"), bb = d::vec<3>(b_body, "b_body");
  detail::check_baseline_body(bb);
  if (!(std::isfinite(length) && length > S(0))) throw std::invalid_argument("length must be finite and positive");
  const S n = std::sqrt(bn(0) * bn(0) + bn(1) * bn(1) + bn(2) * bn(2));
  if (n == S(0)) throw std::invalid_argument("b_ned is zero: its direction, and so the scaled down component, is undefined");
  return detail::pitch_heading<S>(bn, bb, bn(2) * length / n);  // the down component at the true length
}

}  // namespace more_transformations::attitude_determination
