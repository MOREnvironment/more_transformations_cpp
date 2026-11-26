// Elementary rotations, the skew-symmetric matrix, the 6x6 lever-arm matrix, the SO(3) exponential and logarithm,
// the angle and axis, and the re-orthonormalisation of a rotation matrix.
//
// Equations:
// - S(v) = [[0, -v3, v2], [v3, 0, -v1], [-v2, v1, 0]], S(v) a = v x a (Fossen 2011, eq. 2.10, p. 20); vex inverts it.
// - H(r) = [[I3, S(r)^T], [0, I3]] (Fossen 2011, eq. 3.24, p. 49).
// - Principal rotations Rx, Ry, Rz (Fossen 2011, eq. 2.15, p. 22).
// - exp(S(phi)) = I + sin(t)/t S(phi) + (1 - cos t)/t^2 S(phi)^2, t = |phi| (Fossen 2011, eq. 2.12, p. 21); the
//   second coefficient is evaluated as (1/2) (sin(t/2) / (t/2))^2, the same number by 1 - cos t = 2 sin^2(t/2),
//   without the cancellation of 1 - cos t for a small angle.
// - The logarithm through the unit quaternion (Fossen 2011, Theorem 2.1 and eqs. 2.51-2.53, pp. 21, 28).
// - The orthogonality conditions R^T R = I, det R = +1 (Fossen 2011, eqs. 2.6-2.7, p. 20).
//
// References:
// - Fossen, T. I. (2011). Handbook of Marine Craft Hydrodynamics and Motion Control. Wiley. Eqs. 2.6-2.15,
//   pp. 20-22; eqs. 2.51-2.53, p. 28; eq. 3.24, p. 49.
#pragma once

#include <cmath>
#include <optional>
#include <stdexcept>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <Eigen/SVD>

#include "more_transformations/detail/checks.hpp"
#include "more_transformations/detail/shepperd.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::rotations {

/// Angle in [0, pi] and unit axis of a rotation.
template <class S>
struct AngleAxis {
  S theta;
  Vec3<S> axis;
};

/// Elementary rotation about the x axis (Fossen 2011, eq. 2.15, p. 22).
template <class S>
Mat3<S> Rx(S a) noexcept {
  more_transformations::detail::check_scalar<S>();
  const S c = std::cos(a), s = std::sin(a);
  Mat3<S> R;
  R << S(1), S(0), S(0), S(0), c, -s, S(0), s, c;
  return R;
}

/// Elementary rotation about the y axis (Fossen 2011, eq. 2.15, p. 22).
template <class S>
Mat3<S> Ry(S a) noexcept {
  more_transformations::detail::check_scalar<S>();
  const S c = std::cos(a), s = std::sin(a);
  Mat3<S> R;
  R << c, S(0), s, S(0), S(1), S(0), -s, S(0), c;
  return R;
}

/// Elementary rotation about the z axis (Fossen 2011, eq. 2.15, p. 22).
template <class S>
Mat3<S> Rz(S a) noexcept {
  more_transformations::detail::check_scalar<S>();
  const S c = std::cos(a), s = std::sin(a);
  Mat3<S> R;
  R << c, -s, S(0), s, c, S(0), S(0), S(0), S(1);
  return R;
}

/// Skew-symmetric matrix S(v) of a 3-vector, S(v) a = v x a (Fossen 2011, eq. 2.10, p. 20).
template <class D>
Mat3<typename D::Scalar> skew(const Eigen::MatrixBase<D>& v) {
  using S = typename D::Scalar;
  const Vec3<S> x = more_transformations::detail::vec<3>(v, "v");
  Mat3<S> M;
  M << S(0), -x(2), x(1), x(2), S(0), -x(0), -x(1), x(0), S(0);
  return M;
}

/// Vector of a skew-symmetric matrix, the inverse of skew. Throws std::invalid_argument if tol is not finite or an
/// entry of S + S^T exceeds tol in magnitude.
template <class D>
Vec3<typename D::Scalar> vex(const Eigen::MatrixBase<D>& S_, typename D::Scalar tol = typename D::Scalar(1e-9)) {
  using S = typename D::Scalar;
  const Mat3<S> M = more_transformations::detail::mat<3, 3>(S_, "S");
  more_transformations::detail::tolerance(tol, "tol");
  if ((M + M.transpose()).cwiseAbs().maxCoeff() > tol) throw std::invalid_argument("Input matrix is not skew-symmetric");
  return Vec3<S>(M(2, 1), M(0, 2), M(1, 0));
}

/// The 6 x 6 matrix H(r) = [[I3, S(r)^T], [0, I3]] that moves a twist by the lever arm r, the vector from the body
/// origin to the new point in BODY (Fossen 2011, eq. 3.24, p. 49).
template <class D>
Mat6<typename D::Scalar> H_matrix(const Eigen::MatrixBase<D>& r) {
  using S = typename D::Scalar;
  Mat6<S> H = Mat6<S>::Identity();
  H.template block<3, 3>(0, 3) = skew(r).transpose();
  return H;
}

/// Rotation matrix exp(S(phi)) of the rotation vector phi = beta lambda (Rodrigues' formula, Fossen 2011, eq. 2.12,
/// p. 21). For |phi|^2 < 1e-24 the series I + K + K^2/2, K = S(phi), is used. R(t + dt) = R(t) exp(S(omega dt)).
template <class D>
Mat3<typename D::Scalar> from_rotation_vector(const Eigen::MatrixBase<D>& phi) {
  using S = typename D::Scalar;
  const Vec3<S> w = more_transformations::detail::vec<3>(phi, "phi");
  const Mat3<S> K = skew(w);
  const Mat3<S> KK = K * K;
  const S th2 = w(0) * w(0) + w(1) * w(1) + w(2) * w(2);
  if (th2 < S(1e-24)) return Mat3<S>::Identity() + K + S(0.5) * KK;
  const S th = std::sqrt(th2);
  const S half_sinc = std::sin(th / S(2)) / (th / S(2));
  const S A = std::sin(th) / th;            // sin(beta) / beta
  const S B = S(0.5) * half_sinc * half_sinc;  // (1 - cos beta) / beta^2
  return Mat3<S>::Identity() + A * K + B * KK;
}

/// Rotation vector theta k, |theta k| in [0, pi], of a rotation matrix, the inverse of from_rotation_vector.
/// Computed through the unit quaternion (Shepperd), well conditioned for every angle including theta -> pi; at
/// theta = pi the sign of the axis is ambiguous (Fossen 2011, Theorem 2.1 and eqs. 2.51-2.53, pp. 21, 28).
template <class D>
Vec3<typename D::Scalar> to_rotation_vector(const Eigen::MatrixBase<D>& R) {
  using S = typename D::Scalar;
  const Vec4<S> q = more_transformations::detail::shepperd(more_transformations::detail::mat<3, 3>(R, "R"));
  const Vec3<S> eps = q.template tail<3>();
  const S n = eps.norm();  // sin(theta/2)
  if (n < S(1e-12)) return S(2) * eps;  // first-order limit at theta -> 0
  const S theta = S(2) * std::atan2(n, q(0));
  return theta * eps / n;
}

/// Angle in [0, pi] and unit axis of a rotation matrix; for the angle 0 (below 1e-12) the axis is [1, 0, 0]
/// (Fossen 2011, Theorem 2.1, eq. 2.11, p. 21).
template <class D>
AngleAxis<typename D::Scalar> angle_axis(const Eigen::MatrixBase<D>& R) {
  using S = typename D::Scalar;
  const Vec3<S> w = to_rotation_vector(R);
  const S theta = w.norm();
  if (theta < S(1e-12)) return {theta, Vec3<S>(S(1), S(0), S(0))};
  return {theta, w / theta};
}

/// Re-orthonormalise a rotation matrix: one Newton-Schulz step R (3 I - R^T R) / 2, then the SVD projection onto
/// SO(3) when |R^T R - I|_F exceeds tol or when step % every == 0 (Fossen 2011, eqs. 2.6-2.7, p. 20).
/// Throws std::invalid_argument if step < 0, every < 1 or tol is not finite, and std::domain_error (numpy's LinAlgError)
/// if the SVD, run when R drifted or step % every == 0, fails or is not finite; a nan R with no SVD is returned as nan.
template <class D>
Mat3<typename D::Scalar> normalize(const Eigen::MatrixBase<D>& R, std::optional<long> step = std::nullopt,
                                   long every = 50, typename D::Scalar tol = typename D::Scalar(1e-6)) {
  using S = typename D::Scalar;
  Mat3<S> M = more_transformations::detail::mat<3, 3>(R, "R");
  const bool has_step = step.has_value();
  const long step_value = step.value_or(0L);
  if (step_value < 0) throw std::invalid_argument("step must be a non-negative integer");
  if (every < 1) throw std::invalid_argument("every must be a positive integer");
  more_transformations::detail::tolerance(tol, "tol");
  M = (S(0.5) * M) * (S(3) * Mat3<S>::Identity() - M.transpose() * M);  // Newton-Schulz step
  const S err = (M.transpose() * M - Mat3<S>::Identity()).norm();       // drift from R^T R = I
  if (err > tol || (has_step && step_value % every == 0)) {
    Eigen::JacobiSVD<Mat3<S>> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    // numpy.linalg.svd raises LinAlgError when the decomposition fails (a nan or an infinity in M); so does this
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite() || !svd.matrixU().allFinite() ||
        !svd.matrixV().allFinite())
      throw std::domain_error("SVD did not converge");
    Mat3<S> U = svd.matrixU();
    const Mat3<S> V = svd.matrixV();
    Mat3<S> P = U * V.transpose();
    if (P.determinant() < S(0)) {  // det R = +1
      U.col(2) *= S(-1);
      P = U * V.transpose();
    }
    M = P;
  }
  return M;
}

}  // namespace more_transformations::rotations
