// Rigid poses (p, R): composition, inversion, interpolation, exponential, logarithm, matrix form and adjoint.
//
// A pose is the pair (p, R) of the position p of a body in the world frame and the rotation matrix R = R_bn from the
// body to the world frame. It maps a body point x to the world point p + R x, which is also the position of a sensor
// mounted at the body offset x (the lever arm). Single poses only.
//
// Equations (the group SE(3) in the homogeneous matrix M = [[R, p], [0, 1]]):
// - compose: M1 M2 gives (p1 + R1 p2, R1 R2) (Sola, Deray and Atchuthan 2018, eq. 171).
// - invert: M^-1 gives (-R^T p, R^T) (eq. 170).
// - transform_point: x -> p + R x (eq. 181).
// - exp and log with the tangent vector xi = [rho; phi]: R = Exp(phi), p = V(phi) rho with
//   V(phi) = I + (1 - cos t) / t^2 [phi]x + (t - sin t) / t^3 [phi]x^2, t = |phi| (eqs. 172-174), and
//   rho = V^-1(phi) p with V^-1 = I - 1/2 [phi]x + (1 / t^2 - cot(t / 2) / (2 t)) [phi]x^2, the inverse of the left
//   Jacobian of SO(3) (eq. 146). Below t = 0.05 the three coefficients are evaluated by their Taylor series in t^2.
// - to_matrix and from_matrix: the homogeneous matrix (eq. 168, p. 16).
// - adjoint: the 6 x 6 matrix [[R, [p]x R], [0, R]] that maps a twist [v; omega] given in the body frame to the world
//   frame (eq. 175, Example 6, p. 7; eqs. 33-34 for its inverse and product).
// - interpolate: linear interpolation of the position and the spherical linear interpolation of the rotation
//   (Shoemake 1985, sec. 3.3, p. 248), quaternion::slerp.
//
// Differences from Python: a single pose per call (no batch); the results of Python's tuples are the aggregate
// pose::Pose {p, R}. The two tolerances of from_matrix are those of Python in double (1e-12 for the last row, 1e-9 for
// the orthonormality of the rotation block); in float they are raised to 4 eps and 50 eps of the scalar (4.8e-7 and
// 6e-6), because a rotation matrix rounded to binary32 is orthonormal only to about eps, and the Python tolerance
// would refuse every such matrix.
//
// References:
// - Sola, J., Deray, J. and Atchuthan, D. (2018). A micro Lie theory for state estimation in robotics.
//   arXiv:1812.01537. Eqs. 134-135 (SO(3)) and 145-146, 154-155 and 168-175 (SE(3)), 181; eqs. 20 and 29-34
//   (adjoint) and Example 6, p. 7.
// - Shoemake, K. (1985). Animating rotation with quaternion curves. SIGGRAPH Computer Graphics, 19(3), 245-254,
//   sec. 3.3, p. 248.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <Eigen/Core>
#include <Eigen/LU>

#include "more_transformations/detail/checks.hpp"
#include "more_transformations/quaternion.hpp"
#include "more_transformations/rotations.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::pose {

/// A pose: position p [m] of the body in the world frame and the rotation matrix R from the body to the world frame.
template <class S>
struct Pose {
  Vec3<S> p;
  Mat3<S> R;
};

namespace detail {

constexpr double small_angle = 0.05;  // [rad] below this angle the coefficients of V are evaluated by their Taylor series

template <class S>
struct Coefficients {
  S a, b, c;  // (1 - cos t) / t^2, (t - sin t) / t^3, 1 / t^2 - cot(t / 2) / (2 t)
};

template <class S>
Coefficients<S> coefficients(S theta2) {
  if (theta2 < S(small_angle * small_angle)) {
    const S x = theta2;
    return {S(1.0 / 2) - x / S(24) + x * x / S(720) - x * x * x / S(40320),
            S(1.0 / 6) - x / S(120) + x * x / S(5040) - x * x * x / S(362880),
            S(1.0 / 12) + x / S(720) + x * x / S(30240) + x * x * x / S(1209600)};
  }
  const S t = std::sqrt(theta2);
  return {(S(1) - std::cos(t)) / theta2, (t - std::sin(t)) / (theta2 * t),
          S(1) / theta2 - std::cos(S(0.5) * t) / (S(2) * t * std::sin(S(0.5) * t))};
}

}  // namespace detail

/// Composition of two poses, (p1 + R1 p2, R1 R2) (Sola et al. 2018, eq. 171). Pose 2 given relative to pose 1 gives
/// pose 2 in the frame of pose 1's reference.
template <class D1, class D2, class D3, class D4>
Pose<typename D1::Scalar> compose(const Eigen::MatrixBase<D1>& p1, const Eigen::MatrixBase<D2>& R1,
                                  const Eigen::MatrixBase<D3>& p2, const Eigen::MatrixBase<D4>& R2) {
  namespace d = more_transformations::detail;
  const auto a = d::vec<3>(p1, "p1");
  const auto A = d::mat<3, 3>(R1, "R1");
  const auto b = d::vec<3>(p2, "p2");
  const auto B = d::mat<3, 3>(R2, "R2");
  return {a + A * b, A * B};
}

/// Inverse of a pose, (-R^T p, R^T): the pose of the world in the body (Sola et al. 2018, eq. 170).
template <class D1, class D2>
Pose<typename D1::Scalar> invert(const Eigen::MatrixBase<D1>& p, const Eigen::MatrixBase<D2>& R) {
  namespace d = more_transformations::detail;
  const auto a = d::vec<3>(p, "p");
  const Mat3<typename D1::Scalar> Rt = d::mat<3, 3>(R, "R").transpose();
  return {-(Rt * a), Rt};
}

/// The body point x in the world frame, p + R x (Sola et al. 2018, eq. 181); the world position of a sensor at the
/// body offset x (the lever arm).
template <class D1, class D2, class D3>
Vec3<typename D1::Scalar> transform_point(const Eigen::MatrixBase<D1>& x, const Eigen::MatrixBase<D2>& p,
                                          const Eigen::MatrixBase<D3>& R) {
  namespace d = more_transformations::detail;
  return d::vec<3>(p, "p") + d::mat<3, 3>(R, "R") * d::vec<3>(x, "x");
}

/// Pose between two poses: p = p1 + t (p2 - p1) and the rotation of quaternion::slerp between the quaternions of R1
/// and R2 along the shorter arc (Shoemake 1985, sec. 3.3, p. 248). t = 0 gives the first pose, t = 1 the second; a
/// value outside [0, 1] extrapolates along the same line and geodesic.
template <class D1, class D2, class D3, class D4>
Pose<typename D1::Scalar> interpolate(const Eigen::MatrixBase<D1>& p1, const Eigen::MatrixBase<D2>& R1,
                                      const Eigen::MatrixBase<D3>& p2, const Eigen::MatrixBase<D4>& R2,
                                      typename D1::Scalar t) {
  namespace d = more_transformations::detail;
  using S = typename D1::Scalar;
  const Vec3<S> a = d::vec<3>(p1, "p1"), b = d::vec<3>(p2, "p2");
  const Mat3<S> A = d::mat<3, 3>(R1, "R1"), B = d::mat<3, 3>(R2, "R2");
  const Quat<S> q = quaternion::slerp(quaternion::from_R_bn(A), quaternion::from_R_bn(B), t);
  return {a + t * (b - a), quaternion::R_bn(q)};
}

/// Pose of the tangent vector xi = [rho; phi], the exponential map of SE(3): R = Exp(phi), p = V(phi) rho
/// (Sola et al. 2018, eqs. 172 and 174). A body moving with the constant twist xi for a unit time reaches this pose.
template <class D>
Pose<typename D::Scalar> exp(const Eigen::MatrixBase<D>& xi) {
  using S = typename D::Scalar;
  const Vec6<S> x = more_transformations::detail::vec<6>(xi, "xi");
  const Vec3<S> rho = x.template head<3>(), phi = x.template tail<3>();
  const Mat3<S> K = rotations::skew(phi);
  const auto c = detail::coefficients<S>(phi.squaredNorm());
  const Mat3<S> V = Mat3<S>::Identity() + c.a * K + c.b * (K * K);  // eq. 174
  return {V * rho, rotations::from_rotation_vector(phi)};          // eq. 172
}

/// Tangent vector [rho; phi] of a pose, the logarithmic map of SE(3), the inverse of exp: phi = Log(R), of norm at
/// most pi, and rho = V^-1(phi) p (Sola et al. 2018, eqs. 135, 145-146, 173 and 174). The coefficient of [phi]x^2 in
/// V^-1 is finite at t = pi.
template <class D1, class D2>
Vec6<typename D1::Scalar> log(const Eigen::MatrixBase<D1>& p, const Eigen::MatrixBase<D2>& R) {
  namespace d = more_transformations::detail;
  using S = typename D1::Scalar;
  const Vec3<S> a = d::vec<3>(p, "p");
  const Vec3<S> phi = rotations::to_rotation_vector(d::mat<3, 3>(R, "R"));  // eq. 135
  const Mat3<S> K = rotations::skew(phi);
  const auto c = detail::coefficients<S>(phi.squaredNorm());
  const Mat3<S> Vinv = Mat3<S>::Identity() - S(0.5) * K + c.c * (K * K);  // eq. 146
  const Vec3<S> rho = Vinv * a;  // eq. 173
  Vec6<S> xi;
  xi.template head<3>() = rho;
  xi.template tail<3>() = phi;
  return xi;
}

/// Homogeneous matrix [[R, p], [0, 1]] of a pose (Sola et al. 2018, eq. 168, p. 16). T [x; 1] is [p + R x; 1], and
/// the product of two such matrices is compose.
template <class D1, class D2>
Mat4<typename D1::Scalar> to_matrix(const Eigen::MatrixBase<D1>& p, const Eigen::MatrixBase<D2>& R) {
  namespace d = more_transformations::detail;
  using S = typename D1::Scalar;
  Mat4<S> T = Mat4<S>::Zero();
  T.template topLeftCorner<3, 3>() = d::mat<3, 3>(R, "R");
  T.template topRightCorner<3, 1>() = d::vec<3>(p, "p");
  T(3, 3) = S(1);
  return T;
}

/// Pose of a homogeneous matrix, the inverse of to_matrix. Throws std::invalid_argument if the last row differs from
/// [0, 0, 0, 1] by more than 1e-12 in any entry, or an entry of R^T R - I or det R - 1 of the rotation block is larger
/// than 1e-9 in magnitude (this also refuses a NaN); in float the two tolerances are 4 eps and 50 eps instead (see the
/// header comment).
template <class D>
Pose<typename D::Scalar> from_matrix(const Eigen::MatrixBase<D>& T_) {
  using S = typename D::Scalar;
  const Mat4<S> T = more_transformations::detail::mat<4, 4>(T_, "T");
  const S eps = std::numeric_limits<S>::epsilon();
  const S row_tol = std::max(S(1e-12), S(4) * eps);
  const S rotation_tol = std::max(S(1e-9), S(50) * eps);
  const Eigen::Matrix<S, 1, 4> last = T.row(3) - Eigen::Matrix<S, 1, 4>(S(0), S(0), S(0), S(1));
  if (!((last.cwiseAbs().array() <= row_tol).all())) throw std::invalid_argument("The last row of T must be [0, 0, 0, 1]");
  const Mat3<S> R = T.template topLeftCorner<3, 3>();
  const bool orthonormal = ((R.transpose() * R - Mat3<S>::Identity()).cwiseAbs().array() <= rotation_tol).all() &&
                           std::abs(R.determinant() - S(1)) <= rotation_tol;  // false for a NaN
  if (!orthonormal) throw std::invalid_argument("The upper left 3 x 3 block of T is not a rotation matrix");
  return {T.template topRightCorner<3, 1>(), R};
}

/// Adjoint matrix [[R, [p]x R], [0, R]] of a pose for twists ordered [v; omega] (Sola et al. 2018, eq. 175 and
/// Example 6, p. 7): with xi_body a twist (or a tangent vector [rho; phi] as in exp) expressed in the body frame,
/// adjoint(p, R) xi_body is the same twist expressed in the world frame. It obeys adjoint(compose(a, b)) =
/// adjoint(a) adjoint(b) and adjoint(invert(a)) = adjoint(a)^-1 (eqs. 33-34). A wrench [f; m] is moved from the body
/// to the world frame with the inverse transpose, adjoint(invert(p, R)).transpose().
template <class D1, class D2>
Mat6<typename D1::Scalar> adjoint(const Eigen::MatrixBase<D1>& p, const Eigen::MatrixBase<D2>& R) {
  namespace d = more_transformations::detail;
  using S = typename D1::Scalar;
  const Mat3<S> A = d::mat<3, 3>(R, "R");
  Mat6<S> Ad = Mat6<S>::Zero();
  Ad.template topLeftCorner<3, 3>() = A;  // eq. 175
  Ad.template bottomRightCorner<3, 3>() = A;
  Ad.template topRightCorner<3, 3>() = rotations::skew(d::vec<3>(p, "p")) * A;
  return Ad;
}

}  // namespace more_transformations::pose
