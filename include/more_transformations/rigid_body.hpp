// Point-to-point transfer of velocity, acceleration, twist and wrench on a rigid body.
//
// Lever-arm transforms: the dual of the 6 x 6 matrix H(r) of rotations::H_matrix. All quantities must be expressed
// in one consistent frame (typically BODY); the formulas hold in any frame as long as every argument uses it. r_op is
// always the vector from point o, where the input quantity is given, to point p, where the output is wanted. A typical
// use is the lever-arm compensation of a sensor mounted at an offset from the body origin. Single values only.
//
// Equations:
// - v_p = v_o + omega x r_op (Fossen 2011, eq. 3.14, p. 47, and eq. 3.22, p. 49);
// - a_p = a_o + alpha x r_op + omega x (omega x r_op) (the terms of Fossen 2011, eq. 3.33, p. 50);
// - nu_p = H(r_op) nu_o (Fossen 2011, eqs. 3.23-3.24, p. 49);
// - tau_p = H(-r_op)^T tau_o = [f, m - r_op x f] (moment transfer of Fossen 2011, eq. 3.39, p. 51).
//
// References:
// - Fossen, T. I. (2011). Handbook of Marine Craft Hydrodynamics and Motion Control. Wiley, Chichester.
//   Eqs. 3.14, 3.22-3.24, 3.33, 3.39, pp. 47-51.
#pragma once

#include <Eigen/Core>

#include "more_transformations/detail/checks.hpp"
#include "more_transformations/rotations.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::rigid_body {

/// Linear velocity of point p from the velocity of point o, v_o + omega x r_op (Fossen 2011, eq. 3.14, p. 47).
template <class D1, class D2, class D3>
Vec3<typename D1::Scalar> transfer_velocity(const Eigen::MatrixBase<D1>& v_o, const Eigen::MatrixBase<D2>& omega,
                                            const Eigen::MatrixBase<D3>& r_op) {
  namespace d = more_transformations::detail;
  const Vec3<typename D1::Scalar> v = d::vec<3>(v_o, "v_o"), w = d::vec<3>(omega, "omega"), r = d::vec<3>(r_op, "r_op");
  return v + w.cross(r);
}

/// Linear acceleration of point p from the acceleration of point o, a_o + alpha x r_op + omega x (omega x r_op): the
/// tangential and the centripetal term (Fossen 2011, eq. 3.33, p. 50).
template <class D1, class D2, class D3, class D4>
Vec3<typename D1::Scalar> transfer_acceleration(const Eigen::MatrixBase<D1>& a_o, const Eigen::MatrixBase<D2>& omega,
                                                const Eigen::MatrixBase<D3>& alpha, const Eigen::MatrixBase<D4>& r_op) {
  namespace d = more_transformations::detail;
  using S = typename D1::Scalar;
  const Vec3<S> a = d::vec<3>(a_o, "a_o"), w = d::vec<3>(omega, "omega"), al = d::vec<3>(alpha, "alpha"),
                r = d::vec<3>(r_op, "r_op");
  const Vec3<S> centripetal = w.cross(w.cross(r));
  return a + al.cross(r) + centripetal;
}

/// Twist [v, omega] transferred from point o to point p, H(r_op) nu_o = [v_o + omega x r_op, omega]; the angular part
/// does not depend on the point (Fossen 2011, eq. 3.23, p. 49).
template <class D1, class D2>
Vec6<typename D1::Scalar> transfer_twist(const Eigen::MatrixBase<D1>& nu, const Eigen::MatrixBase<D2>& r_op) {
  namespace d = more_transformations::detail;
  const Vec6<typename D1::Scalar> n = d::vec<6>(nu, "nu");
  return rotations::H_matrix(d::vec<3>(r_op, "r_op")) * n;
}

/// Wrench [f, m] transferred from point o to point p, H(-r_op)^T tau_o = [f, m - r_op x f]; the force does not depend
/// on the point. With the same r_op as transfer_twist the mechanical power is invariant, nu_p^T tau_p = nu_o^T tau_o
/// (Fossen 2011, eq. 3.39, p. 51).
template <class D1, class D2>
Vec6<typename D1::Scalar> transfer_wrench(const Eigen::MatrixBase<D1>& tau, const Eigen::MatrixBase<D2>& r_op) {
  namespace d = more_transformations::detail;
  using S = typename D1::Scalar;
  const Vec6<S> t = d::vec<6>(tau, "tau");
  const Vec3<S> r = d::vec<3>(r_op, "r_op");
  const Mat6<S> H = rotations::H_matrix(Vec3<S>(-r));
  return H.transpose() * t;
}

}  // namespace more_transformations::rigid_body
