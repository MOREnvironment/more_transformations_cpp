// Angle wrapping, unwrapping, circular mean, course and bearing, flow angles, azimuth and elevation, path error.
//
// Angles are in radians unless Unit::deg is given. Course and bearing are measured clockwise from north.
//
// Equations:
// - ssa: the smallest signed angle in (-pi, pi] ((-180, 180]); pi is included and -pi is not. Evaluated as
//   r = fmod(x, T), then r += T if r <= -T/2 and r -= T if r > T/2, T = 2 pi as a number of the scalar type, so an
//   angle already in range is returned unchanged and x is not rounded before the reduction.
// - wrap_0_2pi: fmod(x, T) plus T for a negative remainder, never T itself.
// - unwrap: previous + ssa(x - previous).
// - unwrap_sequence: the cumulative unwrap of a whole sequence, the structure of numpy.unwrap: each step
//   dx[k] = x[k] - x[k-1] gets the correction ssa(dx[k]) - dx[k] when |dx[k]| is at least half a turn and 0 below it;
//   the corrections are summed from the first step on and added to x[k]. With the package wrap a step of exactly -pi
//   counts as +pi (numpy.unwrap keeps -pi).
// - circular_mean: atan2(sum w sin a, sum w cos a), the direction of the resultant of the unit vectors
//   (cos a, sin a) (Mardia and Jupp 2000, ch. 2).
// - course_of, bearing_and_range: atan2(e, n), the angle from the north axis (Fossen 2011, Definition 2.4, p. 39).
// - flow_angles: alpha = atan2(w, u), beta = asin(v / U) (Fossen 2021, the angle of attack and the sideslip angle).
// - azimuth_elevation: azimuth clockwise from north, elevation above the horizontal plane (Groves 2013).
// - path_error: Ry(upsilon)^T Rz(gamma)^T (p - p0) in the frame of the path from p0 to p1 (Breivik and Fossen 2005).
// - destination: p0 + distance (cos bearing, sin bearing) in the north-east plane.
//
// References:
// - Fossen, T. I. (2011). Handbook of Marine Craft Hydrodynamics and Motion Control. Wiley. Definition 2.4, p. 39.
// - Fossen, T. I. (2021). Handbook of Marine Craft Hydrodynamics and Motion Control, 2nd ed. Wiley.
// - Mardia, K. V. and Jupp, P. E. (2000). Directional Statistics. Wiley. Chapter 2.
// - Breivik, M. and Fossen, T. I. (2005). Principles of guidance-based path following in 2D and 3D. Proc. 44th IEEE
//   Conference on Decision and Control, pp. 627-634.
// - Groves, P. D. (2013). Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems, 2nd ed.
//   Artech House.
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <Eigen/Core>

#include "more_transformations/detail/checks.hpp"
#include "more_transformations/options.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::angles {

/// Bearing (clockwise from north) and horizontal range.
template <class S>
struct BearingRange {
  S bearing;
  S range;
};

/// Speed, angle of attack and sideslip angle of a body velocity.
template <class S>
struct FlowAngles {
  S speed;
  S alpha;
  S beta;
};

/// Azimuth (clockwise from north), elevation (positive up) and range of a vector.
template <class S>
struct AzimuthElevation {
  S azimuth;
  S elevation;
  S range;
};

/// Along-track and cross-track error of a planar point.
template <class S>
struct PathError2 {
  S along;
  S cross;
};

/// Along-track, cross-track and vertical-track error of a point in space.
template <class S>
struct PathError3 {
  S along;
  S cross;
  S vertical;
};

namespace detail {

template <class S>
S reduce_signed(S x, S period) noexcept {
  const S half = period / S(2);
  S r = std::fmod(x, period);
  r = r - (S(0) - (r <= -half ? period : S(0)));  // r in (-T, -T/2] -> (0, T/2]; r - (+0) keeps r = -0
  return r - (r > half ? period : S(0));          // r in (T/2, T) -> (-T/2, 0)
}

template <class S>
S reduce_positive(S x, S period) noexcept {
  S r = std::fmod(x, period);
  r = r + (r < S(0) ? period : S(0));
  return (r + S(0)) * static_cast<S>(r < period);  // never T; nan stays nan
}

template <class S>
S period(Unit unit) noexcept {
  return unit == Unit::rad ? S(2) * more_transformations::detail::pi<S>() : S(360);
}

/// Course of the planar vector (n, e): ssa(atan2(e, n)), 0 for a zero vector of either sign of zero.
template <class S>
S course(S n, S e) noexcept {
  const bool nonzero = (n != S(0)) || (e != S(0));
  return reduce_signed(std::atan2(e, n), period<S>(Unit::rad)) * static_cast<S>(nonzero);
}

template <class S>
S apply_wrap(S course, Wrap wrap) noexcept {
  return wrap == Wrap::signed_ ? course : reduce_positive(course, period<S>(Unit::rad));
}

/// Indices of the north and east components of a vector given in `frame`.
inline void north_east(Frame frame, int& i_n, int& i_e) noexcept {
  i_n = frame == Frame::NED ? 0 : 1;
  i_e = frame == Frame::NED ? 1 : 0;
}

/// Check a planar argument: at least two components, a vector.
template <class D>
void check_planar(const Eigen::MatrixBase<D>& v, const char* name) {
  more_transformations::detail::check_scalar<typename D::Scalar>();
  static_assert(D::SizeAtCompileTime == Eigen::Dynamic || D::SizeAtCompileTime >= 2,
                "a planar vector has at least two components");
  static_assert(D::RowsAtCompileTime == 1 || D::ColsAtCompileTime == 1 || D::RowsAtCompileTime == Eigen::Dynamic ||
                    D::ColsAtCompileTime == Eigen::Dynamic,
                "argument must be a vector");
  if ((v.rows() != 1 && v.cols() != 1) || v.size() < 2) {
    throw std::invalid_argument(std::string(name) + " must have at least 2 components");
  }
}

/// Components (n, e[, d]) of a 2- or 3-vector given in `frame`.
template <class S, int N>
Eigen::Matrix<S, N, 1> to_ned(const Eigen::Matrix<S, N, 1>& v, Frame frame) {
  if (frame == Frame::NED) return v;
  Eigen::Matrix<S, N, 1> out = v;
  out(0) = v(1);
  out(1) = v(0);
  if constexpr (N == 3) out(2) = -v(2);
  return out;
}

}  // namespace detail

/// Smallest signed angle, in (-pi, pi] or (-180, 180]: ssa(pi) = pi, ssa(-pi) = pi. An angle already in range is
/// returned unchanged; nan and inf give nan. In radians the period is the number of type S nearest 2 pi, so for
/// |x| beyond about 1e8 (double) the result differs from a reduction by the true 2 pi; the degree form is exact.
template <class S>
S ssa(S x, Unit unit = Unit::rad) noexcept {
  more_transformations::detail::check_scalar<S>();
  return detail::reduce_signed(x, detail::period<S>(unit));
}

/// Angle in [0, 2 pi) or [0, 360); never the period itself (a tiny negative angle, where x + T rounds to T,
/// gives 0). nan and inf give nan.
template <class S>
S wrap_0_2pi(S x, Unit unit = Unit::rad) noexcept {
  more_transformations::detail::check_scalar<S>();
  return detail::reduce_positive(x, detail::period<S>(unit));
}

/// Continuous angle: previous + ssa(x - previous), the value congruent to x within a half turn of previous.
template <class S>
S unwrap(S x, S previous, Unit unit = Unit::rad) noexcept {
  return previous + ssa(x - previous, unit);
}

/// Continuous angle sequence: x without jumps of a full turn, the array form of unwrap (Python
/// angles.unwrap_sequence). Every output is x[k] plus a multiple of the turn, the first sample is unchanged and no
/// step of the result is larger than half a turn in size. Each step dx[k] = x[k] - x[k-1] is corrected by
/// ssa(dx[k]) - dx[k] when |dx[k]| is at least half a turn (pi or 180) and by 0 below it; the corrections are summed
/// from the first step on and added to x[k] (the structure of numpy.unwrap). The step is wrapped with ssa of this
/// library, so the correction is a multiple of the turn stored in S and a step of exactly -pi counts as +pi
/// (numpy.unwrap keeps -pi); a step of +pi is kept. A nan step makes every later sample nan. An empty x gives an
/// empty result. In float the corrections are summed one by one in float, so the error grows with the length (about
/// 1e-6 relative at 100 samples, 1e-4 at 1e4); double matches Python bit for bit.
template <class D>
Eigen::Matrix<typename D::Scalar, Eigen::Dynamic, 1> unwrap_sequence(const Eigen::MatrixBase<D>& x,
                                                                      Unit unit = Unit::rad) {
  using S = typename D::Scalar;
  more_transformations::detail::check_scalar<S>();
  static_assert(D::RowsAtCompileTime == 1 || D::ColsAtCompileTime == 1 || D::RowsAtCompileTime == Eigen::Dynamic ||
                    D::ColsAtCompileTime == Eigen::Dynamic,
                "x must be a vector");
  if (x.rows() != 1 && x.cols() != 1 && x.size() != 0) throw std::invalid_argument("x must be a vector");
  const S half_turn = unit == Unit::rad ? more_transformations::detail::pi<S>() : S(180);
  Eigen::Matrix<S, Eigen::Dynamic, 1> out(x.size());
  S shift = S(0);
  for (Eigen::Index k = 0; k < x.size(); ++k) {
    if (k > 0) {
      const S dx = x(k) - x(k - 1);
      if (!(std::abs(dx) < half_turn)) shift += ssa(dx, unit) - dx;  // nan: not below half a turn, so the sum is nan
    }
    out(k) = k > 0 ? x(k) + shift : x(k);  // the first sample unchanged, its sign of zero too
  }
  return out;
}

/// Circular weighted mean of angles [rad], in (-pi, pi] (Mardia and Jupp 2000, ch. 2).
///
/// The weights are divided by their largest value first (the mean is unchanged, the sums stay finite). When the
/// resultant length is at most 1e-12 sum(w) (scaled to the precision of S), for example for [0, pi], or all weights
/// are zero, the direction is undefined and 0 is returned. One mean per call.
/// Throws std::invalid_argument for an empty x, weights of another size than x, or a negative weight.
template <class DX, class DW>
typename DX::Scalar circular_mean(const Eigen::MatrixBase<DX>& x, const Eigen::MatrixBase<DW>& weights) {
  using S = typename DX::Scalar;
  static_assert(std::is_same<S, typename DW::Scalar>::value, "angles and weights must have one scalar type");
  more_transformations::detail::check_scalar<S>();
  if (x.size() == 0) throw std::invalid_argument("circular_mean needs at least one angle");
  if (weights.size() != x.size()) throw std::invalid_argument("weights must have as many elements as x");
  S w_max = weights(0);  // the largest weight; a nan weight makes it nan, and then no weight is used
  for (Eigen::Index i = 0; i < weights.size(); ++i) {
    const S w = weights(i);
    if (w < S(0)) throw std::invalid_argument("weights must be non-negative");
    if (std::isnan(w) || w > w_max) w_max = w;
  }
  S sum_s = S(0), sum_c = S(0), sum_w = S(0);
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    const S w = w_max > S(0) ? weights(i) / w_max : S(0);  // scale-free mean
    sum_s += w * std::sin(x(i));
    sum_c += w * std::cos(x(i));
    sum_w += w;
  }
  const bool defined = std::hypot(sum_s, sum_c) > more_transformations::detail::rounding_tol<S>(1e-12) * sum_w;
  return defined ? ssa(std::atan2(sum_s, sum_c)) : S(0);
}

/// Circular mean of angles with equal weights; see the weighted form.
template <class DX>
typename DX::Scalar circular_mean(const Eigen::MatrixBase<DX>& x) {
  using S = typename DX::Scalar;
  return circular_mean(x, Eigen::Matrix<S, Eigen::Dynamic, 1>::Ones(x.size()));
}

/// Course of a planar vector, clockwise from north (Fossen 2011, Definition 2.4, p. 39).
///
/// Only the first two components are used: (n, e, ...) for Frame::NED, (e, n, ...) for Frame::ENU. A zero vector
/// gives 0. Applied to the horizontal body velocity (u, v) with Frame::NED it is atan2(v, u), the crab angle for the
/// velocity over ground and the horizontal sideslip angle for the velocity through the water (Fossen 2021).
template <class D>
typename D::Scalar course_of(const Eigen::MatrixBase<D>& v, Frame frame = Frame::NED, Wrap wrap = Wrap::signed_) {
  detail::check_planar(v, "v");
  int i_n = 0, i_e = 1;
  detail::north_east(frame, i_n, i_e);
  return detail::apply_wrap(detail::course(v(i_n), v(i_e)), wrap);
}

/// Planar bearing and horizontal range of the point p seen from the reference p0, both in `frame` with the same
/// number of components; the vertical component is ignored. The range is a hypot, without overflow of the squares.
template <class DP, class DQ>
BearingRange<typename DP::Scalar> bearing_and_range(const Eigen::MatrixBase<DP>& p, const Eigen::MatrixBase<DQ>& p0,
                                                    Frame frame = Frame::NED, Wrap wrap = Wrap::signed_) {
  using S = typename DP::Scalar;
  static_assert(std::is_same<S, typename DQ::Scalar>::value, "p and p0 must have one scalar type");
  detail::check_planar(p, "p");
  detail::check_planar(p0, "p0");
  if (p.size() != p0.size()) throw std::invalid_argument("p and p0 must have the same number of components");
  int i_n = 0, i_e = 1;
  detail::north_east(frame, i_n, i_e);
  const S dn = p(i_n) - p0(i_n);
  const S de = p(i_e) - p0(i_e);
  return {detail::apply_wrap(detail::course(dn, de), wrap), std::hypot(dn, de)};
}

/// Speed U = |v|, angle of attack alpha = atan2(w, u) in (-pi, pi] and sideslip beta = asin(v / U) in
/// [-pi/2, pi/2] of a body velocity (u, v, w) (Fossen 2021). A zero velocity gives (0, 0, 0).
template <class D>
FlowAngles<typename D::Scalar> flow_angles(const Eigen::MatrixBase<D>& v) {
  using S = typename D::Scalar;
  const Vec3<S> x = more_transformations::detail::vec<3>(v, "v");
  const S speed = std::sqrt(x(0) * x(0) + x(1) * x(1) + x(2) * x(2));
  const S alpha = speed > S(0) ? ssa(std::atan2(x(2), x(0))) : S(0);
  const S ratio = speed > S(0) ? x(1) / speed : S(0);
  return {speed, alpha, std::asin(std::clamp(ratio, S(-1), S(1)))};
}

/// Body velocity U (cos alpha cos beta, sin beta, sin alpha cos beta), the inverse of flow_angles (Fossen 2021).
template <class S>
Vec3<S> from_flow_angles(S speed, S alpha, S beta) noexcept {
  more_transformations::detail::check_scalar<S>();
  return Vec3<S>(speed * std::cos(alpha) * std::cos(beta), speed * std::sin(beta),
                 speed * std::sin(alpha) * std::cos(beta));
}

/// Azimuth (clockwise from north, in (-pi, pi], 0 for a vertical or zero vector), elevation (positive up, in
/// [-pi/2, pi/2]) and range |v| of a vector (n, e, d) in NED or (e, n, u) in ENU (Groves 2013).
template <class D>
AzimuthElevation<typename D::Scalar> azimuth_elevation(const Eigen::MatrixBase<D>& v, Frame frame = Frame::NED) {
  using S = typename D::Scalar;
  const Vec3<S> x = more_transformations::detail::vec<3>(v, "v");
  const Vec3<S> ned = detail::to_ned(x, frame);
  return {detail::course(ned(0), ned(1)), std::atan2(-ned(2), std::hypot(ned(0), ned(1))),
          std::sqrt(x(0) * x(0) + x(1) * x(1) + x(2) * x(2))};
}

/// Vector of an azimuth, an elevation and a range, the inverse of azimuth_elevation: (n, e, d) for Frame::NED,
/// (e, n, u) for Frame::ENU, with n = r cos(el) cos(az), e = r cos(el) sin(az), u = r sin(el), d = -u (Groves 2013).
template <class S>
Vec3<S> from_azimuth_elevation(S azimuth, S elevation, S range, Frame frame = Frame::NED) noexcept {
  more_transformations::detail::check_scalar<S>();
  const S n = range * std::cos(elevation) * std::cos(azimuth);
  const S e = range * std::cos(elevation) * std::sin(azimuth);
  const S u = range * std::sin(elevation);
  return frame == Frame::NED ? Vec3<S>(n, e, -u) : Vec3<S>(e, n, u);
}

/// Along-track, cross-track and (for three components) vertical-track error of the point p relative to the
/// straight path from p0 to p1 (Breivik and Fossen 2005).
///
/// Points are (n, e[, d]) in NED or (e, n[, u]) in ENU, all with 2 or 3 components (a fixed size): 2 components give
/// PathError2, 3 give PathError3. `along` is the distance from p0 along the path, `cross` the distance to the right of
/// the direction of travel, `vertical` the distance below the path; they do not depend on `frame`. The path azimuth
/// gamma and elevation upsilon enter through their cosines and sines; a vertical path has the azimuth 0.
/// Throws std::invalid_argument if p0 equals p1.
template <class DP, class D0, class D1>
auto path_error(const Eigen::MatrixBase<DP>& p, const Eigen::MatrixBase<D0>& p0, const Eigen::MatrixBase<D1>& p1,
                Frame frame = Frame::NED) {
  using S = typename DP::Scalar;
  constexpr int N = DP::SizeAtCompileTime;
  static_assert(N == 2 || N == 3, "path_error takes points of a fixed size of 2 or 3 components");
  static_assert(D0::SizeAtCompileTime == N && D1::SizeAtCompileTime == N, "p, p0 and p1 must have one size");
  static_assert(std::is_same<S, typename D0::Scalar>::value && std::is_same<S, typename D1::Scalar>::value,
                "p, p0 and p1 must have one scalar type");
  using V = Eigen::Matrix<S, N, 1>;
  const V pn = detail::to_ned(more_transformations::detail::vec<N>(p, "p"), frame);
  const V p0n = detail::to_ned(more_transformations::detail::vec<N>(p0, "p0"), frame);
  const V p1n = detail::to_ned(more_transformations::detail::vec<N>(p1, "p1"), frame);
  const V t = p1n - p0n;
  const V d = pn - p0n;
  const S horizontal = std::hypot(t(0), t(1));
  S length2 = S(0);
  for (int i = 0; i < N; ++i) length2 += t(i) * t(i);
  const S length = std::sqrt(length2);
  if (length == S(0)) throw std::invalid_argument("p0 and p1 coincide: the path has no direction");
  const bool flat = horizontal == S(0);
  const S cg = flat ? S(1) : t(0) / horizontal;  // cos(gamma), sin(gamma) of the path azimuth
  const S sg = flat ? S(0) : t(1) / horizontal;
  const S x1 = cg * d(0) + sg * d(1);  // Rz(gamma)^T (p - p0)
  const S y1 = -sg * d(0) + cg * d(1);
  if constexpr (N == 2) {
    return PathError2<S>{x1, y1};
  } else {
    const S cu = horizontal / length;  // cos(upsilon), sin(upsilon) of the path elevation
    const S su = -t(2) / length;
    return PathError3<S>{cu * x1 - su * d(2), y1, su * x1 + cu * d(2)};  // Ry(upsilon)^T [x1, y1, d_down]
  }
}

/// Point reached from p0 along a bearing (clockwise from north) for a horizontal distance in the local plane,
/// n = n0 + distance cos(bearing), e = e0 + distance sin(bearing); the vertical component of p0 is kept. p0 has 2 or
/// 3 components, (n, e[, d]) in NED or (e, n[, u]) in ENU. The planar twin of geodesic::destination.
template <class D>
Eigen::Matrix<typename D::Scalar, D::SizeAtCompileTime, 1> destination(const Eigen::MatrixBase<D>& p0,
                                                                       typename D::Scalar bearing,
                                                                       typename D::Scalar distance,
                                                                       Frame frame = Frame::NED) {
  using S = typename D::Scalar;
  static_assert(D::SizeAtCompileTime == Eigen::Dynamic || D::SizeAtCompileTime == 2 || D::SizeAtCompileTime == 3,
                "destination takes a point of 2 or 3 components");
  detail::check_planar(p0, "p0");
  if (p0.size() > 3) throw std::invalid_argument("p0 must have 2 or 3 components");
  Eigen::Matrix<S, D::SizeAtCompileTime, 1> out(p0.size());
  for (Eigen::Index i = 0; i < p0.size(); ++i) out(i) = p0(i);
  int i_n = 0, i_e = 1;
  detail::north_east(frame, i_n, i_e);
  out(i_n) += distance * std::cos(bearing);
  out(i_e) += distance * std::sin(bearing);
  return out;
}

}  // namespace more_transformations::angles
