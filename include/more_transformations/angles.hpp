// Angle wrapping, unwrapping, circular mean, course and bearing, flow angles, azimuth and elevation, path error.
//
// Angles are in radians unless Unit::deg is given. Course and bearing are measured clockwise from north.
//
// Equations:
// - ssa: x - 2 pi k, the smallest signed angle in (-pi, pi] ((-180, 180]); pi is included and -pi is not. In degrees it
//   is r = fmod(x, 360), then r += 360 if r <= -180 and r -= 360 if r > 180 (exact). In radians it is the reduction by
//   the true 2 pi in parts (Cody and Waite 1980): r = fmod(x, T) with T the number of type S nearest 2 pi (exact,
//   x = q T + r), a whole period moved when r - q (2 pi - T) is at or below -pi or above pi, then n (2 pi - T), n the
//   periods removed, subtracted with 2 pi - T in three parts L1 + L2 + L3 (L1 and L2 have so few bits that n L1 and n
//   L2 are exact), the rounding errors of the first two subtractions kept (error-free two-sums), one rounding at the
//   end. The result is the number of type S nearest the exact x - 2 pi k for |q| below 2^27 (double) or 2^12 (float);
//   beyond, the reduction by T alone. An angle already in range is returned unchanged.
// - wrap_0_2pi: [0, 2 pi) ([0, 360)). In radians the same reduction in parts: the exact value x - 2 pi k, rounded once;
//   an exact value that rounds to a number outside the range gives the point of the range nearest it on the circle
//   (0 for a tiny negative angle). In degrees fmod(x, 360) plus 360 for a negative remainder, never 360 itself.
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
// - Cody, W. J. and Waite, W. (1980). Software Manual for the Elementary Functions. Prentice-Hall. Chapter 8 (argument
//   reduction by a constant split into parts).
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

/// The reduction by a period that is exact in S (degrees): fmod, then one period of correction.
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

/// The rounded value of v: the compiler may neither fuse the multiplication that made v into a following addition (a
/// fused multiply-add rounds once where the code below rounds twice) nor move the rounding. Needed for the products
/// that are not exact; the exact ones (n L1, n L2, 0 and 1 masks) give the same bits fused or not.
template <class S>
inline S rounded(S v) noexcept {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__SSE2_MATH__))
  __asm__("" : "+x"(v));
#elif defined(__GNUC__) && defined(__aarch64__)
  __asm__("" : "+w"(v));
#elif defined(__GNUC__)
  __asm__ __volatile__("" : "+m"(v));
#endif
  return v;
}

/// The period 2 pi in parts (Cody and Waite 1980): 2 pi = T + L1 + L2 + L3 to about 2^-170 relative (computed with
/// 400-bit arithmetic). T is the number of type S nearest 2 pi (double: 2.449e-16 below 2 pi, float: 1.748e-7 above).
/// L1 and L2 have 26 (double) or 12 (float) significant bits, so n L1 and n L2 are exact for |n| < 2^27 (2^12); L3 is
/// the rest rounded to S. Q is that limit in whole periods; PI is the S number nearest pi, U the spacing of S at PI.
/// SPLIT is (U - 2 (pi - PI)) / 2: an exact value -PI + d (d the rounding error of a result that rounds to -PI) is
/// nearer PI (on the circle) than -PI + U when d < SPLIT. TOP is the largest number of S below 2 pi, HALF_GAP half the
/// distance from TOP to 2 pi: an exact value above TOP + HALF_GAP is nearer 2 pi (= 0 on the circle) than TOP.
template <class S>
struct TwoPi;

template <>
struct TwoPi<double> {
  static constexpr double T = 6.283185307179586;  // 2 pi, binary64
  static constexpr double L1 = 2.4492935728214377e-16;
  static constexpr double L2 = 2.5473268713939197e-24;
  static constexpr double L3 = -5.989539619436679e-33;
  static constexpr double Q = 134217728.0;  // 2^27
  static constexpr double PI = 3.141592653589793;
  static constexpr double U = 4.440892098500626e-16;
  static constexpr double SPLIT = 9.957992501029599e-17;
  static constexpr double TOP = T;                                    // the largest number below 2 pi
  static constexpr double HALF_GAP = 0.5 * (2.4492935728214377e-16 + 2.5473268713939197e-24);  // (2 pi - TOP) / 2
};

template <>
struct TwoPi<float> {
  static constexpr float T = 6.2831855f;  // 2 pi, binary32 (6.2831854820251465)
  static constexpr float L1 = -1.7485581e-07f;
  static constexpr float L2 = 1.0253132e-11f;
  static constexpr float L3 = 2.4492937e-16f;
  static constexpr float Q = 4096.0f;  // 2^12
  static constexpr float PI = 3.1415927f;
  static constexpr float U = 2.3841858e-07f;
  static constexpr float SPLIT = 2.0663207e-07f;
  static constexpr float TOP = 6.283185f;          // the largest number below 2 pi (6.283185005187988)
  static constexpr float HALF_GAP = 1.5099580e-07f;  // (2 pi - TOP) / 2
};

/// ssa in radians: the number of type S nearest x - 2 pi k in (-pi, pi] (see the header). The same operations in the
/// same order as Python kernels.ssa; the 0/1 masks are the comparisons.
template <class S>
S ssa_rad(S angle) noexcept {
  if constexpr (!std::is_same_v<S, float> && !std::is_same_v<S, double>) {
    return reduce_signed(angle, S(2) * more_transformations::detail::pi<S>());  // long double: the reduction by T alone
  } else {
  using C = TwoPi<S>;
  const S t_lo = C::L1 + C::L2;  // 2 pi - T to the precision of S: the range decisions
  constexpr bool t_above = (C::L1 + C::L2) < S(0);  // T above 2 pi (float): pi(S) is above pi
  // pi(S) is the half turn: ssa(+-pi(S)) = pi(S), as in double (there pi(S) is below pi and the edge rule below gives
  // it)
  if constexpr (t_above) {
    if (angle == C::PI || angle == -C::PI) return C::PI;
  }
  const S r0 = std::fmod(angle, C::T);                // exact: angle = q T + r
  const S q = std::nearbyint((angle - r0) / C::T);    // the whole periods removed, an integer
  const S small = static_cast<S>(std::abs(q) < C::Q);  // the low part is applied
  const S qs = q * small;
  const S lo = S(0.5) * small * t_lo;  // pi = PI + lo, or PI alone for a large angle
  // c = +1 when the exact value r - q (2 pi - T) is at or below -pi, -1 when it is above pi
  const S qt = rounded(qs * t_lo);
  const S c = static_cast<S>((r0 + C::PI) <= qt - lo) * S(1) - static_cast<S>((r0 - C::PI) > qt + lo) * S(1);
  // r + c T, exact (Sterbenz); r - (+0) keeps r = -0 (r + 0 would give +0)
  const S r = r0 - (S(0) - c * C::T);
  // the whole periods removed; 0 for an angle in (-pi, pi]: v below is r = x. The + 0 makes n = +0 where it would be -0
  // (a negative large angle), which would turn r = -0 into +0
  const S n = (q - c) * small + S(0);
  // n L1 is exact; for n = 0 and L1 < 0 (float) it is -0, which would turn r = -0 into +0 in r - p1: take +0
  const S p1 = t_above ? (n == S(0) ? S(0) : n * C::L1) : n * C::L1;
  const S s = r - p1;           // error-free two-sum: s + e = r - p1 exactly
  const S b = s - r;
  const S e = (r - (s - b)) - (p1 + b);
  const S p2 = n * C::L2;  // exact
  const S s2 = s - p2;     // error-free two-sum: s2 + e2 = s - p2 exactly
  const S b2 = s2 - s;
  const S e2 = (s - (s2 - b2)) - (p2 + b2);
  const S p3 = rounded(n * C::L3);
  // what is left is far below the spacing at the result. The + 0: n L3 = -0 for n = 0 and L3 < 0 (double), and
  // v = -0 - (-0) would be +0
  const S tail = ((p3 - e) - e2) + S(0);
  const S v = s2 - tail;  // one rounding of r - n (L1 + L2 + L3)
  // v = -PI is out of the range: the nearest point of the range on the circle, from v's rounding error d (the exact
  // value is v + d; d = 0 for the input -PI itself, which gives pi)
  const S d = (s2 - v) - tail;
  const S at = static_cast<S>(v == -C::PI) * S(1);
  const S to_pi = at * static_cast<S>(d < C::SPLIT);
  return v - (S(0) - (to_pi * C::T + (at - to_pi) * C::U));  // v - (+0) keeps v = -0
  }
}

/// wrap_0_2pi in radians: the number of type S nearest x - 2 pi k in [0, 2 pi) (see the header).
template <class S>
S wrap_rad(S angle) noexcept {
  if constexpr (!std::is_same_v<S, float> && !std::is_same_v<S, double>) {
    return reduce_positive(angle, S(2) * more_transformations::detail::pi<S>());
  } else {
  using C = TwoPi<S>;
  const S t_lo = C::L1 + C::L2;
  const S r = std::fmod(angle, C::T);  // exact: angle = q T + r
  const S q = std::nearbyint((angle - r) / C::T);
  const S small = static_cast<S>(std::abs(q) < C::Q);
  const S qs = q * small;
  S c = static_cast<S>(r < rounded(qs * t_lo)) * S(1);  // the exact value r - q (2 pi - T) is negative: one more period
  constexpr bool t_above = (C::L1 + C::L2) < S(0);  // T above 2 pi (float)
  if constexpr (t_above) {
    // q (2 pi - T) reaches 7e-4 in float, so the exact value r - q (2 pi - T) lies in (-T - 7e-4, T + 7e-4): a second
    // period more when it is below -2 pi, one less when it is at or above 2 pi (r + T and r - T are exact there)
    c += static_cast<S>((r + C::T) < rounded((qs - S(1)) * t_lo)) * small;
    c -= static_cast<S>((r - C::T) >= rounded((qs + S(1)) * t_lo)) * small;
  }
  const S a = c * C::T;
  // error-free two-sum: s0 + e0 = a + r exactly (|a| >= |r| when c = 1; e0 = 0 when c = 0)
  const S s0 = a + r;
  const S e0 = r - (s0 - a);
  const S n = (qs - c) * small;
  const S p1 = n * C::L1;  // exact (-0 for n = 0 in float: s0 - p1 is then s0 + 0; the final (v + 0) fixes -0)
  const S s1 = s0 - p1;    // error-free two-sum: s1 + e1 = s0 - p1 exactly
  const S b = s1 - s0;
  const S e1 = (s0 - (s1 - b)) - (p1 + b);
  const S p2 = n * C::L2;  // exact
  const S s = s1 - p2;     // error-free two-sum: s + e2 = s1 - p2 exactly
  const S b2 = s - s1;
  const S e2 = (s1 - (s - b2)) - (p2 + b2);
  const S p3 = rounded(n * C::L3);
  const S tail = ((p3 - e1) - e0) - e2;
  const S v = s - tail;  // one rounding of the exact value
  // The exact value is in [0, 2 pi) and the range holds the numbers of S up to TOP, the largest below 2 pi (double: T,
  // float: the one below T, as T is above 2 pi). The point of the range nearest the exact value on the circle is 0
  // when the value is above TOP + HALF_GAP, that is nearer 2 pi (= 0 on the circle) than TOP. For a large angle (the
  // period T alone) the sum that rounds to T itself.
  const S near_two_pi = static_cast<S>(((s - C::TOP) - tail) > C::HALF_GAP) * small +
                        static_cast<S>(s0 >= C::T) * (S(1) - small);
  return (v + S(0)) * (S(1) - near_two_pi);
  }
}

/// Course of the planar vector (n, e): ssa(atan2(e, n)), 0 for a zero vector of either sign of zero.
template <class S>
S course(S n, S e) noexcept {
  const bool nonzero = (n != S(0)) || (e != S(0));
  return ssa_rad(std::atan2(e, n)) * static_cast<S>(nonzero);
}

template <class S>
S apply_wrap(S course, Wrap wrap) noexcept {
  return wrap == Wrap::signed_ ? course : wrap_rad(course);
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
/// returned unchanged (tiny angles and the sign of zero included); nan and inf give nan. In radians the result is the
/// number of type S nearest the exact x - 2 pi k with the true 2 pi, for |x| below 2^27 T (8.4e8, double) or 2^12 T
/// (2.6e4, float), T the number of S nearest 2 pi: x is reduced by T (fmod, exact), a whole period is moved, and the
/// low part 2 pi - T, carried in three parts, is subtracted with the roundings of the first two subtractions kept and
/// one final rounding (Cody and Waite 1980, Software Manual for the Elementary Functions, ch. 8). A reduction by T
/// alone is off by 2 pi - T per period (2.4e-16 in double). Beyond the limit the result is the reduction by T alone.
/// The range holds the numbers of S above -pi(S) up to pi(S): -pi(S) is out, and an exact result that rounds to it
/// gives the point of the range nearest it on the circle (pi(S) or the least number above -pi(S)). The degree form is
/// exact.
template <class S>
S ssa(S x, Unit unit = Unit::rad) noexcept {
  more_transformations::detail::check_scalar<S>();
  return unit == Unit::rad ? detail::ssa_rad(x) : detail::reduce_signed(x, S(360));
}

/// Angle in [0, 2 pi) or [0, 360). In radians the number of type S nearest the exact x - 2 pi k, reduced in parts as in
/// ssa (limits as there; beyond, the reduction by T alone). An exact value that rounds to a number out of the range
/// gives the point of the range nearest it on the circle: 0 for a tiny negative angle (wrap_0_2pi(-1e-20) is 0), and
/// in double wrap_0_2pi(2 pi(S)) = 2 pi(S), which is below 2 pi. In degrees fmod plus 360 for a negative remainder,
/// never 360 itself. -0 gives +0; nan and inf give nan.
template <class S>
S wrap_0_2pi(S x, Unit unit = Unit::rad) noexcept {
  more_transformations::detail::check_scalar<S>();
  return unit == Unit::rad ? detail::wrap_rad(x) : detail::reduce_positive(x, S(360));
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
/// The weights are divided by their largest magnitude first (the mean is unchanged, the sums stay finite). When the
/// resultant length is at most 1e-12 sum(|w|) (scaled to the precision of S), for example for [0, pi], or all weights
/// are zero, the direction is undefined and 0 is returned. One mean per call.
///
/// signed_weights: accept weights of either sign. The sigma-point weights of the unscented transform "can be positive
/// or negative", and the statistics of a function of the state are the weighted sums of its values at the sigma points
/// (Julier and Uhlmann 2004, sec. III-A, eqs. 8-9, p. 405); the mean of an angle is then the atan2 of the weighted
/// sums of its sine and cosine, the direction of the weighted resultant. With non-negative weights both settings give
/// the same result.
/// Throws std::invalid_argument for an empty x, weights of another size than x, or a negative weight when
/// signed_weights is false.
template <class DX, class DW>
typename DX::Scalar circular_mean(const Eigen::MatrixBase<DX>& x, const Eigen::MatrixBase<DW>& weights,
                                  bool signed_weights = false) {
  using S = typename DX::Scalar;
  static_assert(std::is_same<S, typename DW::Scalar>::value, "angles and weights must have one scalar type");
  more_transformations::detail::check_scalar<S>();
  if (x.size() == 0) throw std::invalid_argument("circular_mean needs at least one angle");
  if (weights.size() != x.size()) throw std::invalid_argument("weights must have as many elements as x");
  S w_max = std::abs(weights(0));  // the largest |w|; a nan weight makes it nan, and then no weight is used
  for (Eigen::Index i = 0; i < weights.size(); ++i) {
    const S w = weights(i);
    if (!signed_weights && w < S(0))
      throw std::invalid_argument("weights must be non-negative (signed_weights = true accepts either sign)");
    if (std::isnan(w) || std::abs(w) > w_max) w_max = std::abs(w);
  }
  S sum_s = S(0), sum_c = S(0), sum_w = S(0);
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    const S w = w_max > S(0) ? weights(i) / w_max : S(0);  // scale-free mean
    sum_s += w * std::sin(x(i));
    sum_c += w * std::cos(x(i));
    sum_w += std::abs(w);  // sum(w) for non-negative weights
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
