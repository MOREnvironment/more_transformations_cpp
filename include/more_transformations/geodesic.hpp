// Geodesic distance, bearing and destination on a sphere and on the WGS-84 ellipsoid, and degree formats.
//
// Geodetic coordinates are (lat, lon) in degrees (radians with Unit::rad). A point comes first and the reference
// after it. Bearings are clockwise from north and are in `unit` too. Single values only.
//
// Sphere (radius R):
// - distance, haversine form: a = sin^2(dphi/2) + cos phi1 cos phi2 sin^2(dlambda/2), evaluated as
//   c = 2 atan2(sqrt(a), sqrt(1 - a)), d = R c (Snyder 1987, eq. 5-3a, p. 30);
// - initial bearing atan2(sin dlambda cos phi2, cos phi1 sin phi2 - sin phi1 cos phi2 cos dlambda) (Snyder 1987,
//   eq. 5-4b, p. 30), normalised to [0, 2 pi);
// - destination: sin phi2 = sin phi1 cos delta + cos phi1 sin delta cos theta (Snyder 1987, eq. 5-5, p. 31),
//   lambda2 = lambda1 + atan2(sin theta sin delta cos phi1, cos delta - sin phi1 sin phi2), delta = d / R (eq. 5-6,
//   p. 31, numerator and denominator multiplied by cos phi1 > 0 and eq. 5-5 substituted);
// - degrees, minutes, seconds: deg + min/60 + sec/3600, the definition of the sexagesimal units.
//
// WGS-84 (Model::wgs84): the direct and the inverse geodesic problem by the algorithms of Karney (2013). The geodesic
// is mapped on an auxiliary sphere (eqs. 5-14); the distance and the longitude are Fourier series in the sixth
// order of the flattening (eqs. 15-26, 38-43), summed by Clenshaw's method (section 7); the direct problem inverts
// the distance series (eqs. 7, 15, 20); the inverse problem is a root search on the azimuth by Newton's method
// (eqs. 44-47), started from the great circle (eqs. 48-51) or, for nearly antipodal points, from the astroid
// (eqs. 52-57); the meridional and the equatorial geodesics are closed forms. The solver is written for the scalar
// of the call: in double the distance is accurate to about 10 nm and the azimuth to a few nano-degrees; in float to
// about 2 m in 20 000 km. The product b A1 is held as an unevaluated sum of two numbers of the scalar so that the
// rounding of b does not limit a long geodesic.
//
// Differences from the Python library 1.0.0 (not from its numbers): none in the results; the errors are the Python
// ValueErrors as std::invalid_argument (a non-finite latitude, longitude or azimuth on the ellipsoid, a radius that
// is not positive), and `decimal_to_dms` and `decimal_to_dm` also throw for a non-finite value.
//
// References:
// - Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87(1), 43-55. doi:10.1007/s00190-012-0578-z.
// - Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey Professional Paper 1395.
//   Eqs. 5-3a, 5-4b, 5-5, 5-6, pp. 30-31.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "more_transformations/angles.hpp"
#include "more_transformations/constants.hpp"
#include "more_transformations/detail/checks.hpp"
#include "more_transformations/detail/units.hpp"
#include "more_transformations/options.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::geodesic {

/// Degrees (signed float, a signed zero for -0.5), whole minutes and seconds of an angle; minutes and seconds are
/// magnitudes.
template <class S>
struct Dms {
  S degrees;
  int minutes;
  S seconds;
};

/// Degrees (signed float) and decimal minutes (a magnitude) of an angle.
template <class S>
struct Dm {
  S degrees;
  S minutes;
};

namespace detail {

using more_transformations::detail::K;
using more_transformations::detail::from_rad;
using more_transformations::detail::to_rad;

// Constants of the WGS-84 solver in double, then rounded to the scalar. The names of the paper: f the flattening,
// n = f / (2 - f) the third flattening (eq. 2), e'^2 the second eccentricity squared.
inline constexpr double F = constants::WGS84_F;
inline constexpr double F1 = 1.0 - constants::WGS84_F;  // b / a
inline constexpr double N3 = constants::WGS84_F / (2.0 - constants::WGS84_F);

/// b = a (1 - f) as an unevaluated sum of two doubles, from the exact rational b = a (1/f - 1) / (1/f) with
/// a = 6378137 and 1/f = 298.257223563 = 298257223563 / 10^9: b = 6378137 * 297257223563 / 298257223563.
/// The distance and the arc are related by b A1 (eq. 7); one double for b would be the largest error of a long geodesic.
struct BHiLo {
  double hi;
  double lo;
};
inline BHiLo b_hi_lo() {
  // Long division in integers: b = q + r / den, the fraction in three chunks of 24 bits, then the unevaluated sum.
  const unsigned long long num = 6378137ULL * 297257223563ULL;  // 1.9e18, below 2^63
  const unsigned long long den = 298257223563ULL;                // below 2^39, so t << 24 stays below 2^63
  const unsigned long long q = num / den;
  unsigned long long t = num % den;
  unsigned long long digit[3];
  for (int k = 0; k < 3; ++k) {
    t <<= 24;
    digit[k] = t / den;
    t %= den;
  }
  const double x1 = static_cast<double>(q) + std::ldexp(static_cast<double>(digit[0]), -24);  // 47 bits: exact
  const double x2 = std::ldexp(static_cast<double>(digit[1]), -48) + std::ldexp(static_cast<double>(digit[2]), -72) +
                    std::ldexp(static_cast<double>(t) / static_cast<double>(den), -72);
  const double hi = x1 + x2;
  const double bb = hi - x1;
  const double lo = (x1 - (hi - bb)) + (x2 - bb);  // exact rounding error of the sum
  return {hi, lo};
}

/// Horner's rule for c[0] + c[1] x + ... + c[n-1] x^(n-1).
template <class S>
S horner(S x, const double* c, int n) noexcept {
  S r = S(0);
  for (int i = n - 1; i >= 0; --i) r = r * x + K<S>(c[i]);
  return r;
}
inline double horner_d(double x, const double* c, int n) noexcept {
  double r = 0.0;
  for (int i = n - 1; i >= 0; --i) r = r * x + c[i];
  return r;
}

/// A_3 (eq. 24) and C_3l (eq. 25) as series in eps whose coefficients are polynomials in n, to total order 5 in eps
/// and n: each row lists, for one power of eps, the coefficients of 1, n, n^2. The parenthesised expressions depend
/// on n only; evaluated once, in double.
struct Series3 {
  double a3[6];
  double c3[5][5];  // c3[l][k]: coefficient of eps^(l+1+k) in C_3,l+1
};
inline const Series3& series3() {
  static const Series3 s = [] {
    Series3 o{};
    const double a3_rows[6][3] = {{1.0, 0, 0},       {-1.0 / 2, 1.0 / 2, 0}, {-1.0 / 4, -1.0 / 8, 3.0 / 8},
                                  {-1.0 / 16, -3.0 / 16, -1.0 / 16}, {-3.0 / 64, -1.0 / 32, 0}, {-3.0 / 128, 0, 0}};
    const int a3_len[6] = {1, 2, 3, 3, 2, 1};
    for (int k = 0; k < 6; ++k) o.a3[k] = horner_d(N3, a3_rows[k], a3_len[k]);
    // C_31: eps^1 ... eps^5; C_32: eps^2 ... eps^5; C_33: eps^3 ... eps^5; C_34: eps^4, eps^5; C_35: eps^5
    const double c31[5][3] = {{1.0 / 4, -1.0 / 4, 0}, {1.0 / 8, 0.0, -1.0 / 8}, {3.0 / 64, 3.0 / 64, -1.0 / 64},
                              {5.0 / 128, 1.0 / 64, 0}, {3.0 / 128, 0, 0}};
    const int l31[5] = {2, 3, 3, 2, 1};
    const double c32[4][3] = {{1.0 / 16, -3.0 / 32, 1.0 / 32}, {3.0 / 64, -1.0 / 32, -3.0 / 64}, {3.0 / 128, 1.0 / 128, 0},
                              {5.0 / 256, 0, 0}};
    const int l32[4] = {3, 3, 2, 1};
    const double c33[3][3] = {{5.0 / 192, -3.0 / 64, 5.0 / 192}, {3.0 / 128, -5.0 / 192, 0}, {7.0 / 512, 0, 0}};
    const int l33[3] = {3, 2, 1};
    const double c34[2][3] = {{7.0 / 512, -7.0 / 256, 0}, {7.0 / 512, 0, 0}};
    const int l34[2] = {2, 1};
    const double c35[1][3] = {{21.0 / 2560, 0, 0}};
    const int l35[1] = {1};
    for (int k = 0; k < 5; ++k) o.c3[0][k] = horner_d(N3, c31[k], l31[k]);
    for (int k = 0; k < 4; ++k) o.c3[1][k] = horner_d(N3, c32[k], l32[k]);
    for (int k = 0; k < 3; ++k) o.c3[2][k] = horner_d(N3, c33[k], l33[k]);
    for (int k = 0; k < 2; ++k) o.c3[3][k] = horner_d(N3, c34[k], l34[k]);
    o.c3[4][0] = horner_d(N3, c35[0], l35[0]);
    return o;
  }();
  return s;
}

/// Everything of the solver that depends on the scalar: the constants rounded to S and the tolerances tied to
/// binary64 rounding, scaled to the precision of S.
template <class S>
struct Ctx {
  S f = K<S>(F), f1 = K<S>(F1), n = K<S>(N3), a = K<S>(constants::WGS84_A), e2 = K<S>(constants::WGS84_E2),
    ep2 = K<S>(constants::WGS84_EP2), b_hi, b_lo;
  S tiny = std::sqrt(std::numeric_limits<S>::min());  // keeps cos(beta) of a pole away from zero
  S v_tol = more_transformations::detail::rounding_tol<S>(4.4e-16);   // accepted error of lambda_12: 2 ulp of pi
  S v_noise = more_transformations::detail::rounding_tol<S>(4e-15);   // accepted after noise_iter iterations
  S angle_res = more_transformations::detail::rounding_tol<S>(4.5e-16);  // resolution of an azimuth kept as an angle
  S eps = std::numeric_limits<S>::epsilon();
  Ctx() {
    const BHiLo b = b_hi_lo();
    b_hi = K<S>(b.hi);
    b_lo = K<S>((b.hi - static_cast<double>(b_hi)) + b.lo);  // the rest of b, exact in double, rounded once
  }
  static constexpr int newton_max = 80;
  static constexpr int noise_iter = 40;
  static constexpr double short_line = 5e-5;  // sin(sigma_12) below which the great circle of eqs. 49-51 is the solution
};

template <class S>
const Ctx<S>& ctx() {
  static const Ctx<S> c;
  return c;
}

// Series in eps (Karney 2013): A_1 (eq. 17), A_2 (eq. 42), C_1l (eq. 18), C'_1l (eq. 21), C_2l (eq. 43), A_3 (eq. 24)
// and C_3l (eq. 25).
template <class S>
S a1(S eps) noexcept {
  const double c[4] = {1.0, 1.0 / 4, 1.0 / 64, 1.0 / 256};
  return horner(eps * eps, c, 4) / (S(1) - eps);
}
/// A_1 - 1 without cancellation: A_1 = (1 + t) / (1 - eps) (eq. 17).
template <class S>
S a1m1(S eps) noexcept {
  const double c[3] = {1.0 / 4, 1.0 / 64, 1.0 / 256};
  const S t = eps * eps * horner(eps * eps, c, 3);
  return (t + eps) / (S(1) - eps);
}
template <class S>
S a2(S eps) noexcept {
  const double c[4] = {1.0, 1.0 / 4, 9.0 / 64, 25.0 / 256};
  return (S(1) - eps) * horner(eps * eps, c, 4);
}
template <class S>
S a3(S eps) noexcept {
  const Series3& s = series3();
  return horner(eps, s.a3, 6);
}

template <class S>
using Six = std::array<S, 6>;

/// The powers eps^1 ... eps^6.
template <class S>
Six<S> powers(S eps) noexcept {
  const S p2 = eps * eps, p3 = p2 * eps, p4 = p2 * p2, p5 = p4 * eps, p6 = p3 * p3;
  return {eps, p2, p3, p4, p5, p6};
}

template <class S>
Six<S> c1(S eps) noexcept {
  const S e2 = eps * eps;
  const auto p = powers(eps);
  const double r1[3] = {-1.0 / 2, 3.0 / 16, -1.0 / 32}, r2[3] = {-1.0 / 16, 1.0 / 32, -9.0 / 2048},
               r3[2] = {-1.0 / 48, 3.0 / 256}, r4[2] = {-5.0 / 512, 3.0 / 512};
  return {p[0] * horner(e2, r1, 3), p[1] * horner(e2, r2, 3), p[2] * horner(e2, r3, 2), p[3] * horner(e2, r4, 2),
          p[4] * K<S>(-7.0 / 1280), p[5] * K<S>(-7.0 / 2048)};
}
template <class S>
Six<S> c1p(S eps) noexcept {
  const S e2 = eps * eps;
  const auto p = powers(eps);
  const double r1[3] = {1.0 / 2, -9.0 / 32, 205.0 / 1536}, r2[3] = {5.0 / 16, -37.0 / 96, 1335.0 / 4096},
               r3[2] = {29.0 / 96, -75.0 / 128}, r4[2] = {539.0 / 1536, -2391.0 / 2560};
  return {p[0] * horner(e2, r1, 3), p[1] * horner(e2, r2, 3), p[2] * horner(e2, r3, 2), p[3] * horner(e2, r4, 2),
          p[4] * K<S>(3467.0 / 7680), p[5] * K<S>(38081.0 / 61440)};
}
template <class S>
Six<S> c2(S eps) noexcept {
  const S e2 = eps * eps;
  const auto p = powers(eps);
  const double r1[3] = {1.0 / 2, 1.0 / 16, 1.0 / 32}, r2[3] = {3.0 / 16, 1.0 / 32, 35.0 / 2048},
               r3[2] = {5.0 / 48, 5.0 / 256}, r4[2] = {35.0 / 512, 7.0 / 512};
  return {p[0] * horner(e2, r1, 3), p[1] * horner(e2, r2, 3), p[2] * horner(e2, r3, 2), p[3] * horner(e2, r4, 2),
          p[4] * K<S>(63.0 / 1280), p[5] * K<S>(77.0 / 2048)};
}
/// C_3l, l = 1..5 (the sixth entry is 0): the first power of eps of C_3l is eps^l.
template <class S>
Six<S> c3(S eps) noexcept {
  const Series3& s = series3();
  const auto p = powers(eps);
  const int len[5] = {5, 4, 3, 2, 1};
  Six<S> out{};
  for (int l = 0; l < 5; ++l) out[static_cast<std::size_t>(l)] = p[static_cast<std::size_t>(l)] * horner(eps, s.c3[l], len[l]);
  return out;
}

/// sum_l c[l-1] sin(2 l sigma) by Clenshaw summation (Karney 2013, sect. 7); ssig and csig are sin and cos of sigma.
template <class S>
S sin_series(S ssig, S csig, const Six<S>& c) noexcept {
  const S y = S(2) * (csig - ssig) * (csig + ssig);  // 2 cos(2 sigma)
  S b1 = S(0), b2 = S(0);
  for (int k = 5; k >= 0; --k) {
    const S t = c[static_cast<std::size_t>(k)] + y * b1 - b2;
    b2 = b1;
    b1 = t;
  }
  return S(2) * ssig * csig * b1;  // sin(2 sigma) b_1
}

/// a + b as a rounded sum and its exact rounding error.
template <class S>
void two_sum(S a, S b, S& s, S& err) noexcept {
  s = a + b;
  const S bb = s - a;
  err = (a - (s - bb)) + (b - bb);
}
/// a b as a rounded product and its exact rounding error (a fused multiply-add keeps the rounding of the product).
template <class S>
void two_prod(S a, S b, S& p, S& err) noexcept {
  p = a * b;
  err = std::fma(a, b, -p);
}

/// b A_1 (eq. 7) as an unevaluated sum (hi, lo).
template <class S>
void b_a1(const Ctx<S>& c, S eps, S& hi, S& lo) noexcept {
  const S m1 = a1m1(eps);
  two_sum(c.b_hi, c.b_lo + c.b_hi * m1 + c.b_lo * m1, hi, lo);
}

/// The pair (s, c) scaled to unit length.
template <class S>
void norm(S& s, S& c) noexcept {
  const S r = std::hypot(s, c);
  s /= r;
  c /= r;
}

/// y - x in degrees reduced to [-180, 180], with a single final rounding. std::invalid_argument for an infinite
/// angle (the Python ValueError of math.remainder); nan stays nan.
template <class S>
S ang_diff(S x, S y) {
  if (std::isinf(x) || std::isinf(y)) throw std::invalid_argument("angle must be finite");
  S s, e;
  two_sum(std::remainder(-x, S(360)), std::remainder(y, S(360)), s, e);
  S d = std::remainder(s, S(360));
  S d2, e2;
  two_sum(d, e, d2, e2);
  if (d2 == S(180) && e2 > S(0)) d2 = S(-180);
  return d2 + e2;
}

/// sin and cos of x degrees, exact at multiples of 90 degrees. std::invalid_argument for a non-finite angle.
template <class S>
void sincosd(S x, S& s, S& c) {
  if (!std::isfinite(x)) throw std::invalid_argument("angle must be finite");
  const S r = std::remainder(x, S(90));  // exact, in [-45, 45]
  S q = std::fmod(std::round((x - r) / S(90)), S(4));
  if (q < S(0)) q += S(4);
  const S rr = to_rad(r, Unit::deg);
  const S sn = std::sin(rr), cs = std::cos(rr);
  switch (static_cast<int>(q)) {
    case 0: s = sn; c = cs; break;
    case 1: s = cs; c = -sn; break;
    case 2: s = -sn; c = -cs; break;
    default: s = -cs; c = sn; break;
  }
}

/// Result of the hybrid problem.
template <class S>
struct Lambda12 {
  S lam12, salp2, calp2, sig12, s12x, m12b, dlam12, eps;
};

/// Hybrid geodesic problem: from point 1 with azimuth alpha_1 to the first crossing of the parallel of point 2.
/// lam12 is the longitude difference lambda_12 [rad]; salp2 and calp2 are sin and cos of the azimuth at point 2;
/// sig12 the arc sigma_12; s12x the bracket (I1(sigma_2) - I1(sigma_1)) / A1 of eq. 15 (s_12 = b A1 s12x); m12b the
/// reduced length m_12 / b; dlam12 the derivative d lambda_12 / d alpha_1 (eq. 46, its limit eq. 47).
template <class S>
Lambda12<S> lambda12(const Ctx<S>& c, S sbet1, S cbet1, S sbet2, S cbet2, S salp1, S calp1) noexcept {
  if (sbet1 == S(0) && calp1 == S(0)) calp1 = -c.tiny;  // eq. 11 is indeterminate for an equatorial start: the limit
  // Clairaut (eqs. 5, 10): sin(a0) = sin(a1) cos(b1)
  const S salp0 = salp1 * cbet1;
  const S calp0 = std::hypot(calp1, salp1 * sbet1);
  // point 1: eqs. 11 and 12
  S ssig1 = sbet1, csig1 = calp1 * cbet1;
  norm(ssig1, csig1);
  S somg1 = salp0 * sbet1, comg1 = calp1 * cbet1;
  norm(somg1, comg1);
  // point 2: sin(a2) cos(b2) = sin(a0) (eq. 5); cos(a2) from eq. 45
  const S salp2 = cbet2 != cbet1 ? salp0 / cbet2 : salp1;
  S calp2;
  if (cbet2 != cbet1 || std::abs(sbet2) != -sbet1) {
    S dc2;
    if (cbet1 < -sbet1) {
      dc2 = (cbet2 - cbet1) * (cbet1 + cbet2);  // cos^2(b2) - cos^2(b1)
    } else {
      dc2 = (sbet1 - sbet2) * (sbet1 + sbet2);  // the same, from sin^2(b1) - sin^2(b2)
    }
    const S t = calp1 * cbet1;
    calp2 = std::sqrt(t * t + dc2) / cbet2;  // eq. 45
  } else {
    calp2 = std::abs(calp1);
  }
  S ssig2 = sbet2, csig2 = calp2 * cbet2;  // eq. 11
  norm(ssig2, csig2);
  S somg2 = salp0 * sbet2, comg2 = calp2 * cbet2;  // eq. 12
  norm(somg2, comg2);
  const S sig12 = std::atan2(std::max(S(0), csig1 * ssig2 - ssig1 * csig2), csig1 * csig2 + ssig1 * ssig2);
  const S omg12 = std::atan2(std::max(S(0), comg1 * somg2 - somg1 * comg2), comg1 * comg2 + somg1 * somg2);
  // expansion parameter (eqs. 9 and 16): k^2 = e'^2 cos^2(a0), eps = k^2 / (sqrt(1 + k^2) + 1)^2
  const S k2 = c.ep2 * calp0 * calp0;
  const S root = std::sqrt(S(1) + k2) + S(1);
  const S eps = k2 / (root * root);
  // longitude, eq. 8 with the series of eq. 23: lambda_12 = omega_12 - f sin(a0) [I3(s2) - I3(s1)]
  const Six<S> k3 = c3(eps);
  const S lam12 = omg12 - c.f * salp0 * a3(eps) * (sig12 + (sin_series(ssig2, csig2, k3) - sin_series(ssig1, csig1, k3)));
  // distance, eq. 7 with the series of eq. 15
  const Six<S> k1 = c1(eps);
  const S db1 = sin_series(ssig2, csig2, k1) - sin_series(ssig1, csig1, k1);
  const S s12x = sig12 + db1;
  // reduced length, eqs. 38, 40 and 41: J = I1 - I2
  const Six<S> k2s = c2(eps);
  const S db2 = sin_series(ssig2, csig2, k2s) - sin_series(ssig1, csig1, k2s);
  const S A1 = a1(eps), A2 = a2(eps);
  const S dj = (A1 - A2) * sig12 + (A1 * db1 - A2 * db2);  // J(sigma_2) - J(sigma_1)
  const S dn1 = std::sqrt(S(1) + k2 * ssig1 * ssig1);
  const S dn2 = std::sqrt(S(1) + k2 * ssig2 * ssig2);
  const S m12b = dn2 * (csig1 * ssig2) - dn1 * (ssig1 * csig2) - csig1 * csig2 * dj;
  // d lambda_12 / d alpha_1: eq. 46; its limit for cos(alpha_2) = 0: eq. 47 (the branch of the increasing side)
  const S dlam12 = calp2 == S(0) ? S(-2) * c.f1 * dn1 / sbet1 : c.f1 * m12b / (calp2 * cbet2);  // m_12 / a = (b / a) m12b
  return {lam12, salp2, calp2, sig12, s12x, m12b, dlam12, eps};
}

/// Distance s_12 = b A1 s12x (eqs. 7, 15), rounded once.
template <class S>
S distance(const Ctx<S>& c, S eps, S s12x) noexcept {
  S hi, lo;
  b_a1(c, eps, hi, lo);
  S p, e;
  two_prod(hi, s12x, p, e);
  return p + (e + lo * s12x);
}

/// Starting azimuth (sin, cos) for nearly antipodal points (eqs. 54-57). (x, y) are the scaled coordinates of point 2
/// around the antipode of point 1 (eq. 53), with x <= 0 and y <= 0.
template <class S>
void astroid_start(S x, S y, S& salp1, S& calp1) noexcept {
  if (y == S(0)) {  // eq. 57, the limit y -> 0; the root of eq. 55 vanishes
    salp1 = -x;
    calp1 = -std::sqrt(std::max(S(0), S(1) - x * x));
    return;
  }
  // positive root of mu^4 + 2 mu^3 + (1 - x^2 - y^2) mu^2 - 2 y^2 mu - y^2 = 0 (eq. 55): unique by Descartes' rule of
  // signs, found by bisection
  const S q = S(1) - x * x - y * y;
  const S y2 = y * y;
  auto poly = [&](S mu) { return (((mu + S(2)) * mu + q) * mu - S(2) * y2) * mu - y2; };
  S lo = S(0), hi = S(1);
  while (poly(hi) < S(0)) hi *= S(2);
  const S rel = more_transformations::detail::rounding_tol<S>(1e-17);
  for (int i = 0; i < 200; ++i) {
    const S mid = S(0.5) * (lo + hi);
    if (poly(mid) < S(0)) {
      lo = mid;
    } else {
      hi = mid;
    }
    if (hi - lo <= rel * hi) break;
  }
  const S mu = S(0.5) * (lo + hi);
  // eq. 56: alpha_1 = ph(y / mu - i x / (1 + mu))
  salp1 = -x / (S(1) + mu);
  calp1 = y / mu;
}

/// Longitude in [-180, 180), degrees.
template <class S>
S normalize_lon_deg(S lon) noexcept {
  const S r = angles::ssa(lon, Unit::deg);  // (-180, 180]
  return r == S(180) ? S(-180) : r;
}

template <class S>
struct Inverse {
  S s12, azi1, azi2;
};

/// Inverse geodesic problem on WGS-84, angles in degrees: the shortest distance [m] and the azimuths, clockwise
/// from north, at the first and the second point, in [-180, 180] degrees (Karney 2013, sects. 4 and 5).
template <class S>
Inverse<S> inverse(S lat1, S lon1, S lat2, S lon2) {
  const Ctx<S>& c = ctx<S>();
  const S nan = std::numeric_limits<S>::quiet_NaN();
  if (std::abs(lat1) > S(90) || std::abs(lat2) > S(90)) return {nan, nan, nan};
  // canonical configuration (eq. 44): lat1 <= 0, lat1 <= lat2 <= -lat1, 0 <= lon12 <= 180
  S lon12 = ang_diff(lon1, lon2);
  S lonsign = lon12 >= S(0) ? S(1) : S(-1);
  lon12 *= lonsign;
  const S swapp = std::abs(lat1) < std::abs(lat2) ? S(-1) : S(1);
  if (swapp < S(0)) {
    lonsign = -lonsign;
    std::swap(lat1, lat2);
  }
  const S latsign = lat1 < S(0) ? S(1) : S(-1);
  lat1 *= latsign;
  lat2 *= latsign;
  // reduced latitudes, eq. 6: tan(beta) = (1 - f) tan(phi)
  S sbet1, cbet1, sbet2, cbet2;
  sincosd(lat1, sbet1, cbet1);
  sbet1 *= c.f1;
  norm(sbet1, cbet1);
  cbet1 = std::max(c.tiny, cbet1);
  sincosd(lat2, sbet2, cbet2);
  sbet2 *= c.f1;
  norm(sbet2, cbet2);
  cbet2 = std::max(c.tiny, cbet2);
  S slam12, clam12;
  sincosd(lon12, slam12, clam12);
  const S lam12 = to_rad(lon12, Unit::deg);

  S salp1 = nan, calp1 = nan, salp2 = nan, calp2 = nan, s12 = nan;
  bool solved = false;
  if (lat1 == S(-90) || slam12 == S(0)) {
    // meridional geodesic: alpha_1 = lambda_12 (0 or 180 degrees; at a pole also lambda_12)
    salp1 = slam12;
    calp1 = clam12;
    const Lambda12<S> l = lambda12(c, sbet1, cbet1, sbet2, cbet2, salp1, calp1);
    salp2 = l.salp2;
    calp2 = l.calp2;
    s12 = distance(c, l.eps, l.s12x);
    if (l.sig12 < S(1) || l.m12b >= S(0)) {  // no conjugate point passed: this is the shortest geodesic
      if (l.sig12 < S(3) * c.tiny || (l.sig12 < c.eps && (s12 < S(0) || l.m12b < S(0)))) s12 = S(0);
      solved = true;
    }
  }
  if (!solved && sbet1 == S(0) && S(180) - lon12 >= c.f * S(180)) {
    // equatorial geodesic, along the equator of length a lambda_12
    salp1 = salp2 = S(1);
    calp1 = calp2 = S(0);
    s12 = c.a * lam12;
    solved = true;
  }
  if (!solved) {
    // start (sect. 5): omega_12 = lambda_12 / wbar (eq. 48), great circle of eqs. 49-51
    const S cm = S(0.5) * (cbet1 + cbet2);
    const S wbar = std::sqrt(S(1) - c.e2 * (cm * cm));
    const S omg12 = lam12 / wbar;
    const S somg12 = std::sin(omg12), comg12 = std::cos(omg12);
    const S sbet12 = sbet2 * cbet1 - cbet2 * sbet1;
    const S sbet12a = sbet2 * cbet1 + cbet2 * sbet1;
    salp1 = cbet2 * somg12;  // imaginary part of z1
    if (comg12 >= S(0)) {    // real part of z1 = cb1 sb2 - sb1 cb2 cos(omega_12), without cancellation
      calp1 = sbet12 + cbet2 * sbet1 * somg12 * somg12 / (S(1) + comg12);
    } else {
      calp1 = sbet12a - cbet2 * sbet1 * somg12 * somg12 / (S(1) - comg12);
    }
    const S ssig12 = std::hypot(salp1, calp1);
    const S csig12 = sbet1 * sbet2 + cbet1 * cbet2 * comg12;  // eq. 51
    if (csig12 >= S(0) && ssig12 < K<S>(Ctx<S>::short_line)) {
      // short line: the great circle of the auxiliary sphere is the solution (Table 3)
      salp2 = cbet1 * somg12;  // imaginary part of z2
      if (comg12 >= S(0)) {    // real part of z2 = cb1 sb2 cos(omega_12) - sb1 cb2
        calp2 = sbet12 - cbet1 * sbet2 * somg12 * somg12 / (S(1) + comg12);
      } else {
        calp2 = -sbet12a + cbet1 * sbet2 * somg12 * somg12 / (S(1) - comg12);
      }
      norm(salp1, calp1);
      norm(salp2, calp2);
      s12 = c.a * wbar * std::atan2(ssig12, csig12);  // eq. 51
      solved = true;
    } else if (csig12 < S(0) && ssig12 < S(6) * std::abs(c.n) * more_transformations::detail::pi<S>() * cbet1 * cbet1) {
      // nearly antipodal: the astroid of eqs. 52-57 (scaled coordinates of eq. 53)
      const S lamx = std::atan2(-slam12, -clam12);  // lambda_12 - pi
      const S pi = more_transformations::detail::pi<S>();
      const S x = lamx / (c.f * pi * cbet1);
      const S y = std::atan2(sbet12a, cbet2 * cbet1 - sbet2 * sbet1) / (c.f * pi * cbet1 * cbet1);
      astroid_start(x, y, salp1, calp1);
    }
    if (!solved) {
      salp1 = std::max(salp1, c.tiny);  // alpha_1 lies in [0, pi] (eq. 44)
      norm(salp1, calp1);
    }
  }
  if (!solved) {
    // Newton's method on alpha_1 for the longitude (sect. 4), kept inside a bracket [alpha_a, alpha_b] of the
    // increasing function lambda_12(alpha_1)
    const S pi = more_transformations::detail::pi<S>();
    S alpha_a = S(0), alpha_b = pi;
    Lambda12<S> l{};
    for (int it = 0; it < Ctx<S>::newton_max; ++it) {
      l = lambda12(c, sbet1, cbet1, sbet2, cbet2, salp1, calp1);
      const S v = l.lam12 - lam12;
      // converged when lambda_12 agrees to round-off; the looser bound only ends a search that is stuck at the noise
      // of the evaluation
      if (!(std::abs(v) > (it < Ctx<S>::noise_iter ? c.v_tol : c.v_noise))) break;
      const S alpha = std::atan2(salp1, calp1);
      if (v > S(0)) {
        alpha_b = std::min(alpha_b, alpha);
      } else {
        alpha_a = std::max(alpha_a, alpha);
      }
      S dalp = l.dlam12 > S(0) ? -v / l.dlam12 : nan;  // Newton step
      const S room = v > S(0) ? alpha - alpha_a : alpha_b - alpha;  // room left in the direction of the step
      if (!(std::abs(dalp) < pi && (std::abs(dalp) <= room || std::abs(dalp) < c.angle_res))) {
        // Newton left the bracket (lambda_12 is monotone): bisect
        dalp = S(0.5) * (alpha_a + alpha_b) - alpha;
      }
      // rotate (sin, cos) by the step, which keeps the resolution near alpha_1 = 90 degrees
      const S sd = std::sin(dalp), cd = std::cos(dalp);
      const S ns = salp1 * cd + calp1 * sd, nc = calp1 * cd - salp1 * sd;
      salp1 = ns;
      calp1 = nc;
      norm(salp1, calp1);
    }
    salp2 = l.salp2;
    calp2 = l.calp2;
    s12 = distance(c, l.eps, l.s12x);
  }
  // back to the original configuration (eq. 44): undo the swap and the reflections
  if (swapp < S(0)) {
    std::swap(salp1, salp2);
    std::swap(calp1, calp2);
  }
  salp1 *= swapp * lonsign;
  calp1 *= swapp * latsign;
  salp2 *= swapp * lonsign;
  calp2 *= swapp * latsign;
  return {s12, from_rad(std::atan2(salp1, calp1), Unit::deg), from_rad(std::atan2(salp2, calp2), Unit::deg)};
}

template <class S>
struct Direct {
  S lat2, lon2, azi2;
};

/// Direct geodesic problem on WGS-84, angles in degrees: the point at distance s12 [m] along the geodesic that leaves
/// (lat1, lon1) with azimuth azi1 (Karney 2013, sect. 2); lon2 is in [-180, 180) and azi2, the azimuth of the geodesic
/// at the end, in [-180, 180].
template <class S>
Direct<S> direct(S lat1, S lon1, S azi1, S s12) {
  const Ctx<S>& c = ctx<S>();
  const S nan = std::numeric_limits<S>::quiet_NaN();
  if (std::abs(lat1) > S(90)) return {nan, nan, nan};
  S salp1, calp1;
  sincosd(azi1, salp1, calp1);
  S sbet1, cbet1;
  sincosd(lat1, sbet1, cbet1);
  sbet1 *= c.f1;
  norm(sbet1, cbet1);  // eq. 6
  cbet1 = std::max(c.tiny, cbet1);
  // triangle NEA, eqs. 5, 10, 11, 12
  const S salp0 = salp1 * cbet1;
  const S calp0 = std::hypot(calp1, salp1 * sbet1);
  S ssig1, csig1, somg1, comg1;
  if (sbet1 == S(0) && calp1 == S(0)) {
    ssig1 = S(0);  // equatorial start: eq. 11 is indeterminate, take sigma_1 = 0
    csig1 = S(1);
    somg1 = S(0);
    comg1 = S(1);
  } else {
    ssig1 = sbet1;
    csig1 = calp1 * cbet1;
    norm(ssig1, csig1);
    somg1 = salp0 * sbet1;
    comg1 = calp1 * cbet1;
    norm(somg1, comg1);
  }
  const S k2 = c.ep2 * calp0 * calp0;  // eq. 9
  const S root = std::sqrt(S(1) + k2) + S(1);
  const S eps = k2 / (root * root);  // eq. 16
  const Six<S> k1 = c1(eps);
  // sigma_2 from s_2 = s_1 + s_12 (eqs. 7, 15, 20); the arc sigma_12 = sigma_2 - sigma_1 is formed as
  // tau_12 + B1'(tau_2) + B1(sigma_1), where tau = s / (b A1) = sigma + B1(sigma): the large angles are never formed,
  // only their sines and cosines by addition formulas
  const S b11 = sin_series(ssig1, csig1, k1);
  const S sb = std::sin(b11), cb = std::cos(b11);
  const S stau1 = ssig1 * cb + csig1 * sb, ctau1 = csig1 * cb - ssig1 * sb;  // tau_1 = sigma_1 + B1(sigma_1)
  S hi, lo;
  b_a1(c, eps, hi, lo);  // tau_12 = s_12 / (b A1), a quotient by the unevaluated sum b A1, rounded once
  const S q = s12 / hi;
  S p, e;
  two_prod(q, hi, p, e);
  const S tau12 = q + (((s12 - p) - e) - q * lo) / hi;
  const S st = std::sin(tau12), ct = std::cos(tau12);
  const S stau2 = stau1 * ct + ctau1 * st, ctau2 = ctau1 * ct - stau1 * st;  // tau_2 = tau_1 + tau_12
  const S sig12 = tau12 + sin_series(stau2, ctau2, c1p(eps)) + b11;          // eq. 20
  const S ss = std::sin(sig12), cs = std::cos(sig12);
  const S ssig2 = ssig1 * cs + csig1 * ss, csig2 = csig1 * cs - ssig1 * ss;
  // triangle NEB, eqs. 14, 13, 12
  const S salp2 = salp0, calp2 = calp0 * csig2;
  const S sbet2 = calp0 * ssig2;
  const S cbet2 = std::max(c.tiny, std::hypot(salp0, calp0 * csig2));
  const S somg2 = salp0 * ssig2, comg2 = csig2;
  const S omg12 = std::atan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1);
  // longitude, eqs. 8, 23: lambda_12 = omega_12 - f sin(a0) [I3(sigma_2) - I3(sigma_1)]
  const Six<S> k3 = c3(eps);
  const S lam12 = omg12 - c.f * salp0 * a3(eps) * (sig12 + (sin_series(ssig2, csig2, k3) - sin_series(ssig1, csig1, k3)));
  const S lat2 = from_rad(std::atan2(sbet2, c.f1 * cbet2), Unit::deg);  // eq. 6
  const S lon2 = normalize_lon_deg(lon1 + from_rad(lam12, Unit::deg));
  return {lat2, lon2, from_rad(std::atan2(salp2, calp2), Unit::deg)};
}

/// sin and cos as Python's math.sin and math.cos: an infinite argument is a ValueError (nan is not).
template <class S>
S psin(S x) {
  if (std::isinf(x)) throw std::invalid_argument("angle must be finite");
  return std::sin(x);
}
template <class S>
S pcos(S x) {
  if (std::isinf(x)) throw std::invalid_argument("angle must be finite");
  return std::cos(x);
}

template <class S>
S radians(S x, Unit unit) noexcept {
  return to_rad(x, unit);
}
template <class S>
S degrees(S x, Unit unit) noexcept {
  return unit == Unit::rad ? from_rad(x, Unit::deg) : x;
}

/// Whether two points are the same: equal latitudes and longitudes equal modulo 360 degrees, or both at one pole.
template <class S>
bool coincident(S lat, S lon, S lat0, S lon0, Unit unit) noexcept {
  const S la = degrees(lat, unit), lo = degrees(lon, unit), la0 = degrees(lat0, unit), lo0 = degrees(lon0, unit);
  return la == la0 && (std::abs(la) == S(90) || std::fmod(lo - lo0, S(360)) == S(0));
}

}  // namespace detail

/// Initial bearing, in `unit`, and distance [m] from a reference (lat0, lon0) to a point (lat, lon) (Snyder 1987,
/// eqs. 5-3a and 5-4b, p. 30 for the sphere; Karney 2013, eqs. 5-26 and 44-57 for the ellipsoid). Model::sphere is the
/// great-circle distance (haversine) and the spherical initial bearing, Model::wgs84 the shortest geodesic on the
/// WGS-84 ellipsoid; `radius` [m] is used only by the sphere. The bearing is clockwise from north, in (-180, 180]
/// degrees or (-pi, pi] (Wrap::signed_) or [0, 360) or [0, 2 pi) (Wrap::positive). Coincident points (equal latitudes
/// and longitudes equal modulo 360 degrees, or both at the same pole) give bearing and range 0 in both models. On the
/// ellipsoid the bearing of a nearly antipodal pair is determined only to the square root of the round-off.
/// Sphere in float: the haversine form c = 2 atan2(sqrt(a), sqrt(1 - a)) loses accuracy near the antipode, because
/// 1 - a has an absolute error of eps(float) and c is then wrong by about eps / (pi - c) (343 m at 0.1 degree from the
/// antipode); in double the same form is accurate to a few metres there, so double is unaffected.
/// Throws std::invalid_argument for a radius that is not positive and finite (sphere only), and, in both models, for a
/// latitude, longitude, reference latitude or reference longitude that is nan or infinite or a latitude beyond 90
/// degrees (pi / 2 radians) in magnitude (the Python ValueError, which names the argument).
template <class S>
angles::BearingRange<S> bearing_and_range(S lat, S lon, S lat0, S lon0, Model model = Model::sphere,
                                          more_transformations::detail::nodeduce<S> radius =
                                              static_cast<S>(constants::EARTH_RADIUS_M),
                                          Unit unit = Unit::deg, Wrap wrap = Wrap::signed_) {
  more_transformations::detail::check_scalar<S>();
  using namespace detail;
  if (model == Model::sphere && !(radius > S(0) && std::isfinite(radius))) {
    throw std::invalid_argument("radius must be positive");
  }
  more_transformations::detail::check_argument(lat, "lat", true, unit);
  more_transformations::detail::check_argument(lon, "lon", false, unit);
  more_transformations::detail::check_argument(lat0, "lat0", true, unit);
  more_transformations::detail::check_argument(lon0, "lon0", false, unit);
  S d, bearing_rad;  // distance [m] and initial bearing [rad, 0 to 2 pi) from the reference to the point
  if (coincident(lat, lon, lat0, lon0, unit)) {
    d = S(0);
    bearing_rad = S(0);  // the bearing of a point on itself is 0 by convention
  } else if (model == Model::sphere) {
    const S phi1 = radians(lat0, unit), lam1 = radians(lon0, unit);
    const S phi2 = radians(lat, unit), lam2 = radians(lon, unit);
    const S dphi = phi2 - phi1;  // (Snyder 1987, eq. 5-3a, p. 30)
    const S dlam = lam2 - lam1;  // (Snyder 1987, eqs. 5-3a, 5-4b, p. 30)
    const S sp = psin(dphi / S(2)), sl = psin(dlam / S(2));
    S a = sp * sp + pcos(phi1) * pcos(phi2) * (sl * sl);  // (eq. 5-3a)
    a = std::min(S(1), std::max(S(0), a));  // keeps sqrt(a), sqrt(1 - a) real under round-off
    const S cc = S(2) * std::atan2(std::sqrt(a), std::sqrt(S(1) - a));  // (eq. 5-3a, atan2 form)
    d = radius * cc;                                                    // arc length on the sphere, d = R c
    const S y = psin(dlam) * pcos(phi2);                       // numerator of (eq. 5-4b)
    const S x = pcos(phi1) * psin(phi2) - psin(phi1) * pcos(phi2) * pcos(dlam);  // denominator
    bearing_rad = angles::wrap_0_2pi(std::atan2(y, x));  // (eq. 5-4b, quadrant by atan2)
  } else {
    const auto r = inverse(degrees(lat0, unit), degrees(lon0, unit), degrees(lat, unit), degrees(lon, unit));
    d = r.s12;
    bearing_rad = radians(angles::wrap_0_2pi(r.azi1, Unit::deg), Unit::deg);
  }
  S bearing = bearing_rad;
  if (unit == Unit::deg) bearing = angles::wrap_0_2pi(from_rad(bearing, Unit::deg), Unit::deg);
  if (wrap == Wrap::signed_) bearing = angles::ssa(bearing, unit);
  return {bearing, d};
}

/// The destination (lat, lon) in `unit`, with lon in [-180, 180) degrees or [-pi, pi), from a reference, an initial
/// bearing in `unit` and a distance [m] (Snyder 1987, eqs. 5-5 and 5-6, p. 31 for the sphere; Karney 2013, eqs. 5-26
/// for the ellipsoid, where the arc of the auxiliary sphere that belongs to the distance is found by Helmert's
/// inversion of the distance series, eqs. 7, 15, 20). A negative distance runs the geodesic backwards.
/// Throws std::invalid_argument for a radius that is not positive and finite (sphere only), and, in both models, for a
/// reference latitude, longitude, bearing or distance that is nan or infinite or a reference latitude beyond 90 degrees
/// (pi / 2 radians) in magnitude (the Python ValueError, which names the argument).
template <class S>
LatLon<S> destination(S lat0, S lon0, S bearing, S distance, Model model = Model::sphere,
                      more_transformations::detail::nodeduce<S> radius = static_cast<S>(constants::EARTH_RADIUS_M),
                      Unit unit = Unit::deg) {
  more_transformations::detail::check_scalar<S>();
  using namespace detail;
  if (model == Model::sphere && !(radius > S(0) && std::isfinite(radius))) {
    throw std::invalid_argument("radius must be positive");
  }
  more_transformations::detail::check_argument(lat0, "lat0", true, unit);
  more_transformations::detail::check_argument(lon0, "lon0", false, unit);
  more_transformations::detail::check_argument(bearing, "bearing", false, unit);
  more_transformations::detail::check_argument(distance, "distance", false, unit);
  const S bearing_rad = radians(bearing, unit);
  S lat2, lon2;
  if (model == Model::sphere) {
    const S phi1 = radians(lat0, unit), lam1 = radians(lon0, unit);
    const S delta = distance / radius;  // arc angle c = d / R of (Snyder 1987, eqs. 5-5, 5-6, p. 31)
    const S theta = bearing_rad;
    S sin_phi2 = psin(phi1) * pcos(delta) + pcos(phi1) * psin(delta) * pcos(theta);  // (eq. 5-5)
    sin_phi2 = std::min(S(1), std::max(S(-1), sin_phi2));  // keeps the asin argument in [-1, 1] under round-off
    const S phi2 = std::asin(sin_phi2);                    // (eq. 5-5)
    // (eq. 5-6), numerator and denominator multiplied by cos phi1 > 0, eq. 5-5 substituted
    const S y = psin(theta) * psin(delta) * pcos(phi1);
    const S x = pcos(delta) - psin(phi1) * sin_phi2;
    const S lam2 = lam1 + std::atan2(y, x);  // (eq. 5-6, quadrant by atan2)
    lat2 = from_rad(phi2, Unit::deg);
    lon2 = normalize_lon_deg(from_rad(lam2, Unit::deg));
  } else {
    const auto r = direct(degrees(lat0, unit), degrees(lon0, unit),
                          from_rad(angles::wrap_0_2pi(bearing_rad), Unit::deg), distance);
    lat2 = r.lat2;
    lon2 = normalize_lon_deg(r.lon2);
  }
  if (unit == Unit::rad) return {to_rad(lat2, Unit::deg), to_rad(lon2, Unit::deg)};
  return {lat2, lon2};
}

/// Degrees, minutes and seconds to decimal degrees, sign * (|deg| + min / 60 + sec / 3600). The sign of `degrees`
/// gives the sign of the result; a signed zero -0.0 counts as negative, so values in (-1, 0) round-trip. Minutes and
/// seconds are magnitudes.
template <class S>
S dms_to_decimal(S degrees, S minutes, S seconds = S(0)) noexcept {
  more_transformations::detail::check_scalar<S>();
  const S sign = std::copysign(S(1), degrees);
  return sign * (std::abs(degrees) + minutes / S(60) + seconds / S(3600));  // 1 deg = 60 min = 3600 s
}

/// Decimal degrees to degrees, whole minutes and seconds; the sign is carried by the degrees, as a signed float
/// (-0.5 gives degrees -0.0). Throws std::invalid_argument for an infinite or NaN value.
template <class S>
Dms<S> decimal_to_dms(S value) {
  more_transformations::detail::check_scalar<S>();
  if (!std::isfinite(value)) throw std::invalid_argument("decimal degrees must be finite");
  const S mag = std::abs(value);
  const S deg = std::trunc(mag);
  const S rem_min = (mag - deg) * S(60);  // 1 deg = 60 min
  const S minutes = std::trunc(rem_min);
  const S seconds = (rem_min - minutes) * S(60);  // 1 min = 60 s
  return {std::copysign(deg, value), static_cast<int>(minutes), seconds};
}

/// Decimal degrees to degrees and decimal minutes; the sign is carried by the degrees, as a signed float. Throws
/// std::invalid_argument for an infinite or NaN value.
template <class S>
Dm<S> decimal_to_dm(S value) {
  more_transformations::detail::check_scalar<S>();
  if (!std::isfinite(value)) throw std::invalid_argument("decimal degrees must be finite");
  const S mag = std::abs(value);
  const S deg = std::trunc(mag);
  return {std::copysign(deg, value), (mag - deg) * S(60)};  // 1 deg = 60 min
}

}  // namespace more_transformations::geodesic
