// Exact WGS-84 geodesy: geodetic, ECEF and local NED/ENU coordinates.
//
// Geodetic coordinates are (lat, lon, h): latitude and longitude in degrees (radians with Unit::rad) and the height
// above the WGS-84 ellipsoid in metres. Local frames are anchored at a reference (lat0, lon0, h0); a point comes
// first and its reference after it. Every angle a function takes or returns, bearings included, is in `unit`.
// Single values only (design: one problem per call).
//
// Equations:
// - N = a / sqrt(1 - e^2 sin^2 mu) (Fossen 2011, eq. 2.88, p. 36; Farrell 2008, eq. 2.7, p. 32); geodetic to ECEF
//   x = (N + h) cos mu cos l, y = (N + h) cos mu sin l, z = (N (1 - e^2) + h) sin mu (Fossen 2011, eq. 2.93, p. 38;
//   Farrell 2008, eqs. 2.9-2.11, p. 33).
// - ECEF to geodetic: Fossen (2011), Algorithm 2.4 and eqs. 2.89-2.92, p. 37; Farrell (2008), p. 34; see ecef_to_llh.
// - R_en = [[-cl smu, -sl, -cl cmu], [-sl smu, cl, -sl cmu], [cmu, 0, -smu]] NED to ECEF (Fossen 2011, eq. 2.84,
//   p. 34); p_ned = R_en^T (p_ecef - p_ecef,ref) (eqs. 2.82-2.84, p. 34).
// - Normal gravity g = g_e (1 + k sin^2 mu) / sqrt(1 - e^2 sin^2 mu) (Farrell 2008, eq. 2.8, p. 33); the Earth
//   rotation rate in NED w_ie^n = w_e [cos mu, 0, -sin mu] (Farrell 2008, eq. 12.8, p. 433).
// - Radii of curvature R_N = N and R_M = R_N (1 - e^2) / (1 - e^2 sin^2 mu) (Farrell 2008, eqs. 2.6-2.7, p. 32).
// - Bearing atan2(e, n), clockwise from north (Fossen 2011, Definition 2.4, p. 39), range sqrt(n^2 + e^2).
// - Geocentric latitude atan2(z, sqrt(x^2 + y^2)) of the ECEF point of (mu, h), i.e.
//   atan2((N (1 - e^2) + h) sin mu, (N + h) cos mu) (Farrell 2008, eqs. 2.9-2.11, p. 33).
//
// References:
// - Fossen, T. I. (2011). Handbook of Marine Craft Hydrodynamics and Motion Control. Wiley, Chichester. Section 2.3,
//   eqs. 2.82-2.93, Algorithm 2.4 and Table 2.2, pp. 34-38; Definition 2.4, p. 39.
// - Farrell, J. A. (2008). Aided Navigation: GPS with High Rate Sensors. McGraw-Hill, New York. Section 2.3,
//   Table 2.1 and eqs. 2.3-2.11, pp. 31-34; eq. 12.8, p. 433.
#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include <Eigen/Core>

#include "more_transformations/angles.hpp"
#include "more_transformations/constants.hpp"
#include "more_transformations/detail/checks.hpp"
#include "more_transformations/detail/units.hpp"
#include "more_transformations/frames.hpp"
#include "more_transformations/options.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::ecef {

/// Geodetic coordinates: latitude and longitude in the unit of the call, height above the ellipsoid [m].
template <class S>
struct Llh {
  S lat;
  S lon;
  S h;
};

/// Radii of curvature at a latitude [m]: prime vertical R_N and meridian R_M.
template <class S>
struct Radii {
  S Rn;
  S Rm;
};

namespace detail {

inline constexpr double height_slack = 1e-3;  // [m] allowance for the rounding of a height computed at HEIGHT_MIN
inline constexpr int k_max = 20;              // iteration cap of ecef_to_llh

template <class S>
S e2() noexcept {
  return more_transformations::detail::K<S>(constants::WGS84_E2);
}

/// ECEF position of the geodetic point (mu, lam) [rad], h [m].
template <class S>
Vec3<S> ecef_of(S mu, S lam, S h) noexcept {
  using more_transformations::detail::prime_vertical_radius;
  const S N = prime_vertical_radius(mu);  // (Fossen 2011, eq. 2.88, p. 36; Farrell 2008, eq. 2.7, p. 32)
  const S x = (N + h) * std::cos(mu) * std::cos(lam);         // (Fossen 2011, eq. 2.93, p. 38; Farrell 2008, eq. 2.9)
  const S y = (N + h) * std::cos(mu) * std::sin(lam);         // (Farrell 2008, eq. 2.10, p. 33)
  const S z = (N * (S(1) - e2<S>()) + h) * std::sin(mu);      // (Farrell 2008, eq. 2.11, p. 33)
  return Vec3<S>(x, y, z);
}

/// R_en^T at (mu, lam) [rad] (Fossen 2011, eq. 2.84, p. 34).
template <class S>
Mat3<S> R_en_T(S mu, S lam) noexcept {
  const S cl = std::cos(lam), sl = std::sin(lam), cmu = std::cos(mu), smu = std::sin(mu);
  Mat3<S> R;
  R << -cl * smu, -sl * smu, cmu,  //
      -sl, cl, S(0),                //
      -cl * cmu, -sl * cmu, -smu;
  return R;
}

}  // namespace detail

/// Geodetic coordinates to Earth-centred Earth-fixed (ECEF) coordinates [m].
template <class S>
Vec3<S> llh_to_ecef(S lat, S lon, S h, Unit unit = Unit::deg) noexcept {
  more_transformations::detail::check_scalar<S>();
  using more_transformations::detail::to_rad;
  return detail::ecef_of(to_rad(lat, unit), to_rad(lon, unit), h);
}

/// ECEF coordinates [m] to geodetic latitude, longitude (in `unit`) and height [m].
///
/// Algorithm: l = atan2(y, x), p = sqrt(x^2 + y^2), start tan mu0 = z / (p (1 - e^2)), iterate tan mu = z / (p (1 -
/// e^2 N / (N + h))) (Fossen 2011, Algorithm 2.4, p. 37). The height is h = p cos mu + z sin mu - a sqrt(1 - e^2
/// sin^2 mu), equal to p / cos mu - N (from p = (N + h) cos mu and z = (N (1 - e^2) + h) sin mu, Farrell 2008,
/// eqs. 2.9-2.11, p. 33) but finite on the polar axis, and stationary in mu at the solution.
///
/// Stops when a latitude step is at most `tol` [rad]; `tol` is finite and >= 0 (std::invalid_argument otherwise),
/// and it must exceed the resolution of the latitude, so tol = 0 asks for a step of exactly 0. The default is 1e-12
/// in double and, scaled to the precision as the design prescribes, 1e-12 eps(S) / eps(double) (5.4e-4 in float:
/// the step shrinks by about 1e-4 per update, so the latitude is then accurate to about 5e-8 rad, the rounding of a
/// binary32 latitude).
/// Throws std::invalid_argument if a coordinate is nan or larger than 1e100 m in magnitude (the squares of the
/// iteration would overflow), and std::domain_error if 20 updates do not reach `tol`, or the height is below -1e5 m (1 mm allowance), the
/// supported domain -1e5 m <= h <= 1e9 m. The height refusal is decided in double from the exact input, so float and
/// double refuse the same points; the returned height is in S.
/// Earth centre (0, 0, 0): lat = 0, lon = 0, h = -a is returned. Polar axis (p = 0, z != 0): latitude sign(z) 90
/// degrees, longitude 0, h = |z| - b.
template <class S>
Llh<S> ecef_to_llh(S x, S y, S z, more_transformations::detail::nodeduce<S> tol = more_transformations::detail::rounding_tol<S>(1e-12),
                   Unit unit = Unit::deg) {
  more_transformations::detail::check_scalar<S>();
  using namespace more_transformations::detail;
  tolerance(tol, "tol");
  // Overflow guard (the squares of the iteration): every coordinate at most 1e100 m in magnitude, nan refused. The bound
  // is 1e91 times the supported height; the squares of a double stay below 1e200, far under its maximum, whose square
  // root is 1.3e154. A decision, taken in double from the exact input: no finite float exceeds it, an infinite or nan
  // one is refused. The squares of x and y below are formed in double, so a float cannot overflow in them.
  if (!(std::abs(static_cast<double>(x)) <= 1e100 && std::abs(static_cast<double>(y)) <= 1e100 &&
        std::abs(static_cast<double>(z)) <= 1e100))
    throw std::invalid_argument("ecef_to_llh: the point (x, y, z) is outside the supported domain (each coordinate at most 1e100 m in magnitude)");
  const S a = K<S>(constants::WGS84_A), e2 = detail::e2<S>();
  // p = sqrt(x^2 + y^2) (Fossen 2011, Algorithm 2.4, step 1, p. 37), formed in double and rounded to S: for double it
  // is the very sqrt(x^2 + y^2); for float the squares cannot overflow, but p overflows to infinity when sqrt(x^2 + y^2) >
  // FLT_MAX, and the latitude is then wrong. That is far outside the supported domain (h <= 1e9 m).
  const double p_w = std::sqrt(static_cast<double>(x) * static_cast<double>(x) +
                               static_cast<double>(y) * static_cast<double>(y));
  const S p = static_cast<S>(p_w);
  const S lon = std::atan2(y, x);        // (Fossen 2011, eq. 2.89, p. 37)

  // Earth centre: lat = 0, lon = 0, h = -a is one preimage, llh_to_ecef(0, 0, -a) = (0, 0, 0)
  if (p == S(0) && z == S(0)) return {from_rad(S(0), unit), from_rad(S(0), unit), -a};

  // start tan mu0 = z / (p (1 - e^2)) (Algorithm 2.4, step 2); on the polar axis the loop is finite
  S lat = std::atan2(z, p * (S(1) - e2));
  S diff = std::numeric_limits<S>::infinity();
  int k = 0;
  while (diff > tol && k < detail::k_max) {  // stop test (Algorithm 2.4, step 6, p. 37)
    ++k;
    const S N = prime_vertical_radius(lat);  // (Fossen 2011, eq. 2.88, p. 36)
    const S h = p * std::cos(lat) + z * std::sin(lat) - (a * a) / N;  // polar-stable height
    const S lat_next = std::atan2(z, p * (S(1) - e2 * (N / (N + h))));  // (Fossen 2011, eq. 2.90, p. 37)
    diff = std::abs(lat_next - lat);
    lat = lat_next;
  }
  if (!(diff <= tol)) {
    throw std::domain_error("ecef_to_llh did not converge in " + std::to_string(detail::k_max) +
                            " updates; the point is outside the supported height domain");
  }
  const S N = prime_vertical_radius(lat);
  const S h = p * std::cos(lat) + z * std::sin(lat) - (a * a) / N;
  // The refusal below is a decision, not a value: it is taken in double from the exact input (every float is exactly
  // a double) and the converged latitude, so float and double refuse the same points. The height is stationary in the
  // latitude, so the rounding of a binary32 latitude (5e-8 rad) moves it by less than 1e-7 m. Evaluated in float, the
  // millimetre allowance of the bound would round away and the 1 m rounding of the height would decide instead.
  const double lat_w = static_cast<double>(lat);
  const double h_w = p_w * std::cos(lat_w) + static_cast<double>(z) * std::sin(lat_w) -
                     (constants::WGS84_A * constants::WGS84_A) / prime_vertical_radius<double>(lat_w);
  if (!(std::abs(lat) <= pi<S>() / S(2) && h_w >= constants::HEIGHT_MIN - detail::height_slack)) {
    throw std::domain_error("ecef_to_llh: the point has a height below the supported domain h >= -1e5 m");
  }
  return {from_rad(lat, unit), from_rad(lon, unit), h};
}

/// Rotation matrix ECEF to NED at a reference latitude and longitude; its rows are the north, east and down unit
/// vectors expressed in ECEF (R_en^T, Fossen 2011, eq. 2.84, p. 34).
template <class S>
Mat3<S> R_ecef_ned(S lat0, S lon0, Unit unit = Unit::deg) noexcept {
  more_transformations::detail::check_scalar<S>();
  using more_transformations::detail::to_rad;
  return detail::R_en_T(to_rad(lat0, unit), to_rad(lon0, unit));
}

/// Rotation matrix NED to ECEF, the transpose of R_ecef_ned (R_en, Fossen 2011, eq. 2.84, p. 34).
template <class S>
Mat3<S> R_ned_ecef(S lat0, S lon0, Unit unit = Unit::deg) noexcept {
  return R_ecef_ned(lat0, lon0, unit).transpose();
}

/// NED position [n, e, d] [m] of an ECEF point relative to the ECEF point of the reference (lat0, lon0, h0):
/// R_en^T (p - p_ref) (Fossen 2011, eqs. 2.82-2.84, p. 34).
template <class S>
Vec3<S> ecef_to_ned(S x, S y, S z, S lat0, S lon0, S h0, Unit unit = Unit::deg) noexcept {
  const Vec3<S> ref = llh_to_ecef(lat0, lon0, h0, unit);
  const Vec3<S> d(x - ref(0), y - ref(1), z - ref(2));
  return R_ecef_ned(lat0, lon0, unit) * d;
}

/// ECEF position [m] of the point at a NED offset [n, e, d] from the reference: p_ref + R_en [n, e, d] (Fossen
/// 2011, eq. 2.84, p. 34).
template <class S>
Vec3<S> ned_to_ecef(S n, S e, S d, S lat0, S lon0, S h0, Unit unit = Unit::deg) noexcept {
  const Vec3<S> ref = llh_to_ecef(lat0, lon0, h0, unit);
  return ref + R_ecef_ned(lat0, lon0, unit).transpose() * Vec3<S>(n, e, d);
}

/// NED offset [n, e, d] [m] of a geodetic point from the reference (lat0, lon0, h0): llh_to_ecef followed by
/// ecef_to_ned (Fossen 2011, eqs. 2.84, 2.93).
template <class S>
Vec3<S> llh_to_ned(S lat, S lon, S h, S lat0, S lon0, S h0, Unit unit = Unit::deg) noexcept {
  const Vec3<S> p = llh_to_ecef(lat, lon, h, unit);
  return ecef_to_ned(p(0), p(1), p(2), lat0, lon0, h0, unit);
}

/// Geodetic coordinates of the point at a NED offset from the reference; ned_to_ecef followed by ecef_to_llh, with
/// its `tol` and its exceptions.
template <class S>
Llh<S> ned_to_llh(S n, S e, S d, S lat0, S lon0, S h0,
                  more_transformations::detail::nodeduce<S> tol = more_transformations::detail::rounding_tol<S>(1e-12),
                  Unit unit = Unit::deg) {
  const Vec3<S> p = ned_to_ecef(n, e, d, lat0, lon0, h0, unit);
  return ecef_to_llh(p(0), p(1), p(2), tol, unit);
}

/// ENU offset [e, n, u] [m] of a geodetic point from the reference: llh_to_ned followed by the NED to ENU swap.
template <class S>
Vec3<S> llh_to_enu(S lat, S lon, S h, S lat0, S lon0, S h0, Unit unit = Unit::deg) noexcept {
  return frames::ned_to_enu(llh_to_ned(lat, lon, h, lat0, lon0, h0, unit));
}

/// Geodetic coordinates of the point at an ENU offset [e, n, u] from the reference; inverse of llh_to_enu.
template <class S>
Llh<S> enu_to_llh(S e, S n, S u, S lat0, S lon0, S h0,
                  more_transformations::detail::nodeduce<S> tol = more_transformations::detail::rounding_tol<S>(1e-12),
                  Unit unit = Unit::deg) {
  const Vec3<S> ned = frames::enu_to_ned(Vec3<S>(e, n, u));
  return ned_to_llh(ned(0), ned(1), ned(2), lat0, lon0, h0, tol, unit);
}

/// Bearing of the point (lat, lon) from the reference (lat0, lon0), clockwise from north (Fossen 2011,
/// Definition 2.4, p. 39), in `unit`, and the horizontal range [m]; both at height 0. The bearing is atan2(e, n)
/// as it is, in (-pi, pi] ((-180, 180]) for Wrap::signed_, and in [0, 2 pi) ([0, 360)) for Wrap::positive.
template <class S>
angles::BearingRange<S> bearing_and_range(S lat, S lon, S lat0, S lon0, Unit unit = Unit::deg,
                                          Wrap wrap = Wrap::signed_) noexcept {
  using more_transformations::detail::from_rad;
  const Vec3<S> ned = llh_to_ned(lat, lon, S(0), lat0, lon0, S(0), unit);
  const S n = ned(0), e = ned(1);
  S bearing = from_rad(std::atan2(e, n), unit);  // (Fossen 2011, Definition 2.4, p. 39)
  if (wrap == Wrap::positive) bearing = angles::wrap_0_2pi(bearing, unit);
  return {bearing, std::hypot(n, e)};
}

/// Geocentric latitude atan2(z, sqrt(x^2 + y^2)) of the ECEF point of (lat, h), in `unit` (Farrell 2008,
/// eqs. 2.9-2.11, p. 33). The height defaults to 0, the surface of the ellipsoid.
template <class S>
S geocentric_latitude(S lat, S h = S(0), Unit unit = Unit::deg) noexcept {
  using namespace more_transformations::detail;
  const S mu = to_rad(lat, unit);
  const S N = prime_vertical_radius(mu);  // (Farrell 2008, eq. 2.7, p. 32)
  const S psi = std::atan2((N * (S(1) - detail::e2<S>()) + h) * std::sin(mu), (N + h) * std::cos(mu));
  return from_rad(psi, unit);
}

/// Normal gravity [m/s^2] at a latitude on the ellipsoid, g_e (1 + k sin^2 mu) / sqrt(1 - e^2 sin^2 mu) (Farrell
/// 2008, eq. 2.8, p. 33; constants of NIMA TR8350.2, Table 3.4, p. 3-7).
template <class S>
S gravity(S lat, Unit unit = Unit::deg) noexcept {
  using namespace more_transformations::detail;
  const S s = std::sin(to_rad(lat, unit));
  return K<S>(constants::GRAVITY_EQUATOR) * (S(1) + K<S>(constants::GRAVITY_K) * (s * s)) /
         std::sqrt(S(1) - detail::e2<S>() * (s * s));
}

/// Earth rotation rate relative to inertial space in the local NED axes at a latitude [rad/s]: w_e [cos mu, 0,
/// -sin mu] (Farrell 2008, eq. 12.8, p. 433). The transport rate of a moving frame is not included.
template <class S>
Vec3<S> earth_rate_ned(S lat, Unit unit = Unit::deg) noexcept {
  using namespace more_transformations::detail;
  const S mu = to_rad(lat, unit);
  const S w = K<S>(constants::WGS84_OMEGA_E);
  return Vec3<S>(w * std::cos(mu), S(0), w * -std::sin(mu));
}

/// Radii of curvature of the ellipsoid at a latitude [m]: R_N = N and R_M = R_N (1 - e^2) / (1 - e^2 sin^2 mu)
/// (Farrell 2008, eqs. 2.6-2.7, p. 32).
template <class S>
Radii<S> radii_of_curvature(S lat, Unit unit = Unit::deg) noexcept {
  using namespace more_transformations::detail;
  const S mu = to_rad(lat, unit);
  const S Rn = prime_vertical_radius(mu);  // (Farrell 2008, eq. 2.7, p. 32)
  const S s = std::sin(mu);
  const S Rm = Rn * ((S(1) - detail::e2<S>()) / (S(1) - detail::e2<S>() * (s * s)));  // (eq. 2.6, p. 32)
  return {Rn, Rm};
}

}  // namespace more_transformations::ecef
