// Flat-Earth approximation of the geodetic to local NED/ENU map.
//
// The same signatures as `ecef` (without `tol`), so that switching between the exact and the approximate form is a
// change of namespace. Geodetic coordinates are (lat, lon, h) in degrees (radians with Unit::rad) and metres; the
// map is a local linearisation around the reference (lat0, lon0, h0), not a global chart. Single values only.
//
// Equations:
// - Radii of curvature R_N = a / sqrt(1 - e^2 sin^2 mu0), R_M = R_N (1 - e^2) / (1 - e^2 sin^2 mu0) (Farrell 2008,
//   eqs. 2.6-2.7, p. 32).
// - Geodetic to flat Earth: n = (mu - mu0)(R_M + h0), e = dl (R_N + h0) cos mu0, d = h0 - h, with dl = ssa(l - l0),
//   the longitude difference wrapped to (-pi, pi] ((-180, 180] in degrees) so that it is the short way across the
//   date line; flat Earth to geodetic is the inverse, l = ssa(l0 + dl). The arc lengths on the radii of curvature are
//   the local integral of the NED position rates of Farrell (2008), eq. 2.38, p. 45 (north (R_M + h) d mu, east
//   (R_N + h) cos mu d l, down -dh). The flat-Earth assumption itself: Fossen (2011), eqs. 2.85-2.87, p. 35.
//
// References:
// - Fossen, T. I. (2011). Handbook of Marine Craft Hydrodynamics and Motion Control. Wiley, Chichester.
//   Section 2.3.1, eqs. 2.85-2.87, p. 35; p. 17.
// - Farrell, J. A. (2008). Aided Navigation: GPS with High Rate Sensors. McGraw-Hill, New York. Eqs. 2.6-2.7, p. 32;
//   eq. 2.38, p. 45.
#pragma once

#include <cmath>

#include "more_transformations/angles.hpp"
#include "more_transformations/detail/units.hpp"
#include "more_transformations/ecef.hpp"
#include "more_transformations/frames.hpp"
#include "more_transformations/options.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::flat_earth {

/// Geodetic coordinates (in `unit` and metres) of the point at a flat-Earth NED offset [n, e, d] [m] from the
/// reference (lat0, lon0, h0); the longitude is in (-180, 180] degrees or (-pi, pi] radians (Fossen 2011,
/// eqs. 2.85-2.87, p. 35; Farrell 2008, eq. 2.38, p. 45).
template <class S>
ecef::Llh<S> ned_to_llh(S n, S e, S d, S lat0, S lon0, S h0, Unit unit = Unit::deg) noexcept {
  using namespace more_transformations::detail;
  const S lon0r = to_rad(lon0, unit), lat0r = to_rad(lat0, unit);
  const auto R = ecef::radii_of_curvature(lat0r, Unit::rad);
  const S dmu = n / (R.Rm + h0);
  const S dl = e / ((R.Rn + h0) * std::cos(lat0r));
  const S lon = angles::ssa(lon0r + dl);
  const S lat = lat0r + dmu;
  return {from_rad(lat, unit), from_rad(lon, unit), h0 - d};
}

/// Flat-Earth NED offset [n, e, d] [m] of a geodetic point relative to a reference. The longitude difference is
/// taken the short way across the date line.
template <class S>
Vec3<S> llh_to_ned(S lat, S lon, S h, S lat0, S lon0, S h0, Unit unit = Unit::deg) noexcept {
  using namespace more_transformations::detail;
  const S lonr = to_rad(lon, unit), latr = to_rad(lat, unit);
  const S lon0r = to_rad(lon0, unit), lat0r = to_rad(lat0, unit);
  const auto R = ecef::radii_of_curvature(lat0r, Unit::rad);
  const S dl = angles::ssa(lonr - lon0r);  // Farrell (2008), eq. 2.38, p. 45, integrated locally, short way
  const S dmu = latr - lat0r;
  return Vec3<S>(dmu * (R.Rm + h0), dl * ((R.Rn + h0) * std::cos(lat0r)), h0 - h);
}

/// Flat-Earth ENU offset [e, n, u] [m] of a geodetic point relative to a reference: llh_to_ned followed by the NED
/// to ENU axis swap (Fossen 2011, p. 17).
template <class S>
Vec3<S> llh_to_enu(S lat, S lon, S h, S lat0, S lon0, S h0, Unit unit = Unit::deg) noexcept {
  return frames::ned_to_enu(llh_to_ned(lat, lon, h, lat0, lon0, h0, unit));
}

/// Geodetic coordinates of the point at a flat-Earth ENU offset [e, n, u] [m] from the reference; inverse of
/// llh_to_enu.
template <class S>
ecef::Llh<S> enu_to_llh(S e, S n, S u, S lat0, S lon0, S h0, Unit unit = Unit::deg) noexcept {
  const Vec3<S> ned = frames::enu_to_ned(Vec3<S>(e, n, u));
  return ned_to_llh(ned(0), ned(1), ned(2), lat0, lon0, h0, unit);
}

}  // namespace more_transformations::flat_earth
