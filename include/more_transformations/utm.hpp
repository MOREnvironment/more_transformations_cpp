// Universal Transverse Mercator (UTM) projection on the WGS-84 ellipsoid.
//
// Zone-aware conversion from the standard transverse Mercator series. Latitude and longitude are in degrees (radians
// with Unit::rad). The standard zone formula is used everywhere: the Norway (32V) and Svalbard zone exceptions are
// not applied. The series is accurate to well under a centimetre within a zone (|dlambda| <= 3 degrees from the
// central meridian). Single values only.
//
// Equations:
// - UTM zones 1-60, each 6 degrees wide, numbered east from 180 degrees; central meridian halfway between the
//   bounding meridians; latitudes 80 S to 84 N; scale k0 = 0.9996 on the central meridian; origin at the Equator on
//   the central meridian with x = 500 000 m, y = 0 (north) or y = 10 000 000 m (south) (Snyder 1987, pp. 57-58).
// - Meridional arc M(phi) (Snyder 1987, eq. 3-21, pp. 17, 61).
// - Forward series: x = k0 N [A + (1 - T + C) A^3/6 + ...], y = k0 [M - M0 + N tan phi (A^2/2 + ...)] with
//   T = tan^2 phi, C = e'^2 cos^2 phi, A = (lambda - lambda0) cos phi and M0 = 0 (the origin is on the Equator)
//   (Snyder 1987, eqs. 8-9, 8-10, 8-13 to 8-15, p. 61); N is the prime-vertical radius (Snyder 1987, eq. 4-20,
//   p. 61; Fossen 2011, eq. 2.88, p. 36; Farrell 2008, eq. 2.7, p. 32).
// - Inverse: M = y / k0 (Snyder 1987, eq. 8-20, p. 63, with M0 = 0), mu (eq. 7-19, p. 63), e1 (eq. 3-24, p. 63), the
//   footpoint latitude phi1 (eq. 3-26, p. 63), C1, T1, N1, R1, D (eqs. 8-21 to 8-25, p. 64; R1 also Farrell 2008,
//   eq. 2.6, p. 32), then phi and lambda (eqs. 8-17, 8-18, p. 63).
//
// The ellipsoid is WGS-84 unless a call is given another `Ellipsoid` (a C++ addition: Python reads module globals,
// which a test has to patch; here the ellipsoid of Snyder's worked example, Clarke 1866, is passed in).
//
// References:
// - Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey Professional Paper 1395.
//   Chapter 3, eqs. 3-21, 3-24, 3-26, pp. 17, 61, 63; chapter 8, pp. 57-58, eqs. 8-9 to 8-25, 4-20, 7-19 as restated
//   there, pp. 61-64; Appendix A, pp. 269-271 (worked example).
// - Fossen, T. I. (2011). Handbook of Marine Craft Hydrodynamics and Motion Control. Wiley, Chichester. Eq. 2.88,
//   p. 36.
// - Farrell, J. A. (2008). Aided Navigation: GPS with High Rate Sensors. McGraw-Hill, New York. Eqs. 2.6-2.7, p. 32.
#pragma once

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

#include "more_transformations/angles.hpp"
#include "more_transformations/constants.hpp"
#include "more_transformations/detail/checks.hpp"
#include "more_transformations/detail/units.hpp"
#include "more_transformations/options.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::utm {

/// A UTM coordinate: northing and easting [m], the zone (1 to 60) and true for the northern hemisphere.
template <class S>
struct Utm {
  S northing;
  S easting;
  int zone;
  bool north;
};

using more_transformations::LatLon;  // geodetic latitude and longitude in the unit of the call (types.hpp)

/// An ellipsoid of revolution: semi-major axis a [m] and first eccentricity squared e^2.
template <class S>
struct Ellipsoid {
  S a;
  S e2;
};

/// WGS-84, the default of every function.
template <class S>
constexpr Ellipsoid<S> wgs84() noexcept {
  return {static_cast<S>(constants::WGS84_A), static_cast<S>(constants::WGS84_E2)};
}

namespace detail {

using more_transformations::detail::K;

template <class S>
S central_meridian_deg(int zone) noexcept {
  return S(zone - 1) * S(6) - S(180) + S(3);  // (Snyder 1987, pp. 57-58: halfway between the bounding meridians)
}

/// Meridional arc length M(phi) (Snyder 1987, eq. 3-21, p. 61).
template <class S>
S meridional_arc(S lat, const Ellipsoid<S>& ell) noexcept {
  const S e2 = ell.e2, e4 = e2 * e2, e6 = e4 * e2;
  return ell.a * ((S(1) - e2 / S(4) - S(3) * e4 / S(64) - S(5) * e6 / S(256)) * lat -
                  (S(3) * e2 / S(8) + S(3) * e4 / S(32) + S(45) * e6 / S(1024)) * std::sin(S(2) * lat) +
                  (S(15) * e4 / S(256) + S(45) * e6 / S(1024)) * std::sin(S(4) * lat) -
                  (S(35) * e6 / S(3072)) * std::sin(S(6) * lat));
}

template <class S>
S prime_vertical(S lat, const Ellipsoid<S>& ell) noexcept {
  const S s = std::sin(lat);
  return ell.a / std::sqrt(S(1) - ell.e2 * (s * s));
}

}  // namespace detail

/// WGS-84 geodetic coordinates (latitude and longitude in `unit`) to UTM.
///
/// `zone` forces the zone (1 to 60) instead of the one the longitude falls in, for instance to read a grid of
/// another zone (the national grids of Norway use zone 33 from 6 E to 24 E). The series is then evaluated about
/// the central meridian of that zone; against the exact transverse Mercator projection the error is below 1 cm up
/// to 9 degrees from it at 63 N, and it is not meant for farther.
/// The zone, the hemisphere and the latitude domain are decided in double from the exact input, so float and double
/// choose as Python does; the coordinates are in S. There are no Norway or Svalbard exceptions to the 6 degree zones.
/// Throws std::domain_error if the latitude is outside [-80, 84] degrees, and std::invalid_argument if `zone` is
/// outside 1 to 60 or the longitude is not finite (with or without `zone`). A latitude that is nan or infinite is
/// outside [-80, 84] and throws std::domain_error.
template <class S>
Utm<S> from_llh(S lat, S lon, Unit unit = Unit::deg, std::optional<int> zone = std::nullopt,
                const Ellipsoid<S>& ell = wgs84<S>()) {
  more_transformations::detail::check_scalar<S>();
  using more_transformations::detail::from_rad;
  using more_transformations::detail::to_rad;
  using detail::K;
  const S ep2 = ell.e2 / (S(1) - ell.e2);
  // The discrete results (the latitude domain, the zone, the hemisphere) are decisions, not values: they are taken in
  // double from the exact input (every float is exactly a double), so that float and double decide as Python does. In
  // float, lon + 180 rounds a longitude just west of a zone boundary onto the boundary and the zone would be wrong.
  const double rad_to_deg = 180.0 / 3.141592653589793;
  const double lat_w = unit == Unit::rad ? static_cast<double>(lat) * rad_to_deg : static_cast<double>(lat);
  double lon_w = unit == Unit::rad ? static_cast<double>(lon) * rad_to_deg : static_cast<double>(lon);
  if (!std::isfinite(lon_w)) throw std::invalid_argument("lon must be finite");  // with or without a given zone
  if (unit == Unit::rad) {
    lat = from_rad(lat, Unit::deg);
    lon = from_rad(lon, Unit::deg);
  }
  if (!(-80.0 <= lat_w && lat_w <= 84.0)) {  // UTM domain (Snyder 1987, p. 57); nan is outside
    throw std::domain_error("latitude outside the UTM domain [-80, 84] deg");
  }
  lon = angles::ssa(lon, Unit::deg);  // to (-180, 180]; 180 becomes -180 below
  lon = lon == S(180) ? S(-180) : lon;
  lon_w = angles::ssa(lon_w, Unit::deg);
  lon_w = lon_w == 180.0 ? -180.0 : lon_w;
  int z;
  if (!zone) {
    z = static_cast<int>((lon_w + 180.0) / 6.0) + 1;  // zones of 6 deg numbered east from 180 deg (Snyder 1987, p. 57)
    z = z < 60 ? z : 60;                                // keeps zone 60 if rounding gives lon = 180
  } else {
    z = *zone;
    if (!(1 <= z && z <= 60)) throw std::invalid_argument("UTM zone must be in 1..60, got " + std::to_string(z));
  }
  const S lon0 = to_rad(detail::central_meridian_deg<S>(z), Unit::deg);
  const S lat_r = to_rad(lat, Unit::deg);
  const S lon_r = to_rad(lon, Unit::deg);
  const S cos_lat = std::cos(lat_r), tan_lat = std::tan(lat_r);
  const S N = detail::prime_vertical(lat_r, ell);  // (Snyder 1987, eq. 4-20, p. 61)
  const S T = tan_lat * tan_lat;                   // (eq. 8-13, p. 61)
  const S C = ep2 * (cos_lat * cos_lat);           // (eq. 8-14, p. 61)
  // (eq. 8-15, p. 61); wrapped to (-pi, pi] for a forced zone across the date line
  const S A = angles::ssa(lon_r - lon0) * cos_lat;
  const S M = detail::meridional_arc(lat_r, ell);  // (eq. 3-21, p. 61)
  const S A2 = A * A, A3 = A2 * A, A4 = A2 * A2, A5 = A4 * A, A6 = A4 * A2;
  // false easting added after (8-9) (Snyder 1987, p. 63; x = 500 000 m at the origin, p. 58)
  const S easting =
      K<S>(constants::UTM_K0) * N *
          (A + (S(1) - T + C) * A3 / S(6) + (S(5) - S(18) * T + T * T + S(72) * C - S(58) * ep2) * A5 / S(120)) +
      K<S>(constants::UTM_FALSE_EASTING);
  // (eq. 8-10, p. 61; M0 = 0: origin on the Equator, p. 58)
  S northing = K<S>(constants::UTM_K0) *
               (M + N * tan_lat *
                        (A2 / S(2) + (S(5) - T + S(9) * C + S(4) * (C * C)) * A4 / S(24) +
                         (S(61) - S(58) * T + T * T + S(600) * C - S(330) * ep2) * A6 / S(720)));
  const bool north = lat_w >= 0.0;  // decided in double, like the zone
  if (!north) northing += K<S>(constants::UTM_FALSE_NORTHING_SOUTH);  // (Snyder 1987, p. 58)
  return {northing, easting, z, north};
}

/// UTM coordinates (northing and easting [m], zone 1 to 60, hemisphere) to WGS-84 geodetic coordinates in `unit`; the
/// longitude is in (-180, 180] degrees or (-pi, pi] radians. Throws std::invalid_argument for a zone outside 1 to 60.
template <class S>
LatLon<S> to_llh(S northing, S easting, int zone, bool north, Unit unit = Unit::deg,
                 const Ellipsoid<S>& ell = wgs84<S>()) {
  more_transformations::detail::check_scalar<S>();
  using more_transformations::detail::from_rad;
  using more_transformations::detail::to_rad;
  using detail::K;
  if (!(1 <= zone && zone <= 60)) throw std::invalid_argument("UTM zone must be in 1..60, got " + std::to_string(zone));
  // false northing and easting removed before the inverse (Snyder 1987, p. 64)
  const S y = northing - (north ? S(0) : K<S>(constants::UTM_FALSE_NORTHING_SOUTH));  // (pp. 58, 64)
  const S x = easting - K<S>(constants::UTM_FALSE_EASTING);
  const S lon0 = to_rad(detail::central_meridian_deg<S>(zone), Unit::deg);
  const S e2 = ell.e2, ep2 = ell.e2 / (S(1) - ell.e2);
  // footpoint latitude (Snyder 1987, eqs. 8-20, 7-19, 3-24, 3-26, p. 63)
  const S M = y / K<S>(constants::UTM_K0);  // (eq. 8-20, p. 63, with M0 = 0)
  const S mu = M / (ell.a * (S(1) - e2 / S(4) - S(3) * (e2 * e2) / S(64) - S(5) * (e2 * e2 * e2) / S(256)));  // (7-19)
  const S e1 = (S(1) - std::sqrt(S(1) - e2)) / (S(1) + std::sqrt(S(1) - e2));  // (eq. 3-24, p. 63)
  const S e1_2 = e1 * e1, e1_3 = e1_2 * e1, e1_4 = e1_2 * e1_2;
  const S lat1 = mu + ((S(3) * e1 / S(2) - S(27) * e1_3 / S(32)) * std::sin(S(2) * mu) +  // (eq. 3-26, p. 63)
                       (S(21) * e1_2 / S(16) - S(55) * e1_4 / S(32)) * std::sin(S(4) * mu) +
                       (S(151) * e1_3 / S(96)) * std::sin(S(6) * mu) + (S(1097) * e1_4 / S(512)) * std::sin(S(8) * mu));
  const S sin1 = std::sin(lat1), cos1 = std::cos(lat1), tan1 = std::tan(lat1);
  const S C1 = ep2 * (cos1 * cos1);                                   // (Snyder 1987, eq. 8-21, p. 64)
  const S T1 = tan1 * tan1;                                           // (eq. 8-22, p. 64)
  const S N1 = detail::prime_vertical(lat1, ell);                     // (eq. 8-23, p. 64)
  const S R1 = ell.a * (S(1) - e2) / std::pow(S(1) - e2 * (sin1 * sin1), S(1.5));  // (eq. 8-24, p. 64)
  const S D = x / (N1 * K<S>(constants::UTM_K0));                     // (eq. 8-25, p. 64)
  const S D2 = D * D, D3 = D2 * D, D4 = D2 * D2, D5 = D4 * D, D6 = D4 * D2;
  const S lat = lat1 - (N1 * tan1 / R1) *  // (eq. 8-17, p. 63)
                           (D2 / S(2) - (S(5) + S(3) * T1 + S(10) * C1 - S(4) * (C1 * C1) - S(9) * ep2) * D4 / S(24) +
                            (S(61) + S(90) * T1 + S(298) * C1 + S(45) * (T1 * T1) - S(252) * ep2 - S(3) * (C1 * C1)) *
                                D6 / S(720));
  const S lon = angles::ssa(  // (eq. 8-18, p. 63); wrapped to (-pi, pi]
      lon0 + (D - (S(1) + S(2) * T1 + C1) * D3 / S(6) +
              (S(5) - S(2) * C1 + S(28) * T1 - S(3) * (C1 * C1) + S(8) * ep2 + S(24) * (T1 * T1)) * D5 / S(120)) /
                 cos1);
  return {from_rad(lat, unit), from_rad(lon, unit)};
}

/// Planar distance [m] between two UTM coordinates of the same zone and hemisphere; the scale factor of the
/// projection is not applied. Throws std::invalid_argument if the zones or the hemispheres differ.
template <class S>
S distance(S northing, S easting, int zone, bool north, S northing0, S easting0, int zone0, bool north0) {
  more_transformations::detail::check_scalar<S>();
  if (zone != zone0 || north != north0) {
    throw std::invalid_argument("UTM distance requires both coordinates in the same zone and hemisphere (got zone " +
                                std::to_string(zone) + "/" + std::to_string(zone0) + ")");
  }
  return std::hypot(northing - northing0, easting - easting0);
}

}  // namespace more_transformations::utm
