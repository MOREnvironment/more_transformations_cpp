// Constants of the geodetic modules: the WGS-84 ellipsoid, normal gravity, the UTM projection and unit definitions.
//
// WGS-84 is defined by the pair a = 6378137.0 m and 1/f = 298.257223563 (NGA WGS 84 summary, p. 2; Farrell 2008,
// Table 2.1, p. 31). Everything else is derived from them once, in binary64, in the same order as in Python 1.0 so
// that every value is the same number: f = 1/(1/f), b = a (1 - f), e^2 = f (2 - f), e = sqrt(e^2),
// e'^2 = e^2 / (1 - e^2) (Farrell 2008, eqs. 2.3-2.5, p. 31; Snyder 1987, eq. 8-12, p. 61). The functions of the
// library read these doubles and round them to the scalar of the call.
//
// Normal gravity (Somigliana form, Farrell 2008, eq. 2.8, p. 33): g = g_e (1 + k sin^2 mu) / sqrt(1 - e^2 sin^2 mu)
// with g_e and k the WGS-84 values of NIMA TR8350.2, Table 3.4, p. 3-7 (Somigliana's formula is eq. 4-1, p. 4-1
// of that report). UTM: k0 = 0.9996, false easting 500 000 m, false northing 10 000 000 m in the southern hemisphere
// (Snyder 1987, p. 58). HEIGHT_MIN is the lowest ellipsoidal height for which ecef::ecef_to_llh is defined.
//
// WGS84_E is the one value that needs a square root; it is initialised when the program starts (before main), so a
// dynamic initialiser of another translation unit must not read it.
//
// References:
// - Farrell, J. A. (2008). Aided Navigation: GPS with High Rate Sensors. McGraw-Hill, New York. Table 2.1 and
//   eqs. 2.3-2.5, p. 31; eq. 2.8, p. 33.
// - Fossen, T. I. (2011). Handbook of Marine Craft Hydrodynamics and Motion Control. Wiley, Chichester. Table 2.2,
//   p. 36.
// - Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey Professional Paper 1395.
//   Eq. 8-12, p. 61; p. 58.
// - National Imagery and Mapping Agency (2000). Department of Defense World Geodetic System 1984, NIMA TR8350.2,
//   3rd ed. Table 3.4, p. 3-7; eq. 4-1, p. 4-1.
#pragma once

#include <cmath>

namespace more_transformations::constants {

// WGS-84 ellipsoid
inline constexpr double WGS84_A = 6378137.0;           // semi-major axis [m] (defining)
inline constexpr double WGS84_INV_F = 298.257223563;   // reciprocal flattening 1/f (defining)
inline constexpr double WGS84_F = 1.0 / WGS84_INV_F;   // flattening
inline constexpr double WGS84_B = WGS84_A * (1.0 - WGS84_F);       // semi-minor axis [m]
inline constexpr double WGS84_E2 = WGS84_F * (2.0 - WGS84_F);      // first eccentricity squared
inline const double WGS84_E = std::sqrt(WGS84_E2);                 // first eccentricity
inline constexpr double WGS84_EP2 = WGS84_E2 / (1.0 - WGS84_E2);   // second eccentricity squared
inline constexpr double WGS84_OMEGA_E = 7.292115e-5;   // Earth rotation rate [rad/s]

// Domain of the geodetic conversion
inline constexpr double HEIGHT_MIN = -1.0e5;           // [m] lowest ellipsoidal height of ecef_to_llh

// Normal gravity
inline constexpr double GRAVITY_EQUATOR = 9.7803253359;     // g_e [m/s^2]
inline constexpr double GRAVITY_K = 0.00193185265241;       // Somigliana constant k

// UTM
inline constexpr double UTM_K0 = 0.9996;                    // central meridian scale factor
inline constexpr double UTM_FALSE_EASTING = 500000.0;       // [m]
inline constexpr double UTM_FALSE_NORTHING_SOUTH = 10000000.0;  // [m]

// Sphere and units
inline constexpr double EARTH_RADIUS_M = 6371000.0;         // conventional mean Earth radius [m]
inline constexpr double DEG = 3.141592653589793 / 180.0;    // radians per degree (numpy.pi / 180)
inline constexpr double KNOT = 1852.0 / 3600.0;             // metres per second in one knot

}  // namespace more_transformations::constants
