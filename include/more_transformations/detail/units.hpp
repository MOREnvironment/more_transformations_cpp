// Internal: angle units of the geodetic modules and the WGS-84 prime-vertical radius. Not part of the API.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "more_transformations/constants.hpp"
#include "more_transformations/options.hpp"

namespace more_transformations::detail {

/// A parameter whose type is not deduced from its argument (an option next to deduced scalars, so that a double
/// literal converts to float).
template <class S>
using nodeduce = typename std::common_type<S>::type;

/// A binary64 constant in the scalar type of the call (for double the number itself).
template <class S>
constexpr S K(double v) noexcept {
  return static_cast<S>(v);
}

/// Degrees to radians, x (pi / 180), the product numpy.radians forms.
template <class S>
S to_rad(S x, Unit unit) noexcept {
  return unit == Unit::deg ? x * K<S>(constants::DEG) : x;
}

/// Radians to degrees, x (180 / pi), the product numpy.degrees forms.
template <class S>
S from_rad(S x, Unit unit) noexcept {
  return unit == Unit::deg ? x * K<S>(180.0 / 3.141592653589793) : x;
}

/// Prime-vertical radius of curvature N(mu) = a / sqrt(1 - e^2 sin^2 mu) of WGS-84 at geodetic latitude mu [rad]
/// (Fossen 2011, eq. 2.88, p. 36; Farrell 2008, eq. 2.7, p. 32).
template <class S>
S prime_vertical_radius(S mu) noexcept {
  const S s = std::sin(mu);
  return K<S>(constants::WGS84_A) / std::sqrt(S(1) - K<S>(constants::WGS84_E2) * (s * s));
}

/// std::invalid_argument naming the argument for a nan or infinite value, and, if `latitude`, for a magnitude beyond 90
/// degrees (pi / 2 radians, the binary64 number math.pi / 2): as Python 1.0.1. A decision, not a value: it is taken
/// in double from the exact input, whatever the scalar type, so float and double refuse the same numbers (a float
/// latitude of pi / 2 radians is above the binary64 pi / 2 and is refused).
template <class S>
void check_argument(S v, const char* name, bool latitude, Unit unit) {
  const double w = static_cast<double>(v);
  if (!std::isfinite(w)) throw std::invalid_argument(std::string(name) + " must be finite");
  const double limit = unit == Unit::deg ? 90.0 : 1.5707963267948966;
  if (latitude && std::abs(w) > limit)
    throw std::invalid_argument(std::string(name) + " must be within [-" + std::to_string(limit) + ", " + std::to_string(limit) + "] " +
                                (unit == Unit::deg ? "deg" : "rad"));
}

}  // namespace more_transformations::detail
