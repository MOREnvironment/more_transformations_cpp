// Options of the functions. Each enumerator is the string option of the Python library; a C++ keyword gets a
// trailing underscore (Wrap::signed_). The defaults of the functions are the Python defaults.
#pragma once

namespace more_transformations {

/// Angle unit: radians or degrees.
enum class Unit { rad, deg };

/// World frame: north-east-down or east-north-up (REP-103).
enum class Frame { NED, ENU };

/// Body frame: forward-right-down or forward-left-up (REP-103).
enum class Body { FRD, FLU };

/// Interval of a bearing or course: (-pi, pi] (signed_) or [0, 2 pi) (positive).
enum class Wrap { signed_, positive };

/// Earth model of the geodesic functions: a sphere (haversine, spherical bearing) or the WGS-84 ellipsoid (the
/// geodesic of Karney 2013).
enum class Model { sphere, wgs84 };

}  // namespace more_transformations
