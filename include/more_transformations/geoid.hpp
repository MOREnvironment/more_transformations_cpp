// Geoid undulation from the EGM96 geopotential model.
//
// The geoid undulation N is the height of the geoid, the equipotential surface that the mean sea level follows, above
// the WGS-84 ellipsoid. A height above mean sea level (orthometric height H) and the height above the ellipsoid h
// (the h of `ecef`) differ by it, h = H + N. The undulation of EGM96 ranges from -107 m (south of India) to +85 m
// (north of New Guinea) and is about +40 m on the Norwegian coast.
//
// The values are those of the 15 arc-minute EGM96 grid published by the U.S. National Imagery and Mapping Agency (now
// the National Geospatial-Intelligence Agency), which holds the undulation of the spherical-harmonic model of degree and
// order 360 at 721 x 1441 nodes, every 0.25 degrees from -90 to 90 latitude and from 0 to 360 longitude (Lemoine et
// al. 1998). The grid is the data file egm96_15_cm.i16 (little-endian int16 centimetres, rows from south to north,
// 2 077 922 bytes, see data/README), read once on the first call: from the explicit path argument, else from the
// directory named by the environment variable MORE_TRANSFORMATIONS_DATA, else from the data directory of the build or
// install (detail/data.hpp). It is stored in centimetres, so a node is reproduced to 5 mm. A missing or malformed file
// throws std::runtime_error.
//
// Between the nodes the undulation is interpolated bilinearly in latitude and longitude: for the fractions a
// (latitude) and b (longitude) of the position from the south-west node of its cell,
// N = (1-a)(1-b) N00 + (1-a) b N01 + a (1-b) N10 + a b N11. Longitude wraps around: the last grid column (360 degrees)
// repeats the first, and any finite longitude is reduced modulo 360 degrees. At the poles the grid is constant along
// the parallel, so the longitude has no effect there. The bilinear value at the centre of an interior cell differs
// from the local cubic of the same grid by 0.045 m rms and 1.0 m at most (the Hawaiian ridge); the model itself has an
// error of the order of a metre.
//
// Differences from the Python library 1.0.0 (not from its numbers): the explicit path argument; a data file that
// cannot be read is a std::runtime_error. Single values only.
//
// References:
// - Lemoine, F. G., Kenyon, S. C., Factor, J. K., Trimmer, R. G., Pavlis, N. K., Chinn, D. S., Cox, C. M., Klosko, S. M.,
//   Luthcke, S. B., Torrence, M. H., Wang, Y. M., Williamson, R. G., Pavlis, E. C., Rapp, R. H. and Olson, T. R. (1998).
//   The Development of the Joint NASA GSFC and the National Imagery and Mapping Agency (NIMA) Geopotential Model EGM96.
//   NASA/TP-1998-206861, NASA Goddard Space Flight Center.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "more_transformations/detail/data.hpp"
#include "more_transformations/detail/units.hpp"
#include "more_transformations/options.hpp"

namespace more_transformations::geoid {

namespace detail {

using more_transformations::detail::cached_file;
using more_transformations::detail::data_file;

inline constexpr int kRows = 721, kCols = 1441;  // latitude -90..90, longitude 0..360 (both ends included)
inline constexpr double kStep = 0.25;            // grid spacing [deg]

/// The grid in centimetres, row-major, rows from -90 to 90 latitude, columns from 0 to 360 longitude.
struct Grid {
  std::vector<std::int16_t> cm;
  std::int16_t at(int i, int j) const { return cm[static_cast<std::size_t>(i) * kCols + static_cast<std::size_t>(j)]; }
};

/// Read egm96_15_cm.i16: exactly 721 x 1441 little-endian int16. std::runtime_error if it cannot be read or has
/// another size.
inline Grid read_grid(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read the geoid grid " + path.string());
  const std::size_t count = static_cast<std::size_t>(kRows) * kCols;
  std::vector<unsigned char> bytes(2 * count + 1);
  in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (static_cast<std::size_t>(in.gcount()) != 2 * count) {
    throw std::runtime_error(path.string() + " is not a 721 x 1441 int16 grid (" + std::to_string(in.gcount()) +
                             " bytes, expected " + std::to_string(2 * count) + ")");
  }
  Grid grid;
  grid.cm.resize(count);
  for (std::size_t k = 0; k < count; ++k) {  // little endian, whatever the byte order of the machine
    grid.cm[k] = static_cast<std::int16_t>(static_cast<std::uint16_t>(bytes[2 * k] | (bytes[2 * k + 1] << 8)));
  }
  return grid;
}

/// The grid of the file `file`, or of egm96_15_cm.i16 in the data directory if `file` is empty; each file is read once.
inline const Grid& grid(const std::filesystem::path& file) {
  if (file.empty()) {
    static const Grid* const g = &cached_file<Grid>(data_file("egm96_15_cm.i16"), read_grid);
    return *g;
  }
  return cached_file<Grid>(file, read_grid);
}

}  // namespace detail

/// Geoid undulation N of EGM96 above the WGS-84 ellipsoid [m], positive where the geoid is above the ellipsoid; the
/// height above the ellipsoid is h = H + N, with H the height above mean sea level.
///
/// `lat` and `lon` are the WGS-84 latitude and longitude in `unit`; any finite longitude is accepted and reduced
/// modulo 360 degrees. `file` is the path of egm96_15_cm.i16, or empty for the data directory (read once per file).
/// Throws std::invalid_argument for a latitude outside [-90, 90] degrees or a latitude or longitude that is not
/// finite, and std::runtime_error if the data file cannot be read. Thread-safe.
template <class S>
S undulation(S lat, S lon, Unit unit = Unit::deg, const std::filesystem::path& file = {}) {
  static_assert(std::is_floating_point<S>::value, "more_transformations works on float and double scalars");
  using more_transformations::detail::from_rad;
  using more_transformations::detail::K;
  S la = lat, lo = lon;
  if (unit == Unit::rad) {
    // a longitude too large for degrees() is reduced modulo 2 pi first, like numpy.mod: the sign of the divisor
    const S big = K<S>(1e300 * (static_cast<double>(std::numeric_limits<S>::max()) / std::numeric_limits<double>::max()));
    if (std::isfinite(lo) && std::abs(lo) > big) {
      const S two_pi = K<S>(2.0 * 3.141592653589793);
      S r = std::fmod(lo, two_pi);
      if (r != S(0) && r < S(0)) r += two_pi;
      lo = r;
    }
    la = from_rad(la, Unit::deg);
    lo = from_rad(lo, Unit::deg);
  }
  if (!(std::isfinite(la) && std::isfinite(lo))) throw std::invalid_argument("lat and lon must be finite");
  if (std::abs(la) > S(90)) throw std::invalid_argument("lat must be within [-90, 90] degrees");
  constexpr S step = static_cast<S>(detail::kStep);
  const S i = (la + S(90)) / step;
  S wrapped = std::fmod(lo, S(360));  // numpy.mod: the result has the sign of the divisor
  if (wrapped < S(0)) wrapped += S(360);
  const S j = wrapped / step;  // [0, 1440], 1440 only through rounding of a tiny negative longitude
  const int i0 = std::min(static_cast<int>(std::floor(i)), detail::kRows - 2);
  const int j0 = std::min(static_cast<int>(std::floor(j)), detail::kCols - 2);
  const S a = i - static_cast<S>(i0), b = j - static_cast<S>(j0);
  const detail::Grid& g = detail::grid(file);
  auto node = [&g](int r, int c) { return static_cast<S>(g.at(r, c)) / S(100); };
  return (S(1) - a) * (S(1) - b) * node(i0, j0) + (S(1) - a) * b * node(i0, j0 + 1) +
         a * (S(1) - b) * node(i0 + 1, j0) + a * b * node(i0 + 1, j0 + 1);
}

}  // namespace more_transformations::geoid
